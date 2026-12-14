//! Cryptographic primitives for sovereign-governance storage: master-key
//! handling, AEAD secrets, hashing/HMAC, and compliance signing.

use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use base64::Engine as _;
use chacha20poly1305::aead::{Aead, KeyInit};
use chacha20poly1305::{ChaCha20Poly1305, Nonce};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use hmac::{Hmac, Mac};
use rand::rngs::OsRng;
use rand::RngCore;
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

const KEY_LEN: usize = 32;

/// Root secret for encrypting stored credentials. Never logged in cleartext.
#[derive(Clone)]
pub struct MasterKey([u8; KEY_LEN]);

impl fmt::Debug for MasterKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MasterKey([REDACTED])")
    }
}

impl MasterKey {
    pub fn from_bytes(bytes: [u8; KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// Resolves the master key from an explicit value, a database-local key
    /// file, or an ephemeral in-memory key for throwaway databases.
    pub fn load(explicit: Option<&str>, db_path: Option<&str>) -> Result<Self, String> {
        if let Some(raw) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return Ok(Self(decode_key_str(raw)?));
        }

        if let Some(path) = db_path
            .map(str::trim)
            .filter(|p| !p.is_empty() && *p != ":memory:" && !p.starts_with("file::memory:"))
        {
            return Self::load_or_create_file(Path::new(path));
        }

        let mut bytes = [0u8; KEY_LEN];
        OsRng.fill_bytes(&mut bytes);
        Ok(Self(bytes))
    }

    fn load_or_create_file(db_path: &Path) -> Result<Self, String> {
        let parent = match db_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let key_path = parent.join(".master.key");

        if key_path.is_file() {
            let raw = std::fs::read(&key_path)
                .map_err(|e| format!("failed to read master key '{}': {e}", key_path.display()))?;
            return Ok(Self(decode_file_material(&raw)?));
        }

        std::fs::create_dir_all(&parent)
            .map_err(|e| format!("failed to create key directory '{}': {e}", parent.display()))?;

        let mut bytes = [0u8; KEY_LEN];
        OsRng.fill_bytes(&mut bytes);
        write_private(&key_path, hex::encode(bytes).as_bytes())?;
        Ok(Self(bytes))
    }
}

fn decode_key_str(raw: &str) -> Result<[u8; KEY_LEN], String> {
    let trimmed = raw.trim();
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        let decoded = hex::decode(trimmed).map_err(|e| format!("invalid hex key: {e}"))?;
        return decoded_to_key(decoded);
    }

    for engine in [&STANDARD, &STANDARD_NO_PAD, &URL_SAFE, &URL_SAFE_NO_PAD] {
        if let Ok(decoded) = engine.decode(trimmed.as_bytes()) {
            if decoded.len() == KEY_LEN {
                return decoded_to_key(decoded);
            }
        }
    }

    Err("key must be 64 hex characters or base64 encoding exactly 32 bytes".to_string())
}

fn decode_file_material(raw: &[u8]) -> Result<[u8; KEY_LEN], String> {
    if raw.len() == KEY_LEN {
        return raw
            .try_into()
            .map_err(|_| "master key file has invalid length".to_string());
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| "master key file is neither raw 32 bytes nor valid text".to_string())?;
    decode_key_str(text)
}

fn decoded_to_key(decoded: Vec<u8>) -> Result<[u8; KEY_LEN], String> {
    let len = decoded.len();
    decoded
        .try_into()
        .map_err(|_| format!("decoded key has {len} bytes, expected {KEY_LEN}"))
}

fn write_private(path: &Path, data: &[u8]) -> Result<(), String> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(path)
        .map_err(|e| format!("failed to write master key '{}': {e}", path.display()))?;
    file.write_all(data)
        .map_err(|e| format!("failed to write master key '{}': {e}", path.display()))
}

/// Encrypts a secret into the self-describing `v1:<nonce>:<ciphertext>` form.
pub fn encrypt_secret(key: &MasterKey, plaintext: &str) -> Result<String, String> {
    let cipher = ChaCha20Poly1305::new_from_slice(&key.0)
        .map_err(|_| "invalid master key length".to_string())?;
    let mut nonce_bytes = [0u8; 12];
    OsRng.fill_bytes(&mut nonce_bytes);
    let ciphertext = cipher
        .encrypt(Nonce::from_slice(&nonce_bytes), plaintext.as_bytes())
        .map_err(|_| "secret encryption failed".to_string())?;
    Ok(format!(
        "v1:{}:{}",
        STANDARD.encode(nonce_bytes),
        STANDARD.encode(ciphertext)
    ))
}

pub fn decrypt_secret(key: &MasterKey, ciphertext: &str) -> Result<String, String> {
    let parts: Vec<&str> = ciphertext.split(':').collect();
    if parts.len() != 3 || parts[0] != "v1" {
        return Err("invalid encrypted secret format".to_string());
    }
    let nonce = STANDARD
        .decode(parts[1].as_bytes())
        .map_err(|_| "invalid nonce encoding".to_string())?;
    if nonce.len() != 12 {
        return Err("invalid nonce length".to_string());
    }
    let ciphertext = STANDARD
        .decode(parts[2].as_bytes())
        .map_err(|_| "invalid ciphertext encoding".to_string())?;

    let cipher = ChaCha20Poly1305::new_from_slice(&key.0)
        .map_err(|_| "invalid master key length".to_string())?;
    let plaintext = cipher
        .decrypt(Nonce::from_slice(&nonce), ciphertext.as_slice())
        .map_err(|_| "secret decryption failed".to_string())?;
    String::from_utf8(plaintext).map_err(|_| "decrypted secret is not valid UTF-8".to_string())
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

pub fn hmac_sha256_hex(secret: &[u8], payload: &[u8]) -> String {
    let mut mac =
        <HmacSha256 as Mac>::new_from_slice(secret).expect("HMAC accepts keys of any length");
    mac.update(payload);
    hex::encode(mac.finalize().into_bytes())
}

pub fn verify_hmac_sha256_hex(secret: &[u8], payload: &[u8], sig_hex: &str) -> bool {
    let Ok(expected) = hex::decode(sig_hex) else {
        return false;
    };
    let mut mac =
        <HmacSha256 as Mac>::new_from_slice(secret).expect("HMAC accepts keys of any length");
    mac.update(payload);
    mac.verify_slice(&expected).is_ok()
}

pub fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Ed25519 keypair used to sign compliance reports.
pub struct SigningKeyPair {
    key: SigningKey,
}

impl SigningKeyPair {
    pub fn ephemeral() -> Self {
        Self {
            key: SigningKey::generate(&mut OsRng),
        }
    }

    /// Loads the persisted signing key, creating and encrypting one on first use.
    pub fn load_or_create(db: &crate::db::Db, master: &MasterKey) -> Result<Self, String> {
        const CONFIG_KEY: &str = "compliance_ed25519_key";

        if let Some(encrypted) = db.load_config(CONFIG_KEY).map_err(|e| e.to_string())? {
            let seed_b64 = decrypt_secret(master, &encrypted)?;
            let seed = STANDARD
                .decode(seed_b64.as_bytes())
                .map_err(|_| "stored signing seed has invalid base64".to_string())?;
            let seed: [u8; KEY_LEN] = seed
                .try_into()
                .map_err(|_| format!("stored signing seed must be {KEY_LEN} bytes"))?;
            return Ok(Self {
                key: SigningKey::from_bytes(&seed),
            });
        }

        let key = SigningKey::generate(&mut OsRng);
        let seed_b64 = STANDARD.encode(key.to_bytes());
        let encrypted = encrypt_secret(master, &seed_b64)?;
        db.save_config(CONFIG_KEY, &encrypted)
            .map_err(|e| e.to_string())?;
        Ok(Self { key })
    }

    pub fn public_key_b64(&self) -> String {
        STANDARD.encode(self.key.verifying_key().to_bytes())
    }

    pub fn sign_bytes(&self, data: &[u8]) -> String {
        STANDARD.encode(self.key.sign(data).to_bytes())
    }

    pub fn verify_signature(pubkey_b64: &str, data: &[u8], sig_b64: &str) -> bool {
        let Ok(pubkey) = STANDARD.decode(pubkey_b64.as_bytes()) else {
            return false;
        };
        let Ok(pubkey): Result<[u8; KEY_LEN], _> = pubkey.try_into() else {
            return false;
        };
        let Ok(verifying) = VerifyingKey::from_bytes(&pubkey) else {
            return false;
        };
        let Ok(sig) = STANDARD.decode(sig_b64.as_bytes()) else {
            return false;
        };
        let Ok(sig): Result<[u8; 64], _> = sig.try_into() else {
            return false;
        };
        verifying
            .verify_strict(data, &Signature::from_bytes(&sig))
            .is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "cascade_crypto_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn master_key_debug_is_redacted() {
        let key = MasterKey::from_bytes([0xAB; 32]);
        let debug = format!("{key:?}");
        assert_eq!(debug, "MasterKey([REDACTED])");
        assert!(!debug.contains("abababab"));
    }

    #[test]
    fn load_accepts_explicit_hex_and_base64() {
        let bytes = [7u8; 32];
        let from_hex = MasterKey::load(Some(&hex::encode(bytes)), None).unwrap();
        let from_b64 = MasterKey::load(Some(&STANDARD.encode(bytes)), None).unwrap();
        let from_url = MasterKey::load(Some(&URL_SAFE_NO_PAD.encode(bytes)), None).unwrap();
        assert_eq!(from_hex.0, bytes);
        assert_eq!(from_b64.0, bytes);
        assert_eq!(from_url.0, bytes);
    }

    #[test]
    fn load_rejects_invalid_explicit_keys() {
        assert!(MasterKey::load(Some("abcd"), None).is_err());
        assert!(MasterKey::load(Some(&"z".repeat(64)), None).is_err());
        assert!(MasterKey::load(Some(&STANDARD.encode([0u8; 16])), None).is_err());
    }

    #[test]
    fn load_persists_master_key_file_with_restricted_permissions() {
        let dir = temp_dir("master");
        let db_path = dir.join("cascade.db");
        let db_str = db_path.to_str().unwrap();

        let first = MasterKey::load(None, Some(db_str)).unwrap();
        let key_path = dir.join(".master.key");
        assert!(key_path.is_file());
        assert_eq!(std::fs::read_to_string(&key_path).unwrap().len(), 64);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let second = MasterKey::load(None, Some(db_str)).unwrap();
        assert_eq!(first.0, second.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_uses_ephemeral_key_for_memory_databases() {
        let a = MasterKey::load(None, Some(":memory:")).unwrap();
        let b = MasterKey::load(None, Some("file::memory:?cache=shared")).unwrap();
        assert!(a.0.iter().any(|&b| b != 0));
        assert!(b.0.iter().any(|&b| b != 0));
    }

    #[test]
    fn secret_encryption_round_trips_and_rejects_tampering_and_wrong_keys() {
        let key = MasterKey::from_bytes([1u8; 32]);
        let encrypted = encrypt_secret(&key, "sk-super-secret").unwrap();
        assert!(encrypted.starts_with("v1:"));
        assert_eq!(decrypt_secret(&key, &encrypted).unwrap(), "sk-super-secret");

        let parts: Vec<&str> = encrypted.split(':').collect();
        let mut raw_ct = STANDARD.decode(parts[2]).unwrap();
        let last = raw_ct.last_mut().unwrap();
        *last ^= 0x01;
        let tampered = format!("v1:{}:{}", parts[1], STANDARD.encode(raw_ct));
        assert!(decrypt_secret(&key, &tampered).is_err());

        let wrong = MasterKey::from_bytes([2u8; 32]);
        assert!(decrypt_secret(&wrong, &encrypted).is_err());
    }

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn hmac_matches_known_vector_and_rejects_tampering() {
        let sig = hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            sig,
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert!(verify_hmac_sha256_hex(
            b"Jefe",
            b"what do ya want for nothing?",
            &sig
        ));
        assert!(!verify_hmac_sha256_hex(
            b"Jefe",
            b"what do ya want for nothing!",
            &sig
        ));
        assert!(!verify_hmac_sha256_hex(
            b"Jefe",
            b"what do ya want for nothing?",
            "not-hex"
        ));
    }

    #[test]
    fn ct_eq_bytes_handles_equal_unequal_and_different_lengths() {
        assert!(ct_eq_bytes(b"abc", b"abc"));
        assert!(!ct_eq_bytes(b"abc", b"abd"));
        assert!(!ct_eq_bytes(b"abc", b"abcd"));
        assert!(ct_eq_bytes(b"", b""));
    }

    #[test]
    fn signing_keypair_signs_and_rejects_tampering_and_wrong_keys() {
        let pair = SigningKeyPair::ephemeral();
        let message = b"compliance payload";
        let sig = pair.sign_bytes(message);
        let public = pair.public_key_b64();

        assert!(SigningKeyPair::verify_signature(&public, message, &sig));
        assert!(!SigningKeyPair::verify_signature(
            &public,
            b"tampered",
            &sig
        ));

        let other = SigningKeyPair::ephemeral();
        assert!(!SigningKeyPair::verify_signature(
            &other.public_key_b64(),
            message,
            &sig
        ));
    }

    #[test]
    fn signing_keypair_persists_across_loads() {
        let db = crate::db::Db::new_in_memory().unwrap();
        let master = MasterKey::from_bytes([9u8; 32]);

        let first = SigningKeyPair::load_or_create(&db, &master).unwrap();
        let second = SigningKeyPair::load_or_create(&db, &master).unwrap();
        assert_eq!(first.public_key_b64(), second.public_key_b64());

        let stored = db.load_config("compliance_ed25519_key").unwrap().unwrap();
        assert!(stored.starts_with("v1:"));
    }
}

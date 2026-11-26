//! Standalone authentication helpers: pure-Rust RFC 1321 MD5 digest,
//! constant-time equality, and in-memory admin session cookies.

use axum::http::HeaderMap;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const SESSION_COOKIE_NAME: &str = "cascade_admin_session";

const RATE_LIMIT_MAX_FAILURES: usize = 20;
const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);

const MD5_SHIFTS: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

/// Computes the lowercase 32-character RFC 1321 MD5 hex digest of `input`.
pub fn md5_hex(input: &[u8]) -> String {
    let mut msg = input.to_vec();
    let bit_len = (input.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    let mut a0: u32 = 0x6745_2301;
    let mut b0: u32 = 0xefcd_ab89;
    let mut c0: u32 = 0x98ba_dcfe;
    let mut d0: u32 = 0x1032_5476;

    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for (i, word) in m.iter_mut().enumerate() {
            let off = i * 4;
            *word = u32::from_le_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }

        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(MD5_SHIFTS[i]));
            a = temp;
        }

        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = String::with_capacity(32);
    for word in [a0, b0, c0, d0] {
        for byte in word.to_le_bytes() {
            out.push_str(&format!("{:02x}", byte));
        }
    }
    out
}

/// Validates and normalizes an MD5 hex digest string to 32 lowercase ASCII hex chars.
pub fn normalize_md5_hex(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 32 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Constant-time slice equality check for secrets and digests.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[derive(Debug, Clone)]
struct SessionEntry {
    username: String,
    expires_at: Instant,
}

/// Thread-safe in-memory session store and failed-login rate limiter for standalone admin auth.
#[derive(Debug)]
pub struct AdminSessionStore {
    sessions: RwLock<HashMap<String, SessionEntry>>,
    failures: Mutex<Vec<Instant>>,
}

impl Default for AdminSessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AdminSessionStore {
    pub fn new() -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
            failures: Mutex::new(Vec::new()),
        }
    }

    /// Creates a new random session token valid for `ttl` and prunes expired sessions.
    pub fn create(&self, username: &str, ttl: Duration) -> String {
        let token = generate_session_token();
        let now = Instant::now();
        let mut map = self.sessions.write().unwrap();
        map.retain(|_, v| v.expires_at > now);
        map.insert(
            token.clone(),
            SessionEntry {
                username: username.to_string(),
                expires_at: now + ttl,
            },
        );
        token
    }

    /// Returns the authenticated username if `token` exists and has not expired.
    pub fn validate(&self, token: &str) -> Option<String> {
        if token.is_empty() {
            return None;
        }
        let now = Instant::now();
        {
            let map = self.sessions.read().unwrap();
            if let Some(entry) = map.get(token) {
                if entry.expires_at > now {
                    return Some(entry.username.clone());
                }
            } else {
                return None;
            }
        }
        let mut map = self.sessions.write().unwrap();
        if let Some(entry) = map.get(token) {
            if entry.expires_at > now {
                return Some(entry.username.clone());
            }
        }
        map.remove(token);
        None
    }

    /// Extracts the session cookie from `headers` and returns the authenticated username if valid.
    pub fn validate_headers(&self, headers: &HeaderMap) -> Option<String> {
        let token = Self::extract_cookie(headers)?;
        self.validate(&token)
    }

    /// Revokes a session token immediately.
    pub fn revoke(&self, token: &str) {
        if !token.is_empty() {
            self.sessions.write().unwrap().remove(token);
        }
    }

    /// Extracts `cascade_admin_session` from `Cookie` headers.
    pub fn extract_cookie(headers: &HeaderMap) -> Option<String> {
        for value in headers.get_all(axum::http::header::COOKIE) {
            let Ok(raw) = value.to_str() else {
                continue;
            };
            for part in raw.split(';') {
                let Some((k, v)) = part.trim().split_once('=') else {
                    continue;
                };
                if k.trim() == SESSION_COOKIE_NAME {
                    let val = v.trim();
                    if !val.is_empty() {
                        return Some(val.to_string());
                    }
                }
            }
        }
        None
    }

    /// Returns `true` if login attempts are within the allowed rate limit window.
    pub fn check_rate_limit(&self) -> bool {
        let now = Instant::now();
        let mut failures = self.failures.lock().unwrap();
        failures.retain(|t| now.saturating_duration_since(*t) < RATE_LIMIT_WINDOW);
        failures.len() < RATE_LIMIT_MAX_FAILURES
    }

    /// Records a failed login attempt for rate-limiting purposes.
    pub fn record_failure(&self) {
        let now = Instant::now();
        let mut failures = self.failures.lock().unwrap();
        failures.retain(|t| now.saturating_duration_since(*t) < RATE_LIMIT_WINDOW);
        failures.push(now);
    }
}

/// Builds a `Set-Cookie` header value storing the admin session token.
pub fn session_cookie_header(token: &str, max_age_secs: u64, secure: bool) -> String {
    if secure {
        format!(
            "{}={}; Path=/; HttpOnly; SameSite=Lax; Max-Age={}; Secure",
            SESSION_COOKIE_NAME, token, max_age_secs
        )
    } else {
        format!(
            "{}={}; Path=/; HttpOnly; SameSite=Lax; Max-Age={}",
            SESSION_COOKIE_NAME, token, max_age_secs
        )
    }
}

/// Builds a `Set-Cookie` header value that clears the admin session cookie.
pub fn clear_cookie_header(secure: bool) -> String {
    if secure {
        format!(
            "{}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0; Secure",
            SESSION_COOKIE_NAME
        )
    } else {
        format!(
            "{}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0",
            SESSION_COOKIE_NAME
        )
    }
}

fn generate_session_token() -> String {
    let mut bytes = [0u8; 32];
    if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        if file.read_exact(&mut bytes).is_ok() {
            return hex_encode(&bytes);
        }
    }

    // Fallback when `/dev/urandom` is unavailable (non-Unix environments).
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    let seed_a = format!("cascade:{}:{}:{}", nanos, pid, seq);
    let seed_b = format!("session:{}:{}:{}", seq, nanos, pid);
    let digest_a = md5_hex(seed_a.as_bytes());
    let digest_b = md5_hex(seed_b.as_bytes());
    format!("{}{}", digest_a, digest_b)
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_matches_rfc1321_vectors() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"a"), "0cc175b9c0f1b6a831c399e269772661");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(md5_hex(b"admin"), "21232f297a57a5a743894a0e4a801fc3");
        assert_eq!(
            md5_hex(b"message digest"),
            "f96b697d7cb7938d525a2f31aaf161d0"
        );
        assert_eq!(
            md5_hex(b"abcdefghijklmnopqrstuvwxyz"),
            "c3fcd3d76192e4007dfb496cca67e13b"
        );
    }

    #[test]
    fn normalize_md5_accepts_uppercase_and_rejects_invalid() {
        assert_eq!(
            normalize_md5_hex("  21232F297A57A5A743894A0E4A801FC3 "),
            Some("21232f297a57a5a743894a0e4a801fc3".to_string())
        );
        assert_eq!(normalize_md5_hex("short"), None);
        assert_eq!(
            normalize_md5_hex("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"),
            None
        );
    }

    #[test]
    fn ct_eq_checks_exact_bytes() {
        assert!(ct_eq(b"secret", b"secret"));
        assert!(!ct_eq(b"secret", b"secrex"));
        assert!(!ct_eq(b"secret", b"secrets"));
    }

    #[test]
    fn session_store_lifecycle_and_cookie_extraction() {
        let store = AdminSessionStore::new();
        let token = store.create("admin", Duration::from_secs(60));
        assert_eq!(token.len(), 64);
        assert_eq!(store.validate(&token).as_deref(), Some("admin"));

        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::COOKIE,
            format!("other=1; {}={}; theme=dark", SESSION_COOKIE_NAME, token)
                .parse()
                .unwrap(),
        );
        assert_eq!(store.validate_headers(&headers).as_deref(), Some("admin"));

        store.revoke(&token);
        assert_eq!(store.validate(&token), None);

        let expired = store.create("admin", Duration::ZERO);
        assert_eq!(store.validate(&expired), None);
    }
}

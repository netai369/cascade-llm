//! Standalone authentication helpers: pure-Rust RFC 1321 MD5 digest,
//! constant-time equality, bounded in-memory admin sessions, per-client
//! login rate limiting, and CSRF origin verification.

use axum::http::HeaderMap;
use lru::LruCache;
use std::future::Future;
use std::io::Read;
use std::net::{IpAddr, SocketAddr};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const SESSION_COOKIE_NAME: &str = "cascade_admin_session";

const MAX_SESSIONS: usize = 1024;
const MAX_RATE_LIMIT_CLIENTS: usize = 4096;
const RATE_LIMIT_MAX_FAILURES: usize = 20;
const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);

tokio::task_local! {
    static LOGIN_CLIENT_KEY: String;
}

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
/// Unequal lengths never early-return before completing the comparison loop.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = u8::from(a.len() != b.len());
    for i in 0..max_len {
        let xa = a.get(i).copied().unwrap_or(0);
        let yb = b.get(i).copied().unwrap_or(0);
        diff |= xa ^ yb;
    }
    std::hint::black_box(diff) == 0
}

#[derive(Debug, Clone)]
struct SessionEntry {
    username: String,
    expires_at: Instant,
}

/// Per-client failed-login rate limiter backed by a bounded LRU cache.
#[derive(Debug)]
pub struct LoginRateLimiter {
    buckets: Mutex<LruCache<String, Vec<Instant>>>,
}

impl Default for LoginRateLimiter {
    fn default() -> Self {
        Self::new()
    }
}

impl LoginRateLimiter {
    pub fn new() -> Self {
        let cap = NonZeroUsize::new(MAX_RATE_LIMIT_CLIENTS).expect("non-zero rate limit cap");
        Self {
            buckets: Mutex::new(LruCache::new(cap)),
        }
    }

    /// Returns `true` if `client_key` is within the allowed failure budget.
    pub fn check(&self, client_key: &str) -> bool {
        let now = Instant::now();
        let mut cache = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let Some(failures) = cache.get_mut(client_key) else {
            return true;
        };
        failures.retain(|t| now.saturating_duration_since(*t) < RATE_LIMIT_WINDOW);
        if failures.is_empty() {
            cache.pop(client_key);
            return true;
        }
        failures.len() < RATE_LIMIT_MAX_FAILURES
    }

    /// Records a failed login attempt for `client_key`.
    pub fn record_failure(&self, client_key: &str) {
        let now = Instant::now();
        let mut cache = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(failures) = cache.get_mut(client_key) {
            failures.retain(|t| now.saturating_duration_since(*t) < RATE_LIMIT_WINDOW);
            failures.push(now);
        } else {
            cache.put(client_key.to_string(), vec![now]);
        }
    }
}

/// Thread-safe, bounded in-memory session store and per-client failed-login rate limiter.
#[derive(Debug)]
pub struct AdminSessionStore {
    sessions: Mutex<LruCache<String, SessionEntry>>,
    limiter: LoginRateLimiter,
}

impl Default for AdminSessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AdminSessionStore {
    pub fn new() -> Self {
        let cap = NonZeroUsize::new(MAX_SESSIONS).expect("non-zero session cap");
        Self {
            sessions: Mutex::new(LruCache::new(cap)),
            limiter: LoginRateLimiter::new(),
        }
    }

    /// Creates a new CSPRNG session token valid for `ttl`, failing closed if the OS RNG fails.
    pub fn try_create(&self, username: &str, ttl: Duration) -> Result<String, std::io::Error> {
        let token = generate_session_token()?;
        let now = Instant::now();
        let mut cache = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= MAX_SESSIONS {
            let expired: Vec<String> = cache
                .iter()
                .filter(|(_, v)| v.expires_at <= now)
                .map(|(k, _)| k.clone())
                .collect();
            for k in expired {
                cache.pop(&k);
            }
        }
        cache.put(
            token.clone(),
            SessionEntry {
                username: username.to_string(),
                expires_at: now + ttl,
            },
        );
        Ok(token)
    }

    /// Creates a new CSPRNG session token valid for `ttl`.
    /// Panics rather than issuing a predictable token if the OS CSPRNG is unavailable.
    pub fn create(&self, username: &str, ttl: Duration) -> String {
        self.try_create(username, ttl)
            .expect("OS CSPRNG (/dev/urandom) unavailable; refusing predictable session token")
    }

    /// Returns the authenticated username if `token` exists and has not expired.
    pub fn validate(&self, token: &str) -> Option<String> {
        if token.is_empty() {
            return None;
        }
        let now = Instant::now();
        let mut cache = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = cache.get(token) {
            if entry.expires_at > now {
                return Some(entry.username.clone());
            }
        } else {
            return None;
        }
        cache.pop(token);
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
            self.sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop(token);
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

    /// Returns `true` if the current login client (or `"global"` outside a request scope)
    /// is within the allowed failure budget.
    pub fn check_rate_limit(&self) -> bool {
        let key = LOGIN_CLIENT_KEY
            .try_with(Clone::clone)
            .unwrap_or_else(|_| "global".to_string());
        self.limiter.check(&key)
    }

    /// Records a failed login attempt for the current login client (or `"global"`).
    pub fn record_failure(&self) {
        let key = LOGIN_CLIENT_KEY
            .try_with(Clone::clone)
            .unwrap_or_else(|_| "global".to_string());
        self.limiter.record_failure(&key);
    }

    /// Per-client rate-limit check for explicit client identifiers (e.g. client IP).
    pub fn check_rate_limit_for(&self, client_key: &str) -> bool {
        self.limiter.check(client_key)
    }

    /// Per-client failure recorder for explicit client identifiers (e.g. client IP).
    pub fn record_failure_for(&self, client_key: &str) {
        self.limiter.record_failure(client_key);
    }

    #[cfg(test)]
    fn session_count(&self) -> usize {
        self.sessions.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Runs `fut` with `client_key` bound as the task-local login rate-limit bucket.
pub async fn scope_login_client<F, T>(client_key: String, fut: F) -> T
where
    F: Future<Output = T>,
{
    LOGIN_CLIENT_KEY.scope(client_key, fut).await
}

/// Extracts a stable per-client key for login rate limiting.
///
/// When `ConnectInfo` provides a public peer IP, it is used directly so clients
/// cannot spoof `X-Forwarded-For` to evade rate limits. When the peer is
/// loopback/private (or `ConnectInfo` is unavailable behind a reverse proxy),
/// a valid `X-Real-IP` or first-hop `X-Forwarded-For` IP is used if present.
pub fn extract_client_ip(headers: &HeaderMap, peer: Option<SocketAddr>) -> String {
    let is_trusted_proxy = match peer {
        Some(addr) => is_loopback_or_private(addr.ip()),
        None => true,
    };

    if is_trusted_proxy {
        if let Some(ip) = headers
            .get("x-real-ip")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<IpAddr>().ok())
        {
            return ip.to_string();
        }
        if let Some(ip) = headers
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse::<IpAddr>().ok())
        {
            return ip.to_string();
        }
    }

    peer.map(|a| a.ip().to_string())
        .unwrap_or_else(|| "direct".to_string())
}

fn is_loopback_or_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unique_local()
                || v6.is_unicast_link_local()
                || v6.to_ipv4_mapped().is_some_and(|v4| {
                    v4.is_loopback() || v4.is_private() || v4.is_link_local()
                })
        }
    }
}

/// Verifies browser same-origin headers (`Sec-Fetch-Site` / `Origin` vs `Host`)
/// to protect cookie-authenticated endpoints against CSRF.
///
/// Skips verification when:
/// - `x-cascade-admin-key` or `Authorization: Bearer ...` is used (custom headers
///   require CORS preflight and are not CSRF-able from simple browser requests);
/// - both `Origin` and `Sec-Fetch-Site` are absent (non-browser CLI/curl).
pub fn verify_csrf_origin(headers: &HeaderMap) -> bool {
    let has_admin_key = headers
        .get("x-cascade-admin-key")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| !v.trim().is_empty());
    let has_bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .is_some_and(|v| v.len() > 7 && v[..7].eq_ignore_ascii_case("bearer "));
    if has_admin_key || has_bearer {
        return true;
    }

    let sec_fetch_site = headers
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    let origin = headers
        .get(axum::http::header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    if sec_fetch_site.is_none() && origin.is_none() {
        return true;
    }

    if let Some(ref sfs) = sec_fetch_site {
        if sfs != "same-origin" && sfs != "none" {
            return false;
        }
    }

    let Some(origin_raw) = origin else {
        return true;
    };

    let Some((origin_scheme, origin_host)) = parse_origin(origin_raw) else {
        return false;
    };

    if let Some(proto) = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.split(',').next())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
    {
        if origin_scheme != proto {
            return false;
        }
    }

    let Some(host_raw) = headers
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };

    canonical_authority(&origin_scheme, &origin_host)
        == canonical_authority(&origin_scheme, &host_raw.to_ascii_lowercase())
}

fn parse_origin(raw: &str) -> Option<(String, String)> {
    if raw.eq_ignore_ascii_case("null") {
        return None;
    }
    let (scheme_raw, rest) = raw.split_once("://")?;
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    if rest.is_empty() || rest.contains('/') || rest.contains('?') || rest.contains('#') || rest.contains('@') {
        return None;
    }
    Some((scheme, rest.to_ascii_lowercase()))
}

fn canonical_authority(scheme: &str, authority: &str) -> String {
    match scheme {
        "http" => authority.strip_suffix(":80").unwrap_or(authority).to_string(),
        "https" => authority.strip_suffix(":443").unwrap_or(authority).to_string(),
        _ => authority.to_string(),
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

/// Generates a 256-bit hex session token from the OS CSPRNG (`/dev/urandom`).
/// Fails closed with an error if the CSPRNG is unavailable or returns short reads.
pub fn generate_session_token() -> Result<String, std::io::Error> {
    generate_session_token_from(Path::new("/dev/urandom"))
}

pub(crate) fn generate_session_token_from(path: &Path) -> Result<String, std::io::Error> {
    let mut bytes = [0u8; 32];
    let mut file = std::fs::File::open(path)?;
    file.read_exact(&mut bytes)?;
    Ok(hex_encode(&bytes))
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
    fn ct_eq_checks_exact_bytes_and_unequal_lengths() {
        assert!(ct_eq(b"secret", b"secret"));
        assert!(ct_eq(b"", b""));
        assert!(!ct_eq(b"secret", b"secrex"));
        assert!(!ct_eq(b"secret", b"secrets"));
        assert!(!ct_eq(b"secrets", b"secret"));
        assert!(!ct_eq(b"", b"a"));
        assert!(!ct_eq(b"a", b""));
    }

    #[test]
    fn generate_session_token_fails_closed_when_rng_unavailable() {
        let missing = Path::new("/nonexistent/cascade-urandom-test-device");
        assert!(generate_session_token_from(missing).is_err());

        let short_file = std::env::temp_dir().join(format!("cascade-short-rng-{}", std::process::id()));
        std::fs::write(&short_file, [1u8; 8]).unwrap();
        let res = generate_session_token_from(&short_file);
        let _ = std::fs::remove_file(&short_file);
        assert!(res.is_err());

        let token = generate_session_token().unwrap();
        assert_eq!(token.len(), 64);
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

    #[test]
    fn session_store_bounds_capacity_with_lru() {
        let store = AdminSessionStore::new();
        for i in 0..1500 {
            let _ = store.create(&format!("user-{i}"), Duration::from_secs(300));
        }
        assert_eq!(store.session_count(), MAX_SESSIONS);
    }

    #[test]
    fn login_rate_limiter_isolates_per_client() {
        let store = AdminSessionStore::new();
        for _ in 0..RATE_LIMIT_MAX_FAILURES {
            store.record_failure_for("203.0.113.10");
        }
        assert!(!store.check_rate_limit_for("203.0.113.10"));
        assert!(
            store.check_rate_limit_for("203.0.113.11"),
            "one bad actor must not lock out other clients"
        );
    }

    #[test]
    fn verify_csrf_origin_enforces_same_origin_and_skips_cli_or_header_auth() {
        let empty = HeaderMap::new();
        assert!(verify_csrf_origin(&empty));

        let mut header_auth = HeaderMap::new();
        header_auth.insert("x-cascade-admin-key", "secret".parse().unwrap());
        header_auth.insert("origin", "https://evil.example".parse().unwrap());
        assert!(verify_csrf_origin(&header_auth));

        let mut bearer_auth = HeaderMap::new();
        bearer_auth.insert("authorization", "Bearer tok".parse().unwrap());
        bearer_auth.insert("sec-fetch-site", "cross-site".parse().unwrap());
        assert!(verify_csrf_origin(&bearer_auth));

        let mut same_origin_sfs = HeaderMap::new();
        same_origin_sfs.insert("sec-fetch-site", "same-origin".parse().unwrap());
        assert!(verify_csrf_origin(&same_origin_sfs));

        let mut cross_site_sfs = HeaderMap::new();
        cross_site_sfs.insert("sec-fetch-site", "cross-site".parse().unwrap());
        assert!(!verify_csrf_origin(&cross_site_sfs));

        let mut same_site_sfs = HeaderMap::new();
        same_site_sfs.insert("sec-fetch-site", "same-site".parse().unwrap());
        assert!(!verify_csrf_origin(&same_site_sfs));

        let mut matching_origin = HeaderMap::new();
        matching_origin.insert("origin", "https://cascade.example.com".parse().unwrap());
        matching_origin.insert("host", "cascade.example.com".parse().unwrap());
        matching_origin.insert("x-forwarded-proto", "https, http".parse().unwrap());
        assert!(verify_csrf_origin(&matching_origin));

        let mut mismatched_origin = HeaderMap::new();
        mismatched_origin.insert("origin", "https://evil.example.com".parse().unwrap());
        mismatched_origin.insert("host", "cascade.example.com".parse().unwrap());
        assert!(!verify_csrf_origin(&mismatched_origin));

        let mut mismatched_scheme = HeaderMap::new();
        mismatched_scheme.insert("origin", "http://cascade.example.com".parse().unwrap());
        mismatched_scheme.insert("host", "cascade.example.com".parse().unwrap());
        mismatched_scheme.insert("x-forwarded-proto", "https".parse().unwrap());
        assert!(!verify_csrf_origin(&mismatched_scheme));

        let mut null_origin = HeaderMap::new();
        null_origin.insert("origin", "null".parse().unwrap());
        null_origin.insert("host", "cascade.example.com".parse().unwrap());
        assert!(!verify_csrf_origin(&null_origin));
    }
}

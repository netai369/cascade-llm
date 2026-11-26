//! External-access panel data + per-user API key provisioning.
//!
//! The console used to have no answer to "where do I point my app, and with
//! which key?". The URL it showed for the LLM was whatever the last engine
//! wrote into `.env`, and the only credential was the stack-wide
//! `CASCADE_API_KEY`. This module makes the access surface explicit:
//!
//! * the public base URL is derived from the request Caddy forwarded (and from
//!   `CASCADE_PUBLIC_URL` / `DOMAIN` when set), so an engine or domain change
//!   cannot leave a stale hostname on screen;
//! * both API dialects the gateway serves are listed (OpenAI-compatible and
//!   Anthropic Messages);
//! * the internal service key is shown on demand (masked by default);
//! * personal `nbk_…` keys are listed/created/revoked through the billing
//!   service, which already owns the tenant-scoped key store. Cascade proxies
//!   the call with the caller's forward_auth identity, so a key always belongs
//!   to the signed-in user and is metered against that user's tenant.
//!
//! Nothing secret is ever placed in a list response: keys are only returned by
//! the create call (shown once) or the explicit service-key reveal.

use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use serde_json::{json, Value};
use std::sync::Arc;

use crate::state::GatewayState;

const IDENTITY_HEADERS: [&str; 12] = [
    "x-knowledge-user-id",
    "x-knowledge-user-email",
    "x-knowledge-user-name",
    "x-knowledge-user-role",
    "x-knowledge-user-tenant",
    "x-knowledge-user-package",
    "x-knowledge-user-industry",
    "x-org-role",
    "x-org-path",
    "x-org-groups",
    "x-org-overrides",
    "x-knowledge-user-locale",
];

pub fn json_response(body: Value, status: StatusCode) -> Response {
    (
        status,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

fn err(status: StatusCode, message: &str) -> Response {
    json_response(json!({"error": message}), status)
}

fn mask(key: &str) -> String {
    if key.len() <= 8 {
        return "***".to_string();
    }
    let tail: String = key
        .chars()
        .rev()
        .take(4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("***{tail}")
}

/// Parses the first hop of `X-Forwarded-Proto` (`"https"` or `"http"`).
pub fn parse_forwarded_proto(headers: &HeaderMap) -> Option<&'static str> {
    let raw = headers.get("x-forwarded-proto")?.to_str().ok()?;
    let first = raw.split(',').next()?.trim();
    if first.eq_ignore_ascii_case("https") {
        Some("https")
    } else if first.eq_ignore_ascii_case("http") {
        Some("http")
    } else {
        None
    }
}

/// Returns `true` when the first hop of `X-Forwarded-Proto` is `https`.
pub fn request_is_https(headers: &HeaderMap) -> bool {
    parse_forwarded_proto(headers) == Some("https")
}

/// Validates and extracts a single `host[:port]` value from `X-Forwarded-Host` or `Host`,
/// rejecting shell metacharacters, paths, whitespace, or control bytes.
pub fn sanitize_host(raw: &str) -> Option<String> {
    let first = raw.split(',').next()?.trim().trim_end_matches('/');
    if first.is_empty() || first.len() > 253 {
        return None;
    }

    if let Some(after_open) = first.strip_prefix('[') {
        let (addr, rest) = after_open.split_once(']')?;
        if addr.is_empty()
            || !addr
                .bytes()
                .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return None;
        }
        if !rest.is_empty() {
            let port_str = rest.strip_prefix(':')?;
            let port: u16 = port_str.parse().ok()?;
            if port == 0 || !port_str.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
        }
        return Some(first.to_string());
    }

    let (host, port_opt) = match first.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (first, None),
    };
    if host.is_empty()
        || host.starts_with('.')
        || host.ends_with('.')
        || host.contains("..")
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
    {
        return None;
    }
    if let Some(port_str) = port_opt {
        let port: u16 = port_str.parse().ok()?;
        if port == 0 || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    Some(first.to_string())
}

/// Returns `true` when `KNOWLEDGE_PROXY_SECRET` is configured and matches `x-knowledge-proxy-secret`.
fn proxy_secret_verified(state: &GatewayState, headers: &HeaderMap) -> bool {
    let Some(expected) = state
        .config
        .proxy_secret
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    headers
        .get("x-knowledge-proxy-secret")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| crate::auth::ct_eq(v.as_bytes(), expected.as_bytes()))
}

fn check_proxy_secret(state: &GatewayState, headers: &HeaderMap) -> Option<Response> {
    let has_secret = state
        .config
        .proxy_secret
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    if has_secret && !proxy_secret_verified(state, headers) {
        return Some(err(StatusCode::FORBIDDEN, "missing or invalid proxy secret"));
    }
    None
}

/// Validates a billing key id strictly against `^[A-Za-z0-9_-]+$`.
pub fn is_valid_key_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The URL an external client should use. Explicit configuration wins; then
/// the validated headers Caddy sets for this request; only then a local fallback.
fn public_base(state: &GatewayState, headers: &HeaderMap) -> String {
    if let Some(url) = state
        .config
        .public_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return url.trim_end_matches('/').to_string();
    }
    let domain = std::env::var("DOMAIN").unwrap_or_default();
    let domain = domain.trim();
    if !domain.is_empty() && domain != "localhost" && !domain.starts_with("127.") {
        if let Some(clean_domain) = sanitize_host(domain) {
            return format!("https://{}", clean_domain);
        }
    }
    let host = headers
        .get("x-forwarded-host")
        .and_then(|v| v.to_str().ok())
        .and_then(sanitize_host)
        .or_else(|| {
            headers
                .get(axum::http::header::HOST)
                .and_then(|v| v.to_str().ok())
                .and_then(sanitize_host)
        })
        .unwrap_or_else(|| "localhost".to_string());
    let default_proto = if state.config.standalone
        || host.starts_with("localhost")
        || host.starts_with("127.")
        || host.starts_with("0.0.0.0")
    {
        "http"
    } else {
        "https"
    };
    let proto = parse_forwarded_proto(headers).unwrap_or(default_proto);
    format!("{}://{}", proto, host)
}

fn endpoint_catalog() -> Value {
    // Keep this list complete: it is the only place an operator can discover a
    // route without reading the router. `service` = the stack-wide bearer
    // (/api2), `user` = a personal nbk_ key (/api/llm/v1). The billing gateway
    // only proxies the OpenAI subset, so Anthropic and rerank are service-only.
    json!([
        {"method": "POST", "path": "/v1/chat/completions", "family": "openai", "auth": ["service", "user"], "purpose": "Chat — the default entrypoint"},
        {"method": "GET",  "path": "/v1/models", "family": "openai", "auth": ["service", "user"], "purpose": "Model discovery"},
        {"method": "GET",  "path": "/v1/models/:id", "family": "openai", "auth": ["service", "user"], "purpose": "Retrieve model details"},
        {"method": "POST", "path": "/v1/embeddings", "family": "openai", "auth": ["service", "user"], "purpose": "Embeddings (bge-m3)"},
        {"method": "POST", "path": "/v1/rerank", "family": "openai", "auth": ["service"], "purpose": "Cross-encoder rerank"},
        {"method": "POST", "path": "/v1/images/generations", "family": "openai", "auth": ["service", "user"], "purpose": "Image generation"},
        {"method": "POST", "path": "/v1/video/generations", "family": "openai", "auth": ["service"], "purpose": "Video generation"},
        {"method": "POST", "path": "/v1/audio/speech", "family": "openai", "auth": ["service", "user"], "purpose": "Text-to-speech"},
        {"method": "POST", "path": "/v1/audio/transcriptions", "family": "openai", "auth": ["service", "user"], "purpose": "Speech-to-text"},
        {"method": "POST", "path": "/v1/audio/diarize", "family": "openai", "auth": ["service"], "purpose": "Speaker diarization"},
        {"method": "WS",   "path": "/v1/realtime", "family": "openai", "auth": ["service"], "purpose": "OpenAI-Realtime-compatible streaming STT"},
        {"method": "POST", "path": "/v1/rag/extract", "family": "rag", "auth": ["service"], "purpose": "Heavy RAG extraction job"},
        {"method": "POST", "path": "/extraction/v1/chat/completions", "family": "extraction", "auth": ["service"], "purpose": "Structured document extraction completions"},
        {"method": "POST", "path": "/v1/messages", "family": "anthropic", "auth": ["service"], "purpose": "Anthropic Messages API"},
        {"method": "POST", "path": "/v1/messages/count_tokens", "family": "anthropic", "auth": ["service"], "purpose": "Anthropic token counting"},
    ])
}

pub async fn access_info(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    let base = public_base(&state, &headers);
    let service_key = state.config.service_api_key.clone();
    let trusted_identity = proxy_secret_verified(&state, &headers);
    let identity = if trusted_identity {
        headers
            .get("x-knowledge-user-id")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    } else {
        ""
    };
    let email = if trusted_identity {
        headers
            .get("x-knowledge-user-email")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    } else {
        ""
    };

    if state.config.standalone {
        let header_hint = if service_key.is_some() {
            "Authorization: Bearer <CASCADE_API_KEY>"
        } else {
            "None required (set CASCADE_API_KEY to enforce)"
        };
        let anthropic_token = if service_key.is_some() {
            "export ANTHROPIC_AUTH_TOKEN=<CASCADE_API_KEY>".to_string()
        } else {
            "export ANTHROPIC_AUTH_TOKEN=not-required".to_string()
        };
        return json_response(
            json!({
                "standalone": true,
                "public_base": base,
                "signed_in": {"user_id": identity, "email": email},
                "service": {
                    "base_url": format!("{}/v1", base),
                    "internal_url": format!("http://localhost:{}/v1", state.config.listen_port),
                    "header": header_hint,
                    "key_set": service_key.is_some(),
                    "key_masked": service_key.as_deref().map(mask),
                    "scope": "Full standalone gateway surface (OpenAI, Anthropic Messages, Audio, Images, Embeddings, Realtime).",
                },
                "user_keys": {
                    "base_url": format!("{}/v1", base),
                    "header": header_hint,
                    "billing_url": "/billing/",
                    "billing_available": state.config.billing_url.is_some(),
                    "scope": "Standalone mode has no external billing service; configure CASCADE_API_KEY in .env to require a client bearer token.",
                },
                "endpoints": endpoint_catalog(),
                "endpoints_note": "Point OpenAI-compatible SDKs to the /v1 base URL above and Anthropic SDKs (such as Claude Code) to the root gateway URL.",
                "claude_code": {
                    "base_url": base.clone(),
                    "env": [
                        format!("export ANTHROPIC_BASE_URL={}", base),
                        anthropic_token,
                        "export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1".to_string(),
                    ],
                    "models": ["claude-netai-hybrid", "claude-netai-main", "claude-netai-aux"],
                    "note": "Claude Code only accepts discovered ids that start with `claude` or `anthropic`; these three are advertised as aliases and the Messages route retargets them to the gateway identity.",
                },
            }),
            StatusCode::OK,
        );
    }

    json_response(
        json!({
            "standalone": false,
            "public_base": base,
            "signed_in": {"user_id": identity, "email": email},
            "service": {
                "base_url": format!("{}/api2", base),
                "internal_url": "http://netai-cascade-llm:3000/v1",
                "header": "Authorization: Bearer <service key>",
                "key_set": service_key.is_some(),
                "key_masked": service_key.as_deref().map(mask),
                "scope": "Full gateway surface (all endpoints, including Anthropic and realtime). Share only inside the trust boundary.",
            },
            "user_keys": {
                "base_url": format!("{}/api/llm/v1", base),
                "header": "Authorization: Bearer nbk_…",
                "billing_url": "/billing/",
                "billing_available": state.config.billing_url.is_some(),
                "scope": "Tenant-scoped, metered per user. OpenAI-compatible chat, models, embeddings, images and audio.",
            },
            "endpoints": endpoint_catalog(),
            "endpoints_note": "`service` = the /api2 base URL and reaches every row. `personal` = the /api/llm/v1 base URL with an nbk_ key; it goes through the metered billing gateway, which proxies only chat, models, embeddings, images and audio. Anthropic Messages, rerank, diarize, realtime, video, extraction and RAG extraction are service-key only.",
            "claude_code": {
                "base_url": format!("{}/api2", base),
                "env": [
                    format!("export ANTHROPIC_BASE_URL={}/api2", base),
                    "export ANTHROPIC_AUTH_TOKEN=<service key>".to_string(),
                    "export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1".to_string(),
                ],
                "models": ["claude-netai-hybrid", "claude-netai-main", "claude-netai-aux"],
                "note": "Claude Code only accepts discovered ids that start with `claude` or `anthropic`; these three are advertised as aliases and the Messages route retargets them to the gateway identity. Without discovery, the built-in claude-* aliases also work.",
            },
        }),
        StatusCode::OK,
    )
}

/// Explicit reveal of the stack service key. Admin-gated by the router layer
/// (Caddy injects x-cascade-admin-key only for an authenticated admin session).
pub async fn reveal_service_key(State(state): State<Arc<GatewayState>>) -> Response {
    match state.config.service_api_key.as_deref() {
        Some(key) if !key.is_empty() => json_response(json!({"key": key}), StatusCode::OK),
        _ => err(StatusCode::NOT_FOUND, "CASCADE_API_KEY is not configured on this gateway"),
    }
}

fn billing_url(state: &GatewayState) -> Option<String> {
    state
        .config
        .billing_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_string())
}

fn upstream_request(
    state: &GatewayState,
    headers: &HeaderMap,
    method: reqwest::Method,
    path: &str,
) -> Option<reqwest::RequestBuilder> {
    let base = billing_url(state)?;
    let mut req = state.http_client.request(method, format!("{}{}", base, path));
    // Forward caller identity headers ONLY when verified via KNOWLEDGE_PROXY_SECRET.
    if proxy_secret_verified(state, headers) {
        if let Some(secret) = state
            .config
            .proxy_secret
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            req = req.header("x-knowledge-proxy-secret", secret);
        }
        for name in IDENTITY_HEADERS {
            if let Some(value) = headers.get(name) {
                req = req.header(name, value);
            }
        }
    }
    Some(req)
}

fn billing_error(e: reqwest::Error) -> Response {
    json_response(
        json!({
            "error": format!("billing service unavailable: {}", e),
            "hint": "The billing profile owns the per-user key store. Enable it (scripts/compose-up.sh --billing up -d) or create keys at /billing/.",
        }),
        StatusCode::BAD_GATEWAY,
    )
}

async fn relay(resp: reqwest::Response) -> Response {
    let status = resp.status();
    let body: Value = resp
        .json()
        .await
        .unwrap_or_else(|_| json!({"error": "billing returned a non-JSON response"}));
    json_response(body, status)
}

pub async fn list_keys(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    if let Some(resp) = check_proxy_secret(&state, &headers) {
        return resp;
    }
    let Some(req) = upstream_request(&state, &headers, reqwest::Method::GET, "/billing/api/keys")
    else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "billing integration disabled (BILLING_URL empty)");
    };
    match req.send().await {
        Ok(resp) => relay(resp).await,
        Err(e) => billing_error(e),
    }
}

pub async fn create_key(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Some(resp) = check_proxy_secret(&state, &headers) {
        return resp;
    }
    let Some(req) = upstream_request(&state, &headers, reqwest::Method::POST, "/billing/api/keys")
    else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "billing integration disabled (BILLING_URL empty)");
    };
    match req
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(body)
        .send()
        .await
    {
        Ok(resp) => relay(resp).await,
        Err(e) => billing_error(e),
    }
}

pub async fn delete_key(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Some(resp) = check_proxy_secret(&state, &headers) {
        return resp;
    }
    if !is_valid_key_id(&id) {
        return err(StatusCode::BAD_REQUEST, "invalid key id");
    }
    let path = format!("/billing/api/keys/{}", id);
    let Some(req) = upstream_request(&state, &headers, reqwest::Method::DELETE, &path) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "billing integration disabled (BILLING_URL empty)");
    };
    match req.send().await {
        Ok(resp) => relay(resp).await,
        Err(e) => billing_error(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_host_rejects_shell_injection_and_paths() {
        assert_eq!(sanitize_host("example.com"), Some("example.com".to_string()));
        assert_eq!(
            sanitize_host("api.example.com:8443"),
            Some("api.example.com:8443".to_string())
        );
        assert_eq!(sanitize_host("[::1]:3000"), Some("[::1]:3000".to_string()));
        assert_eq!(
            sanitize_host("first.example.com, proxy.internal"),
            Some("first.example.com".to_string())
        );
        assert_eq!(sanitize_host("evil.com\nexport FOO=bar"), None);
        assert_eq!(sanitize_host("evil.com;rm -rf /"), None);
        assert_eq!(sanitize_host("evil.com$(id)"), None);
        assert_eq!(sanitize_host("evil.com/path"), None);
        assert_eq!(sanitize_host("evil.com:0"), None);
        assert_eq!(sanitize_host(".."), None);
        assert_eq!(sanitize_host(""), None);
    }

    #[test]
    fn parse_forwarded_proto_uses_first_hop_only() {
        let mut h = HeaderMap::new();
        h.insert("x-forwarded-proto", "https, http".parse().unwrap());
        assert_eq!(parse_forwarded_proto(&h), Some("https"));
        assert!(request_is_https(&h));

        h.insert("x-forwarded-proto", "http, https".parse().unwrap());
        assert_eq!(parse_forwarded_proto(&h), Some("http"));
        assert!(!request_is_https(&h));

        h.insert("x-forwarded-proto", "https; evil=1".parse().unwrap());
        assert_eq!(parse_forwarded_proto(&h), None);
        assert!(!request_is_https(&h));
    }

    #[test]
    fn valid_key_id_matches_strict_slug() {
        assert!(is_valid_key_id("k_0123abcd-EF"));
        assert!(!is_valid_key_id(""));
        assert!(!is_valid_key_id("."));
        assert!(!is_valid_key_id(".."));
        assert!(!is_valid_key_id("%2e%2e"));
        assert!(!is_valid_key_id("k_1/../../admin"));
        assert!(!is_valid_key_id("k_1?x=1"));
    }

    #[test]
    fn endpoint_catalog_reflects_live_routes() {
        let catalog = endpoint_catalog();
        let entries = catalog.as_array().expect("catalog must be an array");
        let paths: Vec<&str> = entries
            .iter()
            .filter_map(|e| e.get("path").and_then(|p| p.as_str()))
            .collect();
        assert!(!paths.contains(&"/v1/completions"));
        assert!(paths.contains(&"/v1/models/:id"));
        assert!(paths.contains(&"/v1/video/generations"));
        assert!(paths.contains(&"/extraction/v1/chat/completions"));
    }
}

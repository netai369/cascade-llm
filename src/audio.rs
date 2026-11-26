use axum::{
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, HeaderName, StatusCode},
    response::Response,
};
use http_body_util::BodyExt;
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;
use tracing::{info, warn};

use crate::registry;
use crate::state::{passthrough_usage, GatewayState};
use crate::usage::UsageEvent;

/// The audio path prefix every STT/TTS service in this stack exposes.
pub const AUDIO_PREFIX: &str = "/v1/audio";

const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

fn connection_header_tokens(headers: &HeaderMap) -> Vec<String> {
    headers
        .get_all(axum::http::header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|part| !part.is_empty())
        .collect()
}

/// Copies upstream response headers onto the client response using `append`
/// so multi-valued headers (such as `Set-Cookie`, `Vary`, or custom headers)
/// are preserved rather than overwritten, while stripping framing
/// (`content-length`) and RFC 9110 hop-by-hop headers.
pub(crate) fn copy_sanitized_response_headers_append(src: &HeaderMap, dst: &mut HeaderMap) {
    let conn_tokens = connection_header_tokens(src);
    for (key, value) in src.iter() {
        let lower = key.as_str();
        if lower == "content-length"
            || HOP_BY_HOP_HEADERS.contains(&lower)
            || conn_tokens.iter().any(|t| t == lower)
        {
            continue;
        }
        if let Ok(name) = HeaderName::from_bytes(key.as_str().as_bytes()) {
            dst.append(name, value.clone());
        }
    }
}

/// Compose an upstream audio URL from a configured base and a request path.
pub fn audio_target(base: &str, path: &str) -> String {
    let host = {
        let b = base.trim_end_matches('/');
        b.strip_suffix(AUDIO_PREFIX).unwrap_or(b)
    };
    let leaf = {
        let p = path.trim_start_matches('/').trim_end_matches('/');
        p.strip_prefix("v1/audio")
            .map(|r| r.trim_start_matches('/'))
            .unwrap_or(p)
    };
    format!("{}{}/{}", host, AUDIO_PREFIX, leaf)
}

fn compose_audio_node_url(endpoint_url: &str, req_path: &str) -> String {
    let trimmed = endpoint_url.trim().trim_end_matches('/');
    let leaf = req_path
        .trim_start_matches('/')
        .trim_end_matches('/')
        .strip_prefix("v1/audio/")
        .unwrap_or("transcriptions");

    let lower = trimmed.to_ascii_lowercase();
    if lower.ends_with("/v1/audio/transcriptions") && leaf != "transcriptions" {
        let base = &trimmed[..trimmed.len() - "/transcriptions".len()];
        return format!("{base}/{leaf}");
    }
    if lower.ends_with("/v1/audio/speech") && leaf != "speech" {
        let base = &trimmed[..trimmed.len() - "/speech".len()];
        return format!("{base}/{leaf}");
    }
    if lower.ends_with("/v1/audio") {
        return audio_target(trimmed, req_path);
    }
    if lower.ends_with("/v1") {
        return format!("{trimmed}/audio/{leaf}");
    }
    if let Ok(parsed) = reqwest::Url::parse(trimmed) {
        if (parsed.path().is_empty() || parsed.path() == "/") && parsed.query().is_none() {
            return audio_target(trimmed, req_path);
        }
    }
    trimmed.to_string()
}

fn is_multipart_form_data(content_type: &str) -> bool {
    content_type
        .split(';')
        .next()
        .is_some_and(|media| media.trim().eq_ignore_ascii_case("multipart/form-data"))
}

fn extract_boundary(content_type: &str) -> Option<String> {
    if !is_multipart_form_data(content_type) {
        return None;
    }
    content_type
        .split(';')
        .skip(1)
        .map(str::trim)
        .find_map(|param| {
            let (k, v) = param.split_once('=')?;
            if k.trim().eq_ignore_ascii_case("boundary") {
                let cleaned = v.trim().trim_matches('"').trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_string());
                }
            }
            None
        })
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn split_bytes<'a>(hay: &'a [u8], delim: &[u8]) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    let mut rest = hay;
    while let Some(pos) = find_bytes(rest, delim) {
        out.push(&rest[..pos]);
        rest = &rest[pos + delim.len()..];
    }
    out.push(rest);
    out
}

fn part_disposition_name(headers_bytes: &[u8]) -> Option<String> {
    let headers = String::from_utf8_lossy(headers_bytes);
    for line in headers.split(['\r', '\n']).filter(|l| !l.trim().is_empty()) {
        let Some((hdr_name, hdr_val)) = line.split_once(':') else {
            continue;
        };
        if !hdr_name.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for param in hdr_val.split(';').map(str::trim) {
            let Some((k, v)) = param.split_once('=') else {
                continue;
            };
            if k.trim().eq_ignore_ascii_case("name") {
                return Some(v.trim().trim_matches('"').to_string());
            }
        }
    }
    None
}

/// Rewrites or inserts the `name="model"` form field in a `multipart/form-data`
/// body while preserving all other parts (including binary files and any
/// uploaded file with `filename="model"`) verbatim.
pub fn force_model_multipart(body: &[u8], content_type: &str, model: &str) -> Option<Vec<u8>> {
    let boundary = extract_boundary(content_type)?;
    let delim = format!("--{boundary}").into_bytes();
    let parts = split_bytes(body, &delim);
    if parts.len() <= 1 {
        return None;
    }

    let mut found_model = false;
    let mut changed = false;
    let mut rewritten: Vec<Vec<u8>> = Vec::with_capacity(parts.len() + 1);

    for part in &parts {
        let Some(head_end) = find_bytes(part, b"\r\n\r\n") else {
            rewritten.push(part.to_vec());
            continue;
        };
        let is_model_field = part_disposition_name(&part[..head_end]).as_deref() == Some("model");
        if !is_model_field {
            rewritten.push(part.to_vec());
            continue;
        }
        found_model = true;
        let value = &part[head_end + 4..];
        let trailer: &[u8] = if value.ends_with(b"\r\n") { b"\r\n" } else { b"" };
        let mut out = part[..head_end + 4].to_vec();
        out.extend_from_slice(model.as_bytes());
        out.extend_from_slice(trailer);
        if out.as_slice() != *part {
            changed = true;
        }
        rewritten.push(out);
    }

    if !found_model {
        let model_part = format!(
            "\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
        )
        .into_bytes();
        if let Some(close_idx) = rewritten.iter().rposition(|p| p.starts_with(b"--")) {
            if close_idx > 0 && !rewritten[close_idx - 1].ends_with(b"\r\n") {
                rewritten[close_idx - 1].extend_from_slice(b"\r\n");
            }
            rewritten.insert(close_idx, model_part);
        } else {
            if let Some(last) = rewritten.last_mut() {
                if !last.ends_with(b"\r\n") {
                    last.extend_from_slice(b"\r\n");
                }
            }
            rewritten.push(model_part);
            rewritten.push(b"--\r\n".to_vec());
        }
        changed = true;
    }

    if !changed {
        return None;
    }

    let mut out = Vec::with_capacity(body.len() + model.len() + 64);
    for (i, part) in rewritten.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(&delim);
        }
        out.extend_from_slice(part);
    }
    Some(out)
}

fn extract_multipart_field(body: &[u8], content_type: &str, field: &str) -> Option<String> {
    let boundary = extract_boundary(content_type)?;
    let delim = format!("--{boundary}").into_bytes();
    for part in split_bytes(body, &delim) {
        let Some(head_end) = find_bytes(part, b"\r\n\r\n") else {
            continue;
        };
        if part_disposition_name(&part[..head_end]).as_deref() == Some(field) {
            let val = &part[head_end + 4..];
            let trimmed = String::from_utf8_lossy(val).trim().to_string();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

/// Where one audio call goes: a registry node (roles `speech` /
/// `transcription`) or the static `TTS_URL` / `STT_URL` fallback.
struct AudioUpstream {
    url: String,
    bearer: Option<String>,
    node_id: Option<String>,
    /// Model forced onto the request body (hosted/alias node), if any.
    model: Option<String>,
}

fn unavailable_audio_response(role: &str) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": format!("No healthy {role} backend is available; start the configured native/container service and check its health."),
            "type": "cascade_backend_unavailable",
            "backend": role,
            "code": 503
        }
    });
    Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// Registry-first selection with weighted round-robin / least-latency.
/// When nodes are registered for `role` and all are inactive/unhealthy, returns
/// `503` instead of leaking traffic to an unconfigured static fallback.
async fn select_audio_upstream(
    state: &Arc<GatewayState>,
    role: &str,
    static_base: &str,
    static_key: Option<String>,
    path: &str,
) -> Result<AudioUpstream, Response> {
    let (node, had_registered_pool) = {
        let registry = state.registry.read().await;
        let had_pool = registry.nodes().iter().any(|n| n.role == role);
        (registry.pick(role), had_pool)
    };
    if let Some(node) = node {
        let url = compose_audio_node_url(&node.endpoint_url, path);
        info!("AUDIO_NODE: {} -> {} ({})", role, url, node.id);
        return Ok(AudioUpstream {
            url,
            bearer: node.bearer_token,
            node_id: Some(node.id),
            model: node.model,
        });
    }
    if had_registered_pool {
        return Err(unavailable_audio_response(role));
    }
    Ok(AudioUpstream {
        url: audio_target(static_base, path),
        bearer: static_key,
        node_id: None,
        model: None,
    })
}

pub async fn tts_handler(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    let static_base = state.runtime.read().await.tts_url.clone();
    let upstream = match select_audio_upstream(
        &state,
        "speech",
        &static_base,
        state.config.tts_api_key.clone(),
        req.uri().path(),
    )
    .await
    {
        Ok(u) => u,
        Err(resp) => return resp,
    };
    info!("TTS proxy: {} -> {}", req.uri(), upstream.url);
    proxy_request(state, req, upstream, "audio_speech", "tts", true).await
}

pub async fn stt_handler(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    let static_base = state.runtime.read().await.stt_url.clone();
    let upstream = match select_audio_upstream(
        &state,
        "transcription",
        &static_base,
        state.config.stt_api_key.clone(),
        req.uri().path(),
    )
    .await
    {
        Ok(u) => u,
        Err(resp) => return resp,
    };
    info!("STT proxy: {} -> {}", req.uri(), upstream.url);
    proxy_request(state, req, upstream, "audio_transcription", "stt", false).await
}

/// Speaker diarization (`/v1/audio/diarize`) — honors active `transcription`
/// pool nodes first and falls back to `STT_URL` when none are registered.
pub async fn stt_diarize_handler(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    let static_base = state.runtime.read().await.stt_url.clone();
    let upstream = match select_audio_upstream(
        &state,
        "transcription",
        &static_base,
        state.config.stt_api_key.clone(),
        req.uri().path(),
    )
    .await
    {
        Ok(u) => u,
        Err(resp) => return resp,
    };
    info!("STT diarize proxy: {} -> {}", req.uri(), upstream.url);
    proxy_request(state, req, upstream, "audio_transcription", "stt", false).await
}

async fn proxy_request(
    state: Arc<GatewayState>,
    req: Request<Body>,
    upstream: AudioUpstream,
    usage_kind: &'static str,
    usage_route: &'static str,
    stream_response: bool,
) -> Response {
    let started = Instant::now();
    let method = req.method().clone();
    let headers = req.headers().clone();
    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();

    let body_bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Body::from("Failed to read request body"))
                .unwrap();
        }
    };
    // Metering reads the caller's original body; the node receives the rewrite.
    let request_bytes = body_bytes.clone();
    let forced_model = upstream
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty());
    let send_bytes: Vec<u8> = match forced_model {
        Some(model) => {
            let rewritten = if is_multipart_form_data(&content_type) {
                force_model_multipart(&body_bytes, &content_type, model)
            } else {
                registry::force_model_json(&body_bytes, model)
            };
            rewritten.unwrap_or_else(|| body_bytes.to_vec())
        }
        None => body_bytes.to_vec(),
    };
    let fallback_model = forced_model.map(ToString::to_string).or_else(|| {
        if usage_kind == "audio_speech" {
            Some(state.config.tts_model_name.clone())
        } else {
            Some(state.config.stt_model_name.clone())
        }
    });

    // Content-length is recomputed by reqwest: a model rewrite changes it.
    // Gateway credentials (`authorization`, `cookie`, `x-api-key`, `x-cascade-admin-key`)
    // and hop-by-hop headers are stripped; the upstream sees only its own bearer.
    let mut proxy_req = crate::config::copy_sanitized_proxy_headers(
        &headers,
        state.http_client.request(method, &upstream.url),
    );
    if let Some(token) = upstream.bearer.as_deref().filter(|t| !t.is_empty()) {
        proxy_req = proxy_req.bearer_auth(token);
    }

    match proxy_req.body(send_bytes).send().await {
        Ok(resp) => {
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            if let Some(id) = &upstream.node_id {
                let latency = started.elapsed().as_millis() as u64;
                state.registry.write().await.record_request_latency(id, latency);
            }
            let mut response = if stream_response && status.is_success() {
                state.usage.record(meter_audio(
                    &headers,
                    &content_type,
                    fallback_model.as_deref(),
                    usage_kind,
                    usage_route,
                    status.as_u16(),
                    &request_bytes,
                    &[],
                    started,
                ));
                Response::new(Body::from_stream(resp.bytes_stream()))
            } else {
                let body = match resp.bytes().await {
                    Ok(b) => b,
                    Err(_) => {
                        return Response::builder()
                            .status(StatusCode::BAD_GATEWAY)
                            .body(Body::from("Failed to read upstream response"))
                            .unwrap();
                    }
                };
                if status.is_success() {
                    state.usage.record(meter_audio(
                        &headers,
                        &content_type,
                        fallback_model.as_deref(),
                        usage_kind,
                        usage_route,
                        status.as_u16(),
                        &request_bytes,
                        &body,
                        started,
                    ));
                }
                Response::new(Body::from(body))
            };
            *response.status_mut() = status;
            copy_sanitized_response_headers_append(&resp_headers, response.headers_mut());
            response
        }
        Err(e) => {
            warn!("Audio proxy error: {}", e);
            Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .body(Body::from(format!("Proxy error: {}", e)))
                .unwrap()
        }
    }
}

/// Usage for a proxied audio call. TTS (`audio_speech`) bills input characters;
/// STT (`audio_transcription`) bills the response's `duration` in seconds.
#[allow(clippy::too_many_arguments)]
fn meter_audio(
    headers: &HeaderMap,
    content_type: &str,
    fallback_model: Option<&str>,
    kind: &str,
    route: &str,
    status: u16,
    request: &[u8],
    response: &[u8],
    started: Instant,
) -> UsageEvent {
    let mut ev = passthrough_usage(headers, kind, route, status, started);
    let req_json: Value = serde_json::from_slice(request).unwrap_or(Value::Null);
    let resp_json: Value = serde_json::from_slice(response).unwrap_or(Value::Null);
    let multipart_model = if is_multipart_form_data(content_type) {
        extract_multipart_field(request, content_type, "model")
    } else {
        None
    };

    ev.model = resp_json
        .get("model")
        .and_then(|m| m.as_str())
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            fallback_model
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(ToString::to_string)
        })
        .or_else(|| {
            req_json
                .get("model")
                .and_then(|m| m.as_str())
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(ToString::to_string)
        })
        .or(multipart_model)
        .unwrap_or_default();

    match kind {
        "audio_speech" => {
            ev.characters = req_json
                .get("input")
                .and_then(|v| v.as_str())
                .map(|s| s.chars().count() as u64)
                .unwrap_or(0);
        }
        _ => {
            ev.audio_seconds = extract_stt_duration(&resp_json);
        }
    }
    ev
}

fn extract_stt_duration(resp_json: &Value) -> f64 {
    if let Some(d) = resp_json.get("duration").and_then(|v| v.as_f64()) {
        return d.max(0.0);
    }
    if let Some(d) = resp_json
        .pointer("/usage/seconds")
        .and_then(|v| v.as_f64())
    {
        return d.max(0.0);
    }
    if let Some(segments) = resp_json.get("segments").and_then(|s| s.as_array()) {
        if let Some(max_end) = segments
            .iter()
            .filter_map(|seg| seg.get("end").and_then(|e| e.as_f64()))
            .reduce(f64::max)
        {
            return max_end.max(0.0);
        }
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cascade_features::MetricsRegistry, config::AppConfig, db::Db,
        registry::RegisterUpstreamRequest, router::build_router,
    };
    use axum::http::HeaderValue;
    use axum::routing::post;
    use axum::Router;

    #[test]
    fn force_model_multipart_case_insensitive_and_ignores_filename_model() {
        let body = b"--Bound\r\nContent-Disposition: form-data; name=\"file\"; filename=\"model\"\r\nContent-Type: audio/wav\r\n\r\nAUDIO_BYTES\r\n--Bound\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nold-model\r\n--Bound--\r\n";
        let out = force_model_multipart(
            body,
            "Multipart/Form-Data; BOUNDARY=\"Bound\"",
            "new-model",
        )
        .expect("should rewrite model");
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("filename=\"model\""));
        assert!(text.contains("AUDIO_BYTES"));
        assert!(text.contains("name=\"model\"\r\n\r\nnew-model\r\n"));
        assert!(!text.contains("old-model"));
    }

    #[test]
    fn force_model_multipart_inserts_missing_model_field() {
        let body = b"--B1\r\nContent-Disposition: form-data; name=\"file\"; filename=\"model\"\r\nContent-Type: audio/wav\r\n\r\nRIFFDATA\r\n--B1--\r\n";
        let out = force_model_multipart(
            body,
            "MULTIPART/FORM-DATA; boundary=B1",
            "whisper-large-v3",
        )
        .expect("should insert missing model");
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("filename=\"model\""));
        assert!(text.contains("RIFFDATA"));
        assert!(text.contains("--B1\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-large-v3\r\n--B1--\r\n"));
    }

    #[test]
    fn meter_audio_extracts_multipart_model_and_segment_duration() {
        let body = b"--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nclient-stt\r\n--B--\r\n";
        let resp = br#"{"text":"hello","segments":[{"start":0.0,"end":1.2},{"start":1.2,"end":3.75}]}"#;
        let ev = meter_audio(
            &HeaderMap::new(),
            "multipart/form-data; boundary=B",
            None,
            "audio_transcription",
            "stt",
            200,
            body,
            resp,
            Instant::now(),
        );
        assert_eq!(ev.model, "client-stt");
        assert!((ev.audio_seconds - 3.75).abs() < 1e-9);
    }

    #[test]
    fn copy_sanitized_response_headers_append_preserves_multi_values() {
        let mut src = HeaderMap::new();
        src.append("set-cookie", HeaderValue::from_static("a=1"));
        src.append("set-cookie", HeaderValue::from_static("b=2"));
        src.insert("content-length", HeaderValue::from_static("999"));
        src.insert("connection", HeaderValue::from_static("keep-alive"));
        let mut dst = HeaderMap::new();
        copy_sanitized_response_headers_append(&src, &mut dst);
        let cookies: Vec<&str> = dst
            .get_all("set-cookie")
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(cookies, vec!["a=1", "b=2"]);
        assert!(dst.get("content-length").is_none());
        assert!(dst.get("connection").is_none());
    }

    #[tokio::test]
    async fn inactive_audio_pool_returns_503_instead_of_static_fallback() {
        let static_hit = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let static_hit_c = static_hit.clone();
        let fake_static = Router::new().fallback(move || {
            let hit = static_hit_c.clone();
            async move {
                hit.store(true, std::sync::atomic::Ordering::SeqCst);
                StatusCode::OK
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let static_addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_static).await.unwrap() });

        let mut cfg = AppConfig::from_env();
        cfg.stt_url = format!("http://{static_addr}/v1/audio");
        let state = Arc::new(GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        ));
        let reg_res = state.registry.write().await.upsert(
            "transcription",
            RegisterUpstreamRequest {
                id: Some("stt-1".to_string()),
                endpoint_url: Some("http://127.0.0.1:9/v1/audio/transcriptions".to_string()),
                ..Default::default()
            },
        );
        state.registry.write().await.set_active(&reg_res.node.id, false);

        let app = build_router(state);
        let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gw_addr = gw_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(gw_listener, app).await.unwrap() });

        let resp = reqwest::Client::new()
            .post(format!("http://{gw_addr}/v1/audio/transcriptions"))
            .header("content-type", "multipart/form-data; boundary=B")
            .body("--B--\r\n")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(!static_hit.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn stt_diarize_uses_transcription_node_with_auth_and_latency() {
        let seen_auth = Arc::new(tokio::sync::Mutex::new(None::<String>));
        let seen_auth_c = seen_auth.clone();
        let fake_stt = Router::new().route(
            "/v1/audio/diarize",
            post(move |headers: HeaderMap| {
                let seen_auth = seen_auth_c.clone();
                async move {
                    *seen_auth.lock().await = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string);
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        r#"{"text":"hi","duration":1.5,"model":"diarize-m"}"#,
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stt_addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_stt).await.unwrap() });

        let mut cfg = AppConfig::from_env();
        cfg.stt_url = "http://127.0.0.1:9/v1/audio".to_string();
        let state = Arc::new(GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        ));
        let node_id = state
            .registry
            .write()
            .await
            .upsert(
                "transcription",
                RegisterUpstreamRequest {
                    endpoint_url: Some(format!("http://{stt_addr}/v1/audio/transcriptions")),
                    bearer_token: Some("stt-node-tok".to_string()),
                    model: Some("diarize-alias".to_string()),
                    ..Default::default()
                },
            )
            .node
            .id;

        let app = build_router(state.clone());
        let gw_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gw_addr = gw_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(gw_listener, app).await.unwrap() });

        let resp = reqwest::Client::new()
            .post(format!("http://{gw_addr}/v1/audio/diarize"))
            .header("content-type", "multipart/form-data; boundary=B")
            .body("--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRIFF\r\n--B--\r\n")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(seen_auth.lock().await.as_deref(), Some("Bearer stt-node-tok"));
        let node = state.registry.read().await.get(&node_id).unwrap().clone();
        assert!(node.latency_ema_ms.is_some());
    }
}

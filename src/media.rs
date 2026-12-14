//! Media generation proxies.
//!
//! Image routing (spec route A): an active `image` registry node wins; the
//! static IMAGE_GENERATION_URL is the fallback. Nodes with
//! `provider: pollinations` get an adapter that translates the OpenAI images
//! request to Pollinations' GET-based API and returns OpenAI-shaped JSON.

use axum::{
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::Response,
};
use http_body_util::BodyExt;
use std::sync::Arc;
use std::time::Instant;
use tracing::{info, warn};

use crate::registry::UpstreamNode;
use crate::state::{passthrough_usage, GatewayState};

const POLLINATIONS_DEFAULT_MODEL: &str = "flux";

/// Image generation entry point: dispatches (local / free tier / fallback) and
/// meters the successful result. Images are the response's `data` length.
pub async fn image_generation_handler(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    let started = Instant::now();
    let headers = req.headers().clone();
    let (response, fallback_model) = image_generation_dispatch(State(state.clone()), req).await;
    if !response.status().is_success() {
        return response;
    }
    state.metrics.record_request("image");
    let (parts, body) = response.into_parts();
    let bytes = match body.collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => axum::body::Bytes::new(),
    };
    let json: Option<serde_json::Value> = serde_json::from_slice(&bytes).ok();
    let mut ev = passthrough_usage(&headers, "image", "image", parts.status.as_u16(), started);
    ev.images = json
        .as_ref()
        .and_then(|v| v.get("data"))
        .and_then(|d| d.as_array())
        .map(|a| a.len() as u64)
        .unwrap_or(1);
    ev.model = json
        .as_ref()
        .and_then(|v| v.get("model"))
        .and_then(|m| m.as_str())
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(ToString::to_string)
        .or(fallback_model)
        .unwrap_or_default();
    state.usage.record(ev);
    axum::response::Response::from_parts(parts, Body::from(bytes))
}

async fn image_generation_dispatch(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> (Response, Option<String>) {
    let started = Instant::now();
    // Governance fail-closed (before any dispatch incl. Pollinations): read
    // the body once and reject non-rewritable PII when cloak is effective.
    let (parts0, body0) = req.into_parts();
    let headers0 = parts0.headers.clone();
    let peek_bytes = match body0.collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return (
                json_response(
                    serde_json::json!({"error": {"message": "invalid body", "code": 400}}),
                    StatusCode::BAD_REQUEST,
                ),
                None,
            );
        }
    };
    if let Some(resp) = governance_cloak_block(&state, &headers0, &peek_bytes) {
        return (resp, None);
    }
    let req = Request::from_parts(parts0, Body::from(peek_bytes));
    let node = state.pick_node("image").await;
    if let Some(node) = &node {
        if is_pollinations(node) {
            let resp = pollinations_image(&state, req, node).await;
            if resp.status().is_success() {
                let latency_ms = started.elapsed().as_millis() as u64;
                state
                    .registry
                    .write()
                    .await
                    .record_request_latency(&node.id, latency_ms);
            }
            return (resp, node.model.clone().filter(|m| !m.trim().is_empty()));
        }
    }
    // Dynamic routing: an active `image` registry node wins; the static
    // IMAGE_GENERATION_URL is the fallback for deployments without one.
    let target_url = match &node {
        Some(node) => {
            info!(
                "Image generation via node '{}' -> {}",
                node.id, node.endpoint_url
            );
            node.endpoint_url.clone()
        }
        None => state.config.image_generation_url.clone(),
    };
    info!("Image generation proxy: {} -> {}", req.uri(), target_url);

    let mode = state.config.image_mode.as_str();
    let (parts, body) = req.into_parts();
    let mut bytes = match body.collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return (
                json_response(
                    serde_json::json!({"error": {"message": "invalid body", "code": 400}}),
                    StatusCode::BAD_REQUEST,
                ),
                None,
            );
        }
    };
    let payload: Option<serde_json::Value> = serde_json::from_slice(&bytes).ok();
    let req_model = payload
        .as_ref()
        .and_then(|p| p.get("model"))
        .and_then(|m| m.as_str())
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(ToString::to_string);

    let node_bearer = node
        .as_ref()
        .and_then(|n| n.bearer_token.clone())
        .filter(|t| !t.is_empty());
    let mut effective_model = req_model;
    if let Some(node) = &node {
        if let Some(model) = node.model.as_deref().filter(|m| !m.is_empty()) {
            effective_model = Some(model.to_string());
            if let Some(rewritten) = crate::registry::force_model_json(&bytes, model) {
                bytes = axum::body::Bytes::from(rewritten);
            }
        }
    }

    // `free`: the free tier IS the backend — the local node is not tried.
    if mode == "free" {
        if let Some(payload) = payload.as_ref() {
            info!("IMAGE_MODE=free — using Pollinations directly");
            let req_m = payload.get("model").and_then(|m| m.as_str());
            let forced =
                normalize_pollinations_fallback_model(req_m, &state.config.image_model_name);
            let resp = pollinations_render(
                &state,
                payload,
                &state.config.pollinations_image_url,
                state.config.pollinations_token.as_deref(),
                Some(forced),
                "free-mode",
            )
            .await;
            return (resp, Some(forced.to_string()));
        }
    }

    let response = proxy_request(
        state.clone(),
        Request::from_parts(parts, Body::from(bytes.clone())),
        &target_url,
        node_bearer,
    )
    .await;

    if response.status().is_success() {
        if let Some(node) = &node {
            let latency_ms = started.elapsed().as_millis() as u64;
            state
                .registry
                .write()
                .await
                .record_request_latency(&node.id, latency_ms);
        }
    }

    // `local`: never leave the host.
    if mode == "local" {
        return (response, effective_model);
    }

    if response.status().is_server_error() {
        if let Some(payload) = payload.as_ref() {
            warn!(
                "IMAGE_FALLBACK: {} answered {} — retrying via Pollinations \
                 (the prompt leaves this host; CASCADE_IMAGE_MODE=local disables this)",
                target_url,
                response.status()
            );
            let req_m = payload.get("model").and_then(|m| m.as_str());
            let forced =
                normalize_pollinations_fallback_model(req_m, &state.config.image_model_name);
            let fallback = pollinations_render(
                &state,
                payload,
                &state.config.pollinations_image_url,
                state.config.pollinations_token.as_deref(),
                Some(forced),
                "fallback",
            )
            .await;
            if fallback.status().is_success() {
                return (fallback, Some(forced.to_string()));
            }
            if matches!(
                fallback.status(),
                StatusCode::PAYMENT_REQUIRED | StatusCode::TOO_MANY_REQUESTS
            ) {
                return (
                    json_response(
                        serde_json::json!({
                            "error": {
                                "message": "Pollinations rate/free-tier limit reached (1 image per 45s per IP without POLLINATIONS_TOKEN). Wait a moment, configure POLLINATIONS_TOKEN in .env, or activate a local/cloud image node in Cascade.",
                                "type": "image_rate_limit",
                                "code": 429
                            }
                        }),
                        StatusCode::TOO_MANY_REQUESTS,
                    ),
                    effective_model,
                );
            }
            warn!(
                "IMAGE_FALLBACK: Pollinations also failed ({})",
                fallback.status()
            );
        }
    }
    (response, effective_model)
}

fn compose_video_url(base: &str) -> String {
    let trimmed = base.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    if lower.ends_with("/v1/video/generations") || lower.ends_with("/video/generations") {
        return trimmed.to_string();
    }
    if lower.ends_with("/v1") {
        return format!("{trimmed}/video/generations");
    }
    if let Ok(parsed) = reqwest::Url::parse(trimmed) {
        if (parsed.path().is_empty() || parsed.path() == "/") && parsed.query().is_none() {
            return format!("{trimmed}/v1/video/generations");
        }
    }
    trimmed.to_string()
}

pub async fn video_generation_handler(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    let started = Instant::now();
    let (node, had_video_pool) = {
        let reg = state.registry.read().await;
        let had_pool = reg.nodes().iter().any(|n| n.role == "video");
        (reg.pick("video"), had_pool)
    };
    if had_video_pool && node.is_none() {
        return json_response(
            serde_json::json!({
                "error": {
                    "message": "No healthy video backend is available; start the configured service and check its health.",
                    "type": "cascade_backend_unavailable",
                    "backend": "video",
                    "code": 503
                }
            }),
            StatusCode::SERVICE_UNAVAILABLE,
        );
    }

    let (target_url, bearer, node_id, forced_model) = match node {
        Some(node) => (
            compose_video_url(&node.endpoint_url),
            node.bearer_token,
            Some(node.id),
            node.model.filter(|m| !m.trim().is_empty()),
        ),
        None => {
            let static_url = state.config.video_generation_url.trim();
            if static_url.is_empty() {
                return json_response(
                    serde_json::json!({
                        "error": {
                            "message": "No video generation backend is configured (VIDEO_GENERATION_URL is empty).",
                            "type": "cascade_backend_unavailable",
                            "backend": "video",
                            "code": 503
                        }
                    }),
                    StatusCode::SERVICE_UNAVAILABLE,
                );
            }
            (compose_video_url(static_url), None, None, None)
        }
    };

    info!("Video generation proxy: {} -> {}", req.uri(), target_url);
    let headers: HeaderMap = req.headers().clone();
    let (parts, body) = req.into_parts();
    let mut bytes = match body.collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return json_response(
                serde_json::json!({"error": {"message": "invalid body", "code": 400}}),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    if let Some(resp) = governance_cloak_block(&state, &headers, &bytes) {
        return resp;
    }
    let req_json: Option<serde_json::Value> = serde_json::from_slice(&bytes).ok();
    let req_model = req_json
        .as_ref()
        .and_then(|v| v.get("model"))
        .and_then(|m| m.as_str())
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .map(ToString::to_string);
    let fallback_model = forced_model.clone().or(req_model);
    if let Some(model) = forced_model.as_deref() {
        if let Some(rewritten) = crate::registry::force_model_json(&bytes, model) {
            bytes = axum::body::Bytes::from(rewritten);
        }
    }

    let response = proxy_request(
        state.clone(),
        Request::from_parts(parts, Body::from(bytes)),
        &target_url,
        bearer,
    )
    .await;

    if response.status().is_success() {
        if let Some(id) = node_id.as_deref() {
            let latency_ms = started.elapsed().as_millis() as u64;
            state
                .registry
                .write()
                .await
                .record_request_latency(id, latency_ms);
        }
        let (resp_parts, resp_body) = response.into_parts();
        let resp_bytes = match resp_body.collect().await {
            Ok(b) => b.to_bytes(),
            Err(_) => axum::body::Bytes::new(),
        };
        let resp_json: Option<serde_json::Value> = serde_json::from_slice(&resp_bytes).ok();
        let mut ev = passthrough_usage(
            &headers,
            "video",
            "video",
            resp_parts.status.as_u16(),
            started,
        );
        ev.model = resp_json
            .as_ref()
            .and_then(|v| v.get("model"))
            .and_then(|m| m.as_str())
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(ToString::to_string)
            .or(fallback_model)
            .unwrap_or_default();
        state.usage.record(ev);
        return Response::from_parts(resp_parts, Body::from(resp_bytes));
    }

    response
}

fn governance_cloak_block(
    state: &GatewayState,
    headers: &HeaderMap,
    bytes: &[u8],
) -> Option<Response> {
    let resolved = state
        .governance
        .resolve_for_request(headers, state.config.proxy_secret.as_deref());
    if !resolved.effective_cloak {
        return None;
    }
    let value: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    fn collect(v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::String(s) => out.push(s.clone()),
            serde_json::Value::Array(items) => {
                for item in items {
                    collect(item, out);
                }
            }
            _ => {}
        }
    }
    let mut parts: Vec<String> = Vec::new();
    if let Some(obj) = value.as_object() {
        for key in ["prompt", "input", "query", "text", "documents"] {
            if let Some(v) = obj.get(key) {
                collect(v, &mut parts);
            }
        }
    }
    let joined = parts.join("\n");
    if joined.is_empty() {
        return None;
    }
    match crate::cloaking::check_non_rewritable_payload(
        &joined,
        &crate::pii::PiiDetectorConfig::default(),
    ) {
        Ok(()) => None,
        Err(e) => {
            let code = e.error_code();
            Some(json_response(
                serde_json::json!({"error": {"message": e.to_string(), "type": code, "code": code, "skip_retry": true}}),
                StatusCode::BAD_REQUEST,
            ))
        }
    }
}

fn is_pollinations(node: &UpstreamNode) -> bool {
    node.provider.as_deref() == Some("pollinations")
        || node.endpoint_url.contains("pollinations.ai")
}

fn json_response(body: serde_json::Value, status: StatusCode) -> Response {
    let mut resp = Response::new(Body::from(body.to_string()));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert("content-type", "application/json".parse().unwrap());
    resp
}

/// Percent-encodes a prompt for the Pollinations URL path.
fn encode_path_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for byte in s.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Builds the Pollinations GET URL from the OpenAI-style parameters.
fn build_pollinations_url(
    base: &str,
    prompt: &str,
    model: Option<&str>,
    width: u32,
    height: u32,
    seed: Option<u64>,
) -> String {
    let mut url = if base.contains("/prompt/") {
        base.to_string()
    } else {
        let base = base.trim_end_matches('/');
        if base.ends_with("/image") {
            format!("{base}/{}", encode_path_segment(prompt))
        } else {
            format!("{base}/prompt/{}", encode_path_segment(prompt))
        }
    };
    let mut params: Vec<String> = vec![
        format!("width={width}"),
        format!("height={height}"),
        format!(
            "model={}",
            encode_path_segment(model.unwrap_or(POLLINATIONS_DEFAULT_MODEL))
        ),
    ];
    if let Some(seed) = seed {
        params.push(format!("seed={seed}"));
    }
    params.push("nologo=true".to_string());
    // Verbatim endpoints may carry their own params — never duplicate a key.
    let existing = url.split_once('?').map(|(_, q)| q).unwrap_or("");
    params.retain(|p| {
        !existing
            .split('&')
            .any(|kv| kv.split('=').next() == p.split('=').next())
    });
    if params.is_empty() {
        return url;
    }
    url.push(if url.contains('?') { '&' } else { '?' });
    url.push_str(&params.join("&"));
    url
}

/// Parses an OpenAI `size` string ("1024x1024"); falls back to 1024².
fn parse_size(size: Option<&str>) -> (u32, u32) {
    const MAX: u32 = 2048;
    size.and_then(|s| {
        s.split_once('x')
            .and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?)))
    })
    .map(|(w, h)| (w.clamp(64, MAX), h.clamp(64, MAX)))
    .unwrap_or((1024, 1024))
}

/// Maps local/OpenAI image model names to Pollinations' default `"flux"` on fallback.
fn normalize_pollinations_fallback_model<'a>(
    requested: Option<&'a str>,
    local_default: &str,
) -> &'a str {
    let Some(m) = requested.map(str::trim).filter(|m| !m.is_empty()) else {
        return POLLINATIONS_DEFAULT_MODEL;
    };
    if m.eq_ignore_ascii_case(local_default.trim())
        || matches!(
            m.to_ascii_lowercase().as_str(),
            "z-image-turbo" | "dall-e-3" | "dall-e-2" | "gpt-image-1" | "sdxl" | "stable-diffusion"
        )
    {
        return POLLINATIONS_DEFAULT_MODEL;
    }
    m
}

async fn pollinations_image(
    state: &Arc<GatewayState>,
    req: Request<Body>,
    node: &UpstreamNode,
) -> Response {
    let body_bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return json_response(
                serde_json::json!({"error": {"message": "invalid body", "code": 400}}),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    let payload: serde_json::Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(_) => {
            return json_response(
                serde_json::json!({"error": {"message": "invalid JSON", "code": 400}}),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    let forced_model = node.model.as_deref().filter(|m| !m.trim().is_empty());
    pollinations_render(
        state,
        &payload,
        &node.endpoint_url,
        node.bearer_token.as_deref(),
        forced_model,
        &node.id,
    )
    .await
}

/// Render one image through Pollinations from an already-parsed payload.
async fn pollinations_render(
    state: &Arc<GatewayState>,
    payload: &serde_json::Value,
    base: &str,
    bearer: Option<&str>,
    forced_model: Option<&str>,
    label: &str,
) -> Response {
    let prompt = payload
        .get("prompt")
        .and_then(|p| p.as_str())
        .unwrap_or_default()
        .to_string();
    if prompt.trim().is_empty() {
        return json_response(
            serde_json::json!({"error": {"message": "'prompt' is required", "code": 400}}),
            StatusCode::BAD_REQUEST,
        );
    }
    let (width, height) = parse_size(payload.get("size").and_then(|s| s.as_str()));
    let model = forced_model
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .or_else(|| {
            payload
                .get("model")
                .and_then(|m| m.as_str())
                .map(str::trim)
                .filter(|m| !m.is_empty())
        });
    let seed = payload.get("seed").and_then(|s| s.as_u64());
    let want_b64 = payload.get("response_format").and_then(|r| r.as_str()) != Some("url");
    let pollinations_url = build_pollinations_url(base, &prompt, model, width, height, seed);
    info!("POLLINATIONS_IMAGE: {} ({})", &pollinations_url, label);

    let mut request = state.http_client.get(&pollinations_url);
    if let Some(token) = bearer.map(str::trim).filter(|t| !t.is_empty()) {
        request = request.bearer_auth(token);
    }
    match request.send().await {
        Ok(resp) if resp.status().is_success() => {
            let data_item = if want_b64 {
                match resp.bytes().await {
                    Ok(bytes) => {
                        use base64::Engine as _;
                        serde_json::json!({
                            "b64_json": base64::engine::general_purpose::STANDARD.encode(&bytes)
                        })
                    }
                    Err(e) => {
                        warn!("Pollinations read error: {e}");
                        return json_response(
                            serde_json::json!({
                                "error": {
                                    "message": format!("pollinations read failed: {e}"),
                                    "type": "image_backend_error",
                                    "code": 502
                                }
                            }),
                            StatusCode::BAD_GATEWAY,
                        );
                    }
                }
            } else {
                // Skip downloading the image body when the caller only wants the URL.
                drop(resp);
                serde_json::json!({ "url": pollinations_url })
            };
            json_response(
                serde_json::json!({
                    "created": chrono::Utc::now().timestamp(),
                    "model": model.unwrap_or(POLLINATIONS_DEFAULT_MODEL),
                    "data": [data_item],
                }),
                StatusCode::OK,
            )
        }
        Ok(resp) => {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            warn!(
                "Pollinations HTTP {}: {}",
                status,
                body.chars().take(200).collect::<String>()
            );
            json_response(
                serde_json::json!({
                    "error": {"message": format!("pollinations returned HTTP {status}"), "type": "image_backend_error", "code": status.as_u16()}
                }),
                StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            )
        }
        Err(e) => {
            warn!("Pollinations unreachable: {e}");
            json_response(
                serde_json::json!({"error": {"message": format!("pollinations unreachable: {e}"), "type": "image_backend_unavailable", "code": 502}}),
                StatusCode::BAD_GATEWAY,
            )
        }
    }
}

/// Forwards a media call. Gateway credentials (`authorization`, `cookie`,
/// `x-api-key`, `x-cascade-admin-key`) and hop-by-hop headers are stripped;
/// `bearer` (the registry node's own token, if any) is the only upstream credential.
async fn proxy_request(
    state: Arc<GatewayState>,
    req: Request<Body>,
    target_url: &str,
    bearer: Option<String>,
) -> Response {
    let method = req.method().clone();
    let mut headers = req.headers().clone();
    // The console fetches same-origin, so the browser attaches `Origin` and
    // `Sec-Fetch-*` to the gateway request. stable-diffusion.cpp's server
    // rejects a forwarded Origin that does not match its own listen address
    // ("Request origin is not allowed"), so the gateway's own CSRF check is the
    // authority here — do not leak browser provenance to the image backend.
    for name in [
        "origin",
        "referer",
        "sec-fetch-site",
        "sec-fetch-mode",
        "sec-fetch-dest",
        "sec-fetch-user",
    ] {
        headers.remove(name);
    }

    let body_bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Body::from("Failed to read request body"))
                .unwrap();
        }
    };

    let mut proxy_req = crate::config::copy_sanitized_proxy_headers(
        &headers,
        state.media_http_client.request(method, target_url),
    );
    if let Some(token) = bearer.as_deref().filter(|t| !t.is_empty()) {
        proxy_req = proxy_req.bearer_auth(token);
    }

    match proxy_req.body(body_bytes).send().await {
        Ok(resp) => {
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            let body = match resp.bytes().await {
                Ok(b) => b,
                Err(_) => {
                    return Response::builder()
                        .status(StatusCode::BAD_GATEWAY)
                        .body(Body::from("Failed to read upstream response"))
                        .unwrap();
                }
            };
            let mut response = Response::new(Body::from(body));
            *response.status_mut() = status;
            crate::audio::copy_sanitized_response_headers_append(
                &resp_headers,
                response.headers_mut(),
            );
            response
        }
        Err(e) => {
            warn!("Media proxy error: {}", e);
            Response::builder()
                .status(StatusCode::BAD_GATEWAY)
                .body(Body::from(format!("Proxy error: {}", e)))
                .unwrap()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_path_segments() {
        assert_eq!(
            encode_path_segment("a cat & dog!"),
            "a%20cat%20%26%20dog%21"
        );
        assert_eq!(encode_path_segment("Straße"), "Stra%C3%9Fe");
        assert_eq!(encode_path_segment("-_.~"), "-_.~");
    }

    #[test]
    fn builds_pollinations_urls() {
        let url = build_pollinations_url(
            "https://image.pollinations.ai",
            "a cat",
            None,
            1024,
            1024,
            None,
        );
        assert_eq!(url, "https://image.pollinations.ai/prompt/a%20cat?width=1024&height=1024&model=flux&nologo=true");

        let url = build_pollinations_url(
            "https://image.pollinations.ai/",
            "x",
            Some("turbo"),
            512,
            768,
            Some(42),
        );
        assert!(
            url.ends_with("/prompt/x?width=512&height=768&model=turbo&seed=42&nologo=true"),
            "{url}"
        );

        let gen_url = build_pollinations_url(
            "https://gen.pollinations.ai/image",
            "a cat",
            Some("zimage"),
            1024,
            1024,
            None,
        );
        assert_eq!(gen_url, "https://gen.pollinations.ai/image/a%20cat?width=1024&height=1024&model=zimage&nologo=true");

        assert_eq!(
            build_pollinations_url(
                "https://img.example.com/prompt/pre?width=1",
                "ignored",
                None,
                1,
                1,
                None
            ),
            "https://img.example.com/prompt/pre?width=1&height=1&model=flux&nologo=true"
        );
    }

    #[test]
    fn encodes_model_query_parameter() {
        let url = build_pollinations_url(
            "https://image.pollinations.ai",
            "sunset",
            Some("flux&evil=1"),
            512,
            512,
            None,
        );
        assert_eq!(
            url,
            "https://image.pollinations.ai/prompt/sunset?width=512&height=512&model=flux%26evil%3D1&nologo=true"
        );
    }

    #[test]
    fn normalizes_local_models_to_flux_on_pollinations_fallback() {
        assert_eq!(
            normalize_pollinations_fallback_model(None, "z-image-turbo"),
            "flux"
        );
        assert_eq!(
            normalize_pollinations_fallback_model(Some(""), "z-image-turbo"),
            "flux"
        );
        assert_eq!(
            normalize_pollinations_fallback_model(Some("z-image-turbo"), "z-image-turbo"),
            "flux"
        );
        assert_eq!(
            normalize_pollinations_fallback_model(Some("dall-e-3"), "z-image-turbo"),
            "flux"
        );
        assert_eq!(
            normalize_pollinations_fallback_model(Some("custom-local"), "custom-local"),
            "flux"
        );
        assert_eq!(
            normalize_pollinations_fallback_model(Some("turbo"), "z-image-turbo"),
            "turbo"
        );
    }

    #[test]
    fn parses_sizes_with_clamp_and_fallback() {
        assert_eq!(parse_size(Some("512x768")), (512, 768));
        assert_eq!(
            parse_size(Some("4096x10")),
            (2048, 64),
            "clamped into range"
        );
        assert_eq!(parse_size(None), (1024, 1024));
        assert_eq!(parse_size(Some("garbage")), (1024, 1024));
    }

    static IMAGE_METRIC_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn pollinations_returns_application_json_respects_node_model_and_records_metric() {
        use crate::{
            cascade_features::MetricsRegistry, config::AppConfig, db::Db,
            registry::RegisterUpstreamRequest,
        };
        use axum::{routing::get, Router};

        let _metric_guard = IMAGE_METRIC_LOCK.lock().await;
        let captured_query = Arc::new(tokio::sync::Mutex::new(String::new()));
        let captured_clone = captured_query.clone();
        let fake_pollinations = Router::new().route(
            "/prompt/*rest",
            get(move |req: axum::extract::Request| {
                let captured = captured_clone.clone();
                async move {
                    *captured.lock().await = req.uri().query().unwrap_or("").to_string();
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, "image/jpeg")],
                        vec![0xFFu8, 0xD8, 0xFF, 0xD9],
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_pollinations).await.unwrap() });

        let cfg = AppConfig::from_env();
        let metrics = Arc::new(MetricsRegistry::init());
        let before = metrics.requests_total.with_label_values(&["image"]).get();
        let state = Arc::new(GatewayState::new(
            cfg,
            metrics.clone(),
            Arc::new(Db::new_in_memory().unwrap()),
        ));
        let node_id = state
            .registry
            .write()
            .await
            .upsert(
                "image",
                RegisterUpstreamRequest {
                    endpoint_url: Some(format!("http://{addr}")),
                    provider: Some("pollinations".to_string()),
                    model: Some("turbo".to_string()),
                    ..Default::default()
                },
            )
            .node
            .id;

        let req = Request::builder()
            .method("POST")
            .uri("/v1/images/generations")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"prompt":"a cat","model":"dall-e-3"}"#))
            .unwrap();
        let resp = image_generation_handler(State(state.clone()), req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("content-type")
                .unwrap()
                .to_str()
                .unwrap(),
            "application/json"
        );
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["model"], "turbo");
        assert!(json["data"][0]["b64_json"].as_str().is_some());
        assert!(
            captured_query.lock().await.contains("model=turbo"),
            "query must use node.model=turbo"
        );
        assert!(
            metrics.requests_total.with_label_values(&["image"]).get() >= before + 1.0,
            "image request counter must be incremented"
        );
        assert!(state
            .registry
            .read()
            .await
            .get(&node_id)
            .unwrap()
            .latency_ema_ms
            .is_some());
    }

    #[tokio::test]
    async fn pollinations_response_format_url_skips_body_download() {
        use crate::{
            cascade_features::MetricsRegistry, config::AppConfig, db::Db,
            registry::RegisterUpstreamRequest,
        };
        use axum::{routing::get, Router};

        let _metric_guard = IMAGE_METRIC_LOCK.lock().await;
        let fake_pollinations = Router::new().route(
            "/prompt/*rest",
            get(|| async {
                // Stream that yields headers and never finishes if read to EOF.
                let pending_stream =
                    futures_util::stream::pending::<Result<axum::body::Bytes, std::io::Error>>();
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "image/png")
                    .body(Body::from_stream(pending_stream))
                    .unwrap()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_pollinations).await.unwrap() });

        let state = Arc::new(GatewayState::new(
            AppConfig::from_env(),
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        ));
        state.registry.write().await.upsert(
            "image",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("http://{addr}")),
                provider: Some("pollinations".to_string()),
                ..Default::default()
            },
        );

        let req = Request::builder()
            .method("POST")
            .uri("/v1/images/generations")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"prompt":"a bird","response_format":"url"}"#))
            .unwrap();
        let resp = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            image_generation_handler(State(state), req),
        )
        .await
        .expect("response_format=url must not hang downloading image body");
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(json["data"][0]["url"]
            .as_str()
            .unwrap()
            .contains("/prompt/a%20bird"));
    }

    #[tokio::test]
    async fn local_image_proxy_records_metric_and_strips_gateway_credentials() {
        use crate::{cascade_features::MetricsRegistry, config::AppConfig, db::Db};
        use axum::{routing::post, Router};

        let _metric_guard = IMAGE_METRIC_LOCK.lock().await;
        let saw_cookie = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_cookie_clone = saw_cookie.clone();
        let saw_origin = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_origin_clone = saw_origin.clone();
        let fake_local = Router::new().route(
            "/v1/images/generations",
            post(move |headers: axum::http::HeaderMap| {
                let saw_cookie = saw_cookie_clone.clone();
                let saw_origin = saw_origin_clone.clone();
                async move {
                    if headers.get("cookie").is_some()
                        || headers.get("x-api-key").is_some()
                        || headers.get("x-cascade-admin-key").is_some()
                        || headers.get("authorization").is_some()
                    {
                        saw_cookie.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                    if headers.get("origin").is_some()
                        || headers.get("sec-fetch-site").is_some()
                        || headers.get("sec-fetch-mode").is_some()
                    {
                        saw_origin.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        r#"{"created":1,"data":[{"b64_json":"AAAA"}]}"#,
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_local).await.unwrap() });

        let mut cfg = AppConfig::from_env();
        cfg.image_mode = "local".to_string();
        cfg.image_generation_url = format!("http://{addr}/v1/images/generations");
        let metrics = Arc::new(MetricsRegistry::init());
        let before = metrics.requests_total.with_label_values(&["image"]).get();
        let state = Arc::new(GatewayState::new(
            cfg,
            metrics.clone(),
            Arc::new(Db::new_in_memory().unwrap()),
        ));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/images/generations")
            .header("content-type", "application/json")
            .header("cookie", "cascade_admin_session=secret")
            .header("x-api-key", "sk-gateway")
            .header("x-cascade-admin-key", "adm-key")
            .header("authorization", "Bearer gw-tok")
            .header("origin", "http://192.168.0.192:3000")
            .header("sec-fetch-site", "same-origin")
            .header("sec-fetch-mode", "cors")
            .body(Body::from(r#"{"prompt":"a dog"}"#))
            .unwrap();
        let resp = image_generation_handler(State(state), req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            !saw_cookie.load(std::sync::atomic::Ordering::SeqCst),
            "gateway credentials leaked upstream"
        );
        assert!(
            !saw_origin.load(std::sync::atomic::Ordering::SeqCst),
            "browser origin leaked to image backend"
        );
        assert!(metrics.requests_total.with_label_values(&["image"]).get() >= before + 1.0);
    }

    #[tokio::test]
    async fn video_generation_uses_video_url_not_image_pool_and_meters_usage() {
        use crate::{
            cascade_features::MetricsRegistry, config::AppConfig, db::Db,
            registry::RegisterUpstreamRequest, usage::UsageRecorder,
        };
        use axum::{routing::post, Router};

        let image_hit = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let image_hit_c = image_hit.clone();
        let fake_image = Router::new().fallback(move || {
            let hit = image_hit_c.clone();
            async move {
                hit.store(true, std::sync::atomic::Ordering::SeqCst);
                StatusCode::OK
            }
        });
        let img_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let img_addr = img_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(img_listener, fake_image).await.unwrap() });

        let fake_video = Router::new().route(
            "/v1/video/generations",
            post(|| async {
                let mut h = HeaderMap::new();
                h.insert(
                    "content-type",
                    axum::http::header::HeaderValue::from_static("application/json"),
                );
                h.append(
                    "x-multi",
                    axum::http::header::HeaderValue::from_static("v1"),
                );
                h.append(
                    "x-multi",
                    axum::http::header::HeaderValue::from_static("v2"),
                );
                (StatusCode::OK, h, r#"{"id":"vid-1"}"#)
            }),
        );
        let vid_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let vid_addr = vid_listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(vid_listener, fake_video).await.unwrap() });

        let mut cfg = AppConfig::from_env();
        cfg.video_generation_url = format!("http://{vid_addr}");
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut gs = GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        gs.usage = UsageRecorder::with_sender(tx);
        let state = Arc::new(gs);

        // Register an image node with `/v1/video` in its path — video_generation_handler
        // must NOT route video requests through the `image` pool.
        state.registry.write().await.upsert(
            "image",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("http://{img_addr}/v1/video/generations")),
                ..Default::default()
            },
        );

        let req = Request::builder()
            .method("POST")
            .uri("/v1/video/generations")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"prompt":"ocean waves","model":"wan-2.1"}"#))
            .unwrap();
        let resp = video_generation_handler(State(state), req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(!image_hit.load(std::sync::atomic::Ordering::SeqCst));
        let multi: Vec<&str> = resp
            .headers()
            .get_all("x-multi")
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(multi, vec!["v1", "v2"]);
        let ev = rx.try_recv().expect("video usage event recorded");
        assert_eq!(ev.kind, "video");
        assert_eq!(ev.model, "wan-2.1");
    }
}

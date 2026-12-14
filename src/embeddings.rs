//! Pass-through proxies for the stack's embedding and reranking services.

use axum::{
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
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

pub async fn embeddings_handler(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    proxy_json_api(state, req, "embeddings").await
}

pub async fn rerank_handler(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    proxy_json_api(state, req, "rerank").await
}

fn compose_endpoint_url(base: &str, endpoint: &str) -> String {
    let trimmed = base.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    let ep_lower = endpoint.to_ascii_lowercase();
    let leaf = ep_lower.rsplit('/').next().unwrap_or("");
    if lower.ends_with(&ep_lower) {
        trimmed.to_string()
    } else if lower.ends_with("/v1") {
        let prefix = &trimmed[..trimmed.len() - 3];
        format!("{prefix}{endpoint}")
    } else if !leaf.is_empty() && lower.ends_with(&format!("/{leaf}")) {
        trimmed.to_string()
    } else {
        format!("{trimmed}{endpoint}")
    }
}

async fn proxy_json_api(state: Arc<GatewayState>, req: Request<Body>, service: &str) -> Response {
    let started = Instant::now();
    let (default_url, endpoint) = match service {
        "embeddings" => (state.config.embeddings_url.clone(), "/v1/embeddings"),
        "rerank" => (state.config.rerank_url.clone(), "/v1/rerank"),
        _ => unreachable!("unsupported embedding service"),
    };
    let role = service;
    let (node, had_registered_pool) = {
        let registry = state.registry.read().await;
        let had_pool = registry.nodes().iter().any(|n| n.role == role);
        (registry.pick(role), had_pool)
    };
    if had_registered_pool && node.is_none() {
        let body = serde_json::json!({"error": {
            "message": format!("No healthy {role} backend is available; start the configured native/container service and check its health."),
            "type": "cascade_backend_unavailable", "backend": role, "code": 503
        }});
        return Response::builder()
            .status(StatusCode::SERVICE_UNAVAILABLE)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
    }
    let node_model = node
        .as_ref()
        .and_then(|n| n.model.clone())
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty());
    let static_key = match service {
        "rerank" => state.config.rerank_api_key.clone(),
        _ => state.config.embeddings_api_key.clone(),
    };
    let (target_url, bearer, node_id) = if let Some(node) = node {
        (
            compose_endpoint_url(&node.endpoint_url, endpoint),
            node.bearer_token,
            Some(node.id),
        )
    } else {
        (
            compose_endpoint_url(&default_url, endpoint),
            static_key,
            None,
        )
    };
    info!("{} proxy: {} -> {}", service, req.uri(), target_url);

    let method = req.method().clone();
    let headers = req.headers().clone();
    let body = match req.into_body().collect().await {
        Ok(body) => body.to_bytes(),
        Err(_) => {
            return Response::builder()
                .status(StatusCode::BAD_REQUEST)
                .body(Body::from("Failed to read request body"))
                .unwrap()
        }
    };
    let request_body = body.clone();
    // Governance fail-closed: when cloak is effective, non-rewritable PII in
    // the payload must never reach the upstream embedding/rerank service.
    let resolved = state
        .governance
        .resolve_for_request(&headers, state.config.proxy_secret.as_deref());
    if resolved.effective_cloak {
        if let Ok(value) = serde_json::from_slice::<Value>(&request_body) {
            let joined = collect_text_fields(&value);
            if !joined.is_empty() {
                if let Err(e) = crate::cloaking::check_non_rewritable_payload(
                    &joined,
                    &crate::pii::PiiDetectorConfig::default(),
                ) {
                    let code = e.error_code();
                    return Response::builder()
                        .status(StatusCode::BAD_REQUEST)
                        .header("content-type", "application/json")
                        .body(Body::from(
                            serde_json::json!({"error": {"message": e.to_string(), "type": code, "code": code, "skip_retry": true}}).to_string(),
                        ))
                        .unwrap();
                }
            }
        }
    }
    // Per-node model alias (hosted APIs): rewrite the JSON body's `model`.
    let send_body = match node_model.as_deref() {
        Some(model) => registry::force_model_json(&body, model)
            .map(axum::body::Bytes::from)
            .unwrap_or_else(|| body.clone()),
        None => body,
    };

    // reqwest recomputes content-length; gateway credentials and hop-by-hop headers are stripped.
    let mut upstream = crate::config::copy_sanitized_proxy_headers(
        &headers,
        state.http_client.request(method, target_url),
    );
    if let Some(token) = bearer.as_deref().filter(|t| !t.is_empty()) {
        upstream = upstream.bearer_auth(token);
    }

    match upstream.body(send_body).send().await {
        Ok(response) => {
            let status = response.status();
            let response_headers = response.headers().clone();
            let body = match response.bytes().await {
                Ok(body) => body,
                Err(_) => {
                    return Response::builder()
                        .status(StatusCode::BAD_GATEWAY)
                        .body(Body::from("Failed to read upstream response"))
                        .unwrap()
                }
            };
            if let Some(id) = node_id.as_deref() {
                let latency = started.elapsed().as_millis() as u64;
                state
                    .registry
                    .write()
                    .await
                    .record_request_latency(id, latency);
            }
            if status.is_success() {
                state.usage.record(meter_json_api(
                    &headers,
                    service,
                    node_model.as_deref(),
                    status.as_u16(),
                    &request_body,
                    &body,
                    started,
                ));
            }
            let mut result = Response::new(Body::from(body));
            *result.status_mut() = status;
            crate::audio::copy_sanitized_response_headers_append(
                &response_headers,
                result.headers_mut(),
            );
            result
        }
        Err(error) => {
            warn!("{} proxy error: {}", service, error);
            Response::builder()
                .status(StatusCode::SERVICE_UNAVAILABLE)
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({"error": {
                        "message": format!("{} backend {} is unreachable: {}. Start or restart that native/container service, then retry.", role, node_id.as_deref().unwrap_or("default"), error),
                        "type": "cascade_backend_unavailable", "backend": role, "code": 503
                    }})
                    .to_string(),
                ))
                .unwrap()
        }
    }
}

fn collect_text_fields(value: &Value) -> String {
    fn collect_value(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) => out.push(s.clone()),
            Value::Array(items) => {
                for item in items {
                    collect_value(item, out);
                }
            }
            _ => {}
        }
    }
    let mut parts: Vec<String> = Vec::new();
    if let Some(obj) = value.as_object() {
        for key in ["input", "query", "documents", "prompt", "text"] {
            if let Some(v) = obj.get(key) {
                collect_value(v, &mut parts);
            }
        }
    }
    parts.join("\n")
}

/// Usage for a pass-through embeddings or rerank call. Embeddings count prompt
/// tokens (upstream `usage.prompt_tokens`, else an input-length estimate); rerank
/// is recorded as a call only.
fn meter_json_api(
    headers: &HeaderMap,
    service: &str,
    forced_model: Option<&str>,
    status: u16,
    request: &[u8],
    response: &[u8],
    started: Instant,
) -> UsageEvent {
    let kind = if service == "rerank" {
        "rerank"
    } else {
        "embeddings"
    };
    let mut ev = passthrough_usage(headers, kind, service, status, started);
    let req_json: Value = serde_json::from_slice(request).unwrap_or(Value::Null);
    let resp_json: Value = serde_json::from_slice(response).unwrap_or(Value::Null);
    ev.model = resp_json
        .get("model")
        .and_then(|m| m.as_str())
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .or_else(|| forced_model.map(str::trim).filter(|m| !m.is_empty()))
        .or_else(|| {
            req_json
                .get("model")
                .and_then(|m| m.as_str())
                .map(str::trim)
                .filter(|m| !m.is_empty())
        })
        .unwrap_or_default()
        .to_string();
    if kind == "embeddings" {
        match resp_json
            .pointer("/usage/prompt_tokens")
            .and_then(|v| v.as_u64())
        {
            Some(p) => ev.prompt_tokens = p,
            None => {
                ev.prompt_tokens = json_input_chars(req_json.get("input")) / 4;
                ev.estimated = true;
            }
        }
    }
    ev
}

/// Characters in an OpenAI-style `input` (a string, or an array of strings).
fn json_input_chars(input: Option<&Value>) -> u64 {
    match input {
        Some(Value::String(s)) => s.chars().count() as u64,
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str())
            .map(|s| s.chars().count() as u64)
            .sum(),
        _ => 0,
    }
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
    fn compose_endpoint_url_normalizes_bases_without_duplicating() {
        assert_eq!(
            compose_endpoint_url("http://emb:8801", "/v1/embeddings"),
            "http://emb:8801/v1/embeddings"
        );
        assert_eq!(
            compose_endpoint_url("http://emb:8801/v1/", "/v1/embeddings"),
            "http://emb:8801/v1/embeddings"
        );
        assert_eq!(
            compose_endpoint_url("http://emb:8801/V1", "/v1/embeddings"),
            "http://emb:8801/v1/embeddings"
        );
        assert_eq!(
            compose_endpoint_url("http://emb:8801/v1/embeddings/", "/v1/embeddings"),
            "http://emb:8801/v1/embeddings"
        );
        assert_eq!(
            compose_endpoint_url("http://rerank:8801/v1", "/v1/rerank"),
            "http://rerank:8801/v1/rerank"
        );
        assert_eq!(
            compose_endpoint_url("http://rerank:8801/v2/rerank", "/v1/rerank"),
            "http://rerank:8801/v2/rerank"
        );
    }

    #[tokio::test]
    async fn embeddings_proxy_records_latency_ema_and_preserves_multi_headers() {
        let fake_emb = Router::new().route(
            "/v1/embeddings",
            post(|| async {
                let mut h = HeaderMap::new();
                h.insert("content-type", HeaderValue::from_static("application/json"));
                h.append("x-upstream-tag", HeaderValue::from_static("first"));
                h.append("x-upstream-tag", HeaderValue::from_static("second"));
                (
                    StatusCode::OK,
                    h,
                    r#"{"data":[],"usage":{"prompt_tokens":5}}"#,
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_emb).await.unwrap() });

        let state = Arc::new(GatewayState::new(
            AppConfig::from_env(),
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        ));
        let node_id = state
            .registry
            .write()
            .await
            .upsert(
                "embeddings",
                RegisterUpstreamRequest {
                    endpoint_url: Some(format!("http://{addr}/v1")),
                    model: Some("bge-m3".to_string()),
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
            .post(format!("http://{gw_addr}/v1/embeddings"))
            .json(&serde_json::json!({"model": "client-m", "input": "hello"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let tags: Vec<&str> = resp
            .headers()
            .get_all("x-upstream-tag")
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(tags, vec!["first", "second"]);

        let node = state.registry.read().await.get(&node_id).unwrap().clone();
        assert!(node.latency_ema_ms.is_some());
    }
}

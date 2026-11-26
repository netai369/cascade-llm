//! Server-side allowlisted proxy to stack-health-api for host-privileged local
//! engine telemetry, model slot switching (`model-slots.json`), and backend
//! settings (migrated from `/llm-registry/`).

use axum::{
    body::Body,
    extract::{Path, Request, State},
    http::{HeaderValue, StatusCode},
    response::Response,
};
use std::sync::Arc;

use crate::state::GatewayState;

fn allowed(method: &str, path: &str) -> bool {
    if path.is_empty() || path.split('/').any(|s| s.is_empty() || s == "." || s == "..") {
        return false;
    }
    matches!(
        (method, path),
        ("GET", "engine")
            | ("GET", "models")
            | ("GET", "models/active")
            | ("GET", "models/settings")
            | ("GET", "hud")
            | ("POST", "models/select")
            | ("POST", "models/settings")
            | ("POST", "containers/restart")
    )
}

pub async fn proxy(
    State(state): State<Arc<GatewayState>>,
    method: axum::http::Method,
    Path(tail): Path<String>,
    request: Request<Body>,
) -> Response {
    let tail = tail.trim_start_matches('/').trim_end_matches('/').to_string();
    let method_str = method.as_str().to_string();
    if !allowed(&method_str, &tail) {
        return json(
            serde_json::json!({
                "error": "not an allowed host-engine endpoint",
                "method": method_str,
                "path": tail,
            }),
            StatusCode::NOT_FOUND,
        );
    }

    let Some(base) = state.config.stack_health_url.as_deref() else {
        return json(
            serde_json::json!({
                "error": "Host engine integration is disabled",
                "hint": "set STACK_HEALTH_URL on the gateway to enable it",
            }),
            StatusCode::SERVICE_UNAVAILABLE,
        );
    };

    let (parts, body) = request.into_parts();
    let mut url = format!("{}/llm-registry/api/{}", base.trim_end_matches('/'), tail);
    if let Some(q) = parts.uri.query().filter(|q| !q.is_empty()) {
        url.push('?');
        url.push_str(q);
    }

    let mut builder = state
        .http_client
        .request(method, &url)
        .timeout(std::time::Duration::from_secs(60))
        .header("x-knowledge-user-role", "admin");
    if let Some(secret) = &state.config.proxy_secret {
        builder = builder.header("x-knowledge-proxy-secret", secret);
    }
    if let Some(ct) = parts.headers.get("content-type") {
        builder = builder.header("content-type", ct.clone());
    }

    let bytes = match axum::body::to_bytes(body, 64 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return json(
                serde_json::json!({"error": format!("could not read request body: {}", e)}),
                StatusCode::BAD_REQUEST,
            )
        }
    };

    let resp = match builder.body(bytes).send().await {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("host-engine call {} failed: {}", url, e);
            return json(
                serde_json::json!({
                    "error": "stack-health-api unreachable",
                }),
                StatusCode::BAD_GATEWAY,
            );
        }
    };

    let status = resp.status();
    let content_type = resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let body_bytes = resp.bytes().await.unwrap_or_default();
    let mut out = Response::new(Body::from(body_bytes));
    *out.status_mut() = status;
    out.headers_mut()
        .insert(axum::http::header::CONTENT_TYPE, content_type);
    out
}

pub async fn status(State(state): State<Arc<GatewayState>>) -> Response {
    let configured = state.config.stack_health_url.is_some();
    let mut reachable = false;
    if let Some(base) = state.config.stack_health_url.as_deref() {
        let url = format!("{}/llm-registry/api/models/active", base.trim_end_matches('/'));
        let mut req = state.http_client.get(&url).header("x-knowledge-user-role", "admin");
        if let Some(secret) = &state.config.proxy_secret {
            req = req.header("x-knowledge-proxy-secret", secret);
        }
        reachable = matches!(
            req.timeout(std::time::Duration::from_secs(4)).send().await,
            Ok(r) if r.status().is_success()
        );
    }
    json(
        serde_json::json!({
            "configured": configured,
            "url": state.config.stack_health_url,
            "reachable": reachable,
        }),
        StatusCode::OK,
    )
}

fn json(body: serde_json::Value, status: StatusCode) -> Response {
    let mut resp = Response::new(Body::from(body.to_string()));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        "content-type",
        HeaderValue::from_static("application/json"),
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::allowed;

    #[test]
    fn host_engine_allowlist_works() {
        assert!(allowed("GET", "engine"));
        assert!(allowed("GET", "models"));
        assert!(allowed("GET", "models/active"));
        assert!(allowed("GET", "models/settings"));
        assert!(allowed("POST", "models/select"));
        assert!(allowed("POST", "models/settings"));
        assert!(allowed("POST", "containers/restart"));
        assert!(!allowed("DELETE", "models"));
        assert!(!allowed("GET", "../health"));
        assert!(!allowed("POST", "unknown"));
    }
}

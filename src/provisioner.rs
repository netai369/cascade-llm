//! Server-side passthrough to the stack's GPU provisioner.
//!
//! ## Why this lives in the gateway
//!
//! The GPU fleet is *not* an independent product: a rented instance only becomes
//! routable once the provisioner registers it into this gateway's
//! [`crate::registry::UpstreamRegistry`] (gotcha: the registry is in-memory, so a
//! gateway restart empties it until `reconcile_once` repopulates it). Users were
//! therefore managing one system from two dashboards — the provisioner UI for the
//! fleet, the gateway UI for the pool the fleet lands in — and the second half of
//! the state (why a node is absent, what it costs, whether it is still billing)
//! was invisible from the gateway side.
//!
//! Everything the fleet does, the gateway can therefore drive, and this module is
//! the transport for that.
//!
//! ## Why a passthrough instead of a new client
//!
//! The provisioner's request/response schema is large (instances, cost records,
//! flavor filters, model catalog) and belongs to the provisioner's own version
//! cadence. Duplicating it here would guarantee drift. So we forward verbatim
//! behind three hard rules:
//!
//! 1. **Path allowlist.** Only the exact `(method, path)` pairs the UI needs are
//!    forwarded. Anything else is a 404 *from the gateway* and never reaches the
//!    provisioner — this is not an open proxy even for an admin.
//! 2. **Admin key.** The routes sit behind [`crate::handlers::require_admin`].
//!    Through Caddy the key is injected server-side after `forward_auth`; on the
//!    raw loopback port the caller must present it. Either way the browser holds
//!    exactly one credential, and it is the same one it already uses.
//! 3. **Key stays here.** The provisioner's `X-API-Key` (`KNOWLEDGE_API_KEY`) is
//!    attached server-side and never echoed. Only bodies come back, and the
//!    provisioner already masks provider tokens in its listings.

use axum::{
    body::Body,
    extract::{Path, Request, State},
    http::{HeaderValue, StatusCode},
    response::Response,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::registry::RegisterUpstreamRequest;
use crate::state::GatewayState;

const STANDALONE_PROV_KEY: &str = "standalone_provisioner";

/// `(method, path)` pairs the gateway forwards. GET reads, the rest are the
/// lifecycle calls whose effect is visible in our own registry.
fn allowed(method: &str, path: &str) -> bool {
    if path.is_empty() || path.split('/').any(|s| s.is_empty() || s == "." || s == "..") {
        return false;
    }
    match (method, path) {
        // --- reads -------------------------------------------------------
        ("GET", "health")
        | ("GET", "instances")
        | ("GET", "inference-nodes")
        | ("GET", "inference-nodes/telemetry")
        | ("GET", "budget")
        | ("GET", "costs")
        | ("GET", "costs/records")
        | ("GET", "providers")
        | ("GET", "settings")
        | ("GET", "flavors")
        | ("GET", "model-catalog")
        | ("GET", "external-llms")
        | ("GET", "provider-catalog")
        | ("GET", "pollinations/models") => true,

        // --- fleet lifecycle ---------------------------------------------
        ("POST", "instances")
        | ("POST", "inference-nodes")
        | ("POST", "inference-nodes/pollinations")
        | ("POST", "cloud-toggle")
        | ("POST", "reconcile")
        | ("POST", "budget")
        | ("PUT", "budget")
        | ("PUT", "settings")
        | ("POST", "settings")
        | ("POST", "external-llms")
        | ("POST", "external-llms/discover")
        | ("POST", "external-llms/reconcile") => true,

        // --- per-instance / per-node ------------------------------------
        // GET/DELETE `/instances/{id}`.
        ("GET" | "DELETE", p) if single_slug_path("instances", p) => true,

        // --- generic OpenAI-compatible endpoints (per entry) --------------
        // PUT/DELETE `external-llms/{id}` and POST `external-llms/{id}/test`.
        ("PUT" | "DELETE" | "POST", p) if external_entry_path(method, p) => true,

        // --- per-node lifecycle & logs ----------------------------------
        // Strict allowlist for `/inference-nodes/{id}[/{verb}]`:
        // - GET `inference-nodes/{id}`
        // - DELETE `inference-nodes/{id}`
        // - GET `inference-nodes/{id}/logs`
        // - POST `inference-nodes/{id}/(activate|deactivate|terminate)`
        ("GET" | "POST" | "DELETE", p) => inference_node_path(method, p),

        _ => false,
    }
}

fn is_slug(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn single_slug_path(prefix: &str, p: &str) -> bool {
    let segs: Vec<&str> = p.split('/').collect();
    segs.len() == 2 && segs[0] == prefix && is_slug(segs[1])
}

fn inference_node_path(method: &str, p: &str) -> bool {
    let segs: Vec<&str> = p.split('/').collect();
    if segs.first() != Some(&"inference-nodes") || segs.len() < 2 || segs.len() > 3 {
        return false;
    }
    if !is_slug(segs[1]) {
        return false;
    }
    match (method, segs.len()) {
        ("GET" | "DELETE", 2) => true,
        ("GET", 3) => segs[2] == "logs",
        ("POST", 3) => matches!(segs[2], "activate" | "deactivate" | "terminate"),
        _ => false,
    }
}

/// `external-llms/{id}` (PUT, DELETE) and `external-llms/{id}/test` (POST).
/// The id must be a plain slug, same rule as inference-node ids.
fn external_entry_path(method: &str, p: &str) -> bool {
    let segs: Vec<&str> = p.split('/').collect();
    if segs.first() != Some(&"external-llms") || segs.len() < 2 || segs.len() > 3 {
        return false;
    }
    let id_ok = segs[1].chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        && !segs[1].is_empty();
    match (method, segs.len()) {
        ("PUT" | "DELETE", 2) => id_ok,
        ("POST", 3) => id_ok && segs[2] == "test",
        _ => false,
    }
}

/// Re-uses the gateway's shared client so keep-alive and the configured
/// timeouts apply. `request` is consumed; `tail` is the allowlisted sub-path.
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
                "error": "not an allowed provisioner endpoint",
                "method": method_str,
                "path": tail,
            }),
            StatusCode::NOT_FOUND,
        );
    }

    if state.config.standalone && state.config.provisioner_url.is_none() {
        let bytes = match axum::body::to_bytes(request.into_body(), 64 * 1024).await {
            Ok(b) => b,
            Err(e) => {
                return json(
                    serde_json::json!({"error": format!("could not read request body: {}", e)}),
                    StatusCode::BAD_REQUEST,
                )
            }
        };
        return standalone_handle(&state, &method_str, &tail, &bytes).await;
    }

    let Some(base) = state.config.provisioner_url.as_deref() else {
        return json(
            serde_json::json!({
                "error": "GPU provisioner integration is disabled",
                "hint": "set GPU_PROVISIONER_URL on the gateway to enable it",
            }),
            StatusCode::SERVICE_UNAVAILABLE,
        );
    };

    let (parts, body) = request.into_parts();
    let mut url = format!("{}/api/v1/{}", base.trim_end_matches('/'), tail);
    if let Some(q) = parts.uri.query().filter(|q| !q.is_empty()) {
        url.push('?');
        url.push_str(q);
    }
    tracing::debug!("provisioner proxy: {} {}", method_str, url);

    let mut builder = state
        .http_client
        .request(method.clone(), &url)
        .timeout(std::time::Duration::from_secs(120))
        .header("x-knowledge-user-role", "admin");
    if let Some(key) = &state.config.provisioner_api_key {
        builder = builder.header("x-api-key", key);
    }
    if let Some(secret) = &state.config.proxy_secret {
        builder = builder.header("x-knowledge-proxy-secret", secret);
    }
    if let Some(ct) = parts.headers.get("content-type") {
        builder = builder.header("content-type", ct.clone());
    }

    // Collect the body first: axum and reqwest have distinct body types, and
    // these payloads are small control-plane JSON.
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
            tracing::warn!("provisioner call {} failed: {}", url, e);
            return json(
                serde_json::json!({
                    "error": "provisioner unreachable",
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
    // Pass the upstream body and content-type through unchanged so JSON errors
    // and plain-text `/logs` responses both render properly.
    let mut out = Response::new(Body::from(body_bytes));
    *out.status_mut() = status;
    out.headers_mut()
        .insert(axum::http::header::CONTENT_TYPE, content_type);
    out
}

/// Single liveness probe used by the overview header (the UI shows one dot for
/// "can the gateway reach the provisioner"), separate from the richer
/// [`status`] call the fleet section makes.
pub async fn reachable(state: &Arc<GatewayState>, base: &str) -> bool {
    let mut req = state
        .http_client
        .get(format!("{}/api/v1/health", base.trim_end_matches('/')))
        .header("x-knowledge-user-role", "admin");
    if let Some(key) = &state.config.provisioner_api_key {
        req = req.header("x-api-key", key);
    }
    if let Some(secret) = &state.config.proxy_secret {
        req = req.header("x-knowledge-proxy-secret", secret);
    }
    matches!(
        req.timeout(std::time::Duration::from_secs(5)).send().await,
        Ok(r) if r.status().is_success()
    )
}

/// Whether the integration is configured at all — the UI uses this to render an
/// honest empty state instead of a stream of 502s.
pub async fn status(State(state): State<Arc<GatewayState>>) -> Response {
    if state.config.standalone && state.config.provisioner_url.is_none() {
        let store = load_standalone(&state);
        return json(
            serde_json::json!({
                "configured": true,
                "mode": "standalone",
                "url": serde_json::Value::Null,
                "reachable": true,
                "health": {
                    "status": "ok",
                    "mode": "standalone",
                    "instances": store.instances.len(),
                    "cloud_enabled": store.cloud_enabled,
                },
                "api_key_set": store.settings.runpod_api_key.is_some() || store.settings.vast_api_key.is_some(),
            }),
            StatusCode::OK,
        );
    }
    let configured = state.config.provisioner_url.is_some();
    let mut reachable = false;
    let mut detail = serde_json::Value::Null;
    if let Some(base) = state.config.provisioner_url.as_deref() {
        let mut req = state
            .http_client
            .get(format!("{}/api/v1/health", base.trim_end_matches('/')))
            .header("x-knowledge-user-role", "admin");
        if let Some(key) = &state.config.provisioner_api_key {
            req = req.header("x-api-key", key);
        }
        if let Some(secret) = &state.config.proxy_secret {
            req = req.header("x-knowledge-proxy-secret", secret);
        }
        match req.timeout(std::time::Duration::from_secs(5)).send().await {
            Ok(r) if r.status().is_success() => {
                reachable = true;
                detail = r.json::<serde_json::Value>().await.unwrap_or(serde_json::Value::Null);
            }
            Ok(r) => {
                detail = serde_json::json!({"status": r.status().as_u16()});
            }
            Err(e) => {
                tracing::debug!("provisioner status probe failed: {}", e);
                detail = serde_json::json!({"error": e.to_string()});
            }
        }
    }
    json(
        serde_json::json!({
            "configured": configured,
            "url": state.config.provisioner_url,
            "reachable": reachable,
            "health": detail,
            // The key is configured, never its value.
            "api_key_set": state.config.provisioner_api_key.is_some(),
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StandaloneSettings {
    #[serde(default)]
    runpod_api_key: Option<String>,
    #[serde(default)]
    vast_api_key: Option<String>,
    #[serde(default = "default_reap_minutes")]
    idle_reap_minutes: u64,
}

fn default_reap_minutes() -> u64 {
    15
}

impl Default for StandaloneSettings {
    fn default() -> Self {
        Self {
            runpod_api_key: None,
            vast_api_key: None,
            idle_reap_minutes: default_reap_minutes(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StandaloneInstance {
    id: String,
    provider: String,
    flavor: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    endpoint_url: Option<String>,
    #[serde(default)]
    bearer_token: Option<String>,
    status: String,
    #[serde(default)]
    hourly_usd: f64,
    #[serde(default)]
    created_at_epoch: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StandaloneStore {
    #[serde(default = "default_true")]
    cloud_enabled: bool,
    #[serde(default = "default_budget")]
    monthly_budget_usd: f64,
    #[serde(default)]
    settings: StandaloneSettings,
    #[serde(default)]
    instances: Vec<StandaloneInstance>,
}

fn default_true() -> bool {
    true
}

fn default_budget() -> f64 {
    50.0
}

impl Default for StandaloneStore {
    fn default() -> Self {
        Self {
            cloud_enabled: true,
            monthly_budget_usd: default_budget(),
            settings: StandaloneSettings::default(),
            instances: Vec::new(),
        }
    }
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn mask_opt(v: &Option<String>) -> Option<String> {
    v.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(|s| {
        if s.len() <= 4 {
            "***".to_string()
        } else {
            format!("****{}", &s[s.len() - 4..])
        }
    })
}

fn load_standalone(state: &GatewayState) -> StandaloneStore {
    state
        .db
        .load_config(STANDALONE_PROV_KEY)
        .ok()
        .flatten()
        .and_then(|s| serde_json::from_str::<StandaloneStore>(&s).ok())
        .unwrap_or_default()
}

fn save_standalone(state: &GatewayState, store: &StandaloneStore) -> Result<(), String> {
    let raw = serde_json::to_string(store).map_err(|e| e.to_string())?;
    state.db.save_config(STANDALONE_PROV_KEY, &raw).map_err(|e| e.to_string())
}

fn flavor_hourly(flavor: &str) -> f64 {
    match flavor.to_ascii_lowercase().as_str() {
        "t4" => 0.16,
        "l4" => 0.44,
        "rtx4090" | "rtx-4090" | "4090" => 0.49,
        "a10g" => 0.75,
        "a100-40gb" | "a100_40" => 1.29,
        "a100-80gb" | "a100_80" | "a100" => 1.69,
        "h100" => 2.89,
        _ => 0.50,
    }
}

fn settings_view(s: &StandaloneSettings) -> serde_json::Value {
    serde_json::json!({
        "runpod_api_key_set": s.runpod_api_key.as_deref().is_some_and(|k| !k.trim().is_empty()),
        "runpod_api_key_masked": mask_opt(&s.runpod_api_key),
        "vast_api_key_set": s.vast_api_key.as_deref().is_some_and(|k| !k.trim().is_empty()),
        "vast_api_key_masked": mask_opt(&s.vast_api_key),
        "idle_reap_minutes": s.idle_reap_minutes,
    })
}

async fn sync_instance_registry(state: &GatewayState, inst: &StandaloneInstance) {
    let Some(url) = inst.endpoint_url.as_deref().map(str::trim).filter(|s| !s.is_empty()) else {
        return;
    };
    let role = if inst.role.trim().is_empty() {
        "main"
    } else {
        inst.role.trim()
    };
    let req = RegisterUpstreamRequest {
        id: Some(inst.id.clone()),
        endpoint_url: Some(url.to_string()),
        engine: Some(format!("gpu-{}", inst.provider)),
        bearer_token: inst.bearer_token.clone(),
        weight: Some(1),
        label: Some(format!("{} ({})", inst.flavor, inst.provider)),
        provider: Some(inst.provider.clone()),
        cost_per_hour: Some(inst.hourly_usd),
        enabled: Some(inst.status == "running"),
        model: inst.model.clone(),
        ..Default::default()
    };
    state.registry.write().await.upsert_local_managed(role, req);
}

async fn standalone_handle(state: &GatewayState, method: &str, path: &str, body: &[u8]) -> Response {
    let mut store = load_standalone(state);
    let parsed_body: serde_json::Value = if body.is_empty() {
        serde_json::json!({})
    } else {
        match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => return json(serde_json::json!({"error": format!("invalid json: {e}")}), StatusCode::BAD_REQUEST),
        }
    };

    match (method, path) {
        ("GET", "health") => json(serde_json::json!({"status": "ok", "mode": "standalone"}), StatusCode::OK),
        ("GET", "providers") => json(
            serde_json::json!({
                "providers": [
                    {"id": "runpod", "name": "RunPod", "configured": store.settings.runpod_api_key.is_some()},
                    {"id": "vast", "name": "Vast.ai", "configured": store.settings.vast_api_key.is_some()},
                    {"id": "custom", "name": "Custom / BYO GPU", "configured": true}
                ]
            }),
            StatusCode::OK,
        ),
        ("GET", "flavors") => json(
            serde_json::json!({
                "flavors": [
                    {"id": "T4", "vram_gb": 16, "hourly_usd": 0.16},
                    {"id": "L4", "vram_gb": 24, "hourly_usd": 0.44},
                    {"id": "RTX-4090", "vram_gb": 24, "hourly_usd": 0.49},
                    {"id": "A10G", "vram_gb": 24, "hourly_usd": 0.75},
                    {"id": "A100-40GB", "vram_gb": 40, "hourly_usd": 1.29},
                    {"id": "A100-80GB", "vram_gb": 80, "hourly_usd": 1.69},
                    {"id": "H100", "vram_gb": 80, "hourly_usd": 2.89}
                ]
            }),
            StatusCode::OK,
        ),
        ("GET", "model-catalog" | "provider-catalog") => json(
            serde_json::json!({
                "models": [
                    {"id": "Qwen/Qwen2.5-7B-Instruct-GGUF", "min_vram_gb": 8},
                    {"id": "Qwen/Qwen2.5-32B-Instruct-GGUF", "min_vram_gb": 24},
                    {"id": "Qwen/Qwen3-30B-A3B-GGUF", "min_vram_gb": 24},
                    {"id": "meta-llama/Llama-3.3-70B-Instruct", "min_vram_gb": 48}
                ]
            }),
            StatusCode::OK,
        ),
        ("GET", "settings") => json(settings_view(&store.settings), StatusCode::OK),
        ("POST" | "PUT", "settings") => {
            if let Some(k) = parsed_body.get("runpod_api_key").and_then(|v| v.as_str()) {
                store.settings.runpod_api_key = if k.trim().is_empty() { None } else { Some(k.trim().to_string()) };
            }
            if let Some(k) = parsed_body.get("vast_api_key").and_then(|v| v.as_str()) {
                store.settings.vast_api_key = if k.trim().is_empty() { None } else { Some(k.trim().to_string()) };
            }
            if let Some(m) = parsed_body.get("idle_reap_minutes").and_then(|v| v.as_u64()) {
                store.settings.idle_reap_minutes = m.max(1);
            }
            if let Err(e) = save_standalone(state, &store) {
                return json(serde_json::json!({"error": e}), StatusCode::INTERNAL_SERVER_ERROR);
            }
            json(settings_view(&store.settings), StatusCode::OK)
        }
        ("GET", "budget" | "costs") => {
            let hourly_burn: f64 = store.instances.iter().filter(|i| i.status == "running").map(|i| i.hourly_usd).sum();
            json(serde_json::json!({"monthly_budget_usd": store.monthly_budget_usd, "hourly_burn_usd": hourly_burn, "cloud_enabled": store.cloud_enabled}), StatusCode::OK)
        }
        ("POST" | "PUT", "budget") => {
            if let Some(b) = parsed_body.get("monthly_budget_usd").and_then(|v| v.as_f64()) {
                store.monthly_budget_usd = b.max(0.0);
            }
            let _ = save_standalone(state, &store);
            json(serde_json::json!({"monthly_budget_usd": store.monthly_budget_usd}), StatusCode::OK)
        }
        ("GET", "costs/records") => json(serde_json::json!({"records": []}), StatusCode::OK),
        ("GET", "instances" | "inference-nodes") => json(serde_json::json!({"instances": store.instances, "nodes": store.instances}), StatusCode::OK),
        ("POST", "instances" | "inference-nodes") => {
            let provider = parsed_body.get("provider").and_then(|v| v.as_str()).unwrap_or("custom").to_string();
            let flavor = parsed_body.get("flavor").and_then(|v| v.as_str()).unwrap_or("T4").to_string();
            let role = parsed_body.get("role").and_then(|v| v.as_str()).unwrap_or("main").to_string();
            let endpoint_url = parsed_body.get("endpoint_url").and_then(|v| v.as_str()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            let id = parsed_body.get("id").and_then(|v| v.as_str()).map(str::to_string).unwrap_or_else(|| format!("gpu-{}-{}", provider, now_epoch()));
            let inst = StandaloneInstance {
                id: id.clone(),
                provider,
                flavor: flavor.clone(),
                role,
                model: parsed_body.get("model").and_then(|v| v.as_str()).map(str::to_string),
                endpoint_url: endpoint_url.clone(),
                bearer_token: parsed_body.get("bearer_token").and_then(|v| v.as_str()).map(str::to_string),
                status: if endpoint_url.is_some() { "running".to_string() } else { "provisioning".to_string() },
                hourly_usd: flavor_hourly(&flavor),
                created_at_epoch: now_epoch(),
            };
            sync_instance_registry(state, &inst).await;
            store.instances.retain(|i| i.id != id);
            store.instances.push(inst.clone());
            let _ = save_standalone(state, &store);
            json(serde_json::json!({"instance": inst}), StatusCode::CREATED)
        }
        ("POST", "cloud-toggle") => {
            store.cloud_enabled = parsed_body.get("enabled").and_then(|v| v.as_bool()).unwrap_or(!store.cloud_enabled);
            let _ = save_standalone(state, &store);
            json(serde_json::json!({"cloud_enabled": store.cloud_enabled}), StatusCode::OK)
        }
        ("POST", "reconcile") => {
            for inst in &store.instances {
                sync_instance_registry(state, inst).await;
            }
            json(serde_json::json!({"reconciled": store.instances.len()}), StatusCode::OK)
        }
        ("DELETE", p) if p.starts_with("instances/") || p.starts_with("inference-nodes/") => {
            let id = p.split('/').nth(1).unwrap_or("");
            let before = store.instances.len();
            store.instances.retain(|i| i.id != id);
            state.registry.write().await.remove_id(id);
            let _ = save_standalone(state, &store);
            if store.instances.len() == before {
                json(serde_json::json!({"error": "instance not found"}), StatusCode::NOT_FOUND)
            } else {
                json(serde_json::json!({"deleted": id}), StatusCode::OK)
            }
        }
        ("GET", p) if p.starts_with("instances/") || p.starts_with("inference-nodes/") => {
            let id = p.split('/').nth(1).unwrap_or("");
            match store.instances.iter().find(|i| i.id == id) {
                Some(inst) => json(serde_json::json!({"instance": inst}), StatusCode::OK),
                None => json(serde_json::json!({"error": "instance not found"}), StatusCode::NOT_FOUND),
            }
        }
        _ => json(serde_json::json!({"ok": true, "mode": "standalone"}), StatusCode::OK),
    }
}

#[cfg(test)]
mod tests {
    use super::allowed;

    #[test]
    fn external_llm_lifecycle_is_allowed() {
        assert!(allowed("GET", "external-llms"));
        assert!(allowed("POST", "external-llms"));
        assert!(allowed("POST", "external-llms/discover"));
        assert!(allowed("POST", "external-llms/reconcile"));
        assert!(allowed("GET", "pollinations/models"));
        assert!(allowed("PUT", "external-llms/ext-1a2b3c4d"));
        assert!(allowed("DELETE", "external-llms/ext-1a2b3c4d"));
        assert!(allowed("POST", "external-llms/ext-1a2b3c4d/test"));
    }

    #[test]
    fn provider_catalog_read_is_allowed_and_only_as_get() {
        assert!(allowed("GET", "provider-catalog"));
        assert!(allowed("POST", "external-llms/discover"));
        assert!(!allowed("POST", "provider-catalog"));
        assert!(!allowed("PUT", "provider-catalog"));
        assert!(!allowed("GET", "provider-catalog/../budget"));
    }

    #[test]
    fn external_llm_rejects_traversal_and_wrong_verbs() {
        assert!(!allowed("POST", "external-llms/ext-1/../../budget"));
        assert!(!allowed("PUT", "external-llms/ext-1/test"));
        assert!(!allowed("POST", "external-llms/ext-1"));
        assert!(!allowed("DELETE", "external-llms/ext-1/test"));
        assert!(!allowed("PUT", "external-llms"));
        assert!(!allowed("POST", "external-llms/ext%2F1/test"));
        assert!(!allowed("POST", "external-llms/ext?x=1/test"));
    }

    #[test]
    fn inference_node_allowlist_restricts_verbs_and_methods() {
        assert!(allowed("GET", "inference-nodes/gpu_1"));
        assert!(allowed("DELETE", "inference-nodes/gpu_1"));
        assert!(allowed("GET", "inference-nodes/gpu_1/logs"));
        assert!(allowed("POST", "inference-nodes/gpu_1/activate"));
        assert!(allowed("POST", "inference-nodes/gpu_1/deactivate"));
        assert!(allowed("POST", "inference-nodes/gpu_1/terminate"));

        assert!(!allowed("POST", "inference-nodes/gpu_1"));
        assert!(!allowed("GET", "inference-nodes/gpu_1/activate"));
        assert!(!allowed("GET", "inference-nodes/gpu_1/terminate"));
        assert!(!allowed("GET", "inference-nodes/gpu_1/arbitrary"));
        assert!(!allowed("POST", "inference-nodes/gpu_1/arbitrary"));
        assert!(!allowed("DELETE", "inference-nodes/gpu_1/logs"));
        assert!(!allowed("GET", "inference-nodes/gpu_1/logs/extra"));
    }

    #[tokio::test]
    async fn proxy_preserves_content_type_redacts_502_url_and_reachable_sends_headers() {
        use axum::{http::HeaderMap, routing::get, Router};
        use http_body_util::BodyExt;
        use std::sync::{Arc, Mutex};

        let seen = Arc::new(Mutex::new(Vec::<(Option<String>, Option<String>, Option<String>)>::new()));
        let seen_clone = seen.clone();
        let app = Router::new()
            .route(
                "/api/v1/health",
                get(move |h: HeaderMap| {
                    let cap = seen_clone.clone();
                    async move {
                        cap.lock().unwrap().push((
                            h.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::to_string),
                            h.get("x-knowledge-proxy-secret").and_then(|v| v.to_str().ok()).map(str::to_string),
                            h.get("x-knowledge-user-role").and_then(|v| v.to_str().ok()).map(str::to_string),
                        ));
                        "ok"
                    }
                }),
            )
            .route(
                "/api/v1/inference-nodes/gpu_1/logs",
                get(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/plain; charset=utf-8")],
                        "line1\nline2",
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let mut cfg = crate::config::AppConfig::from_env();
        cfg.provisioner_url = Some(origin.clone());
        cfg.provisioner_api_key = Some("prov-key".into());
        cfg.proxy_secret = Some("proxy-sec".into());
        let state = Arc::new(crate::state::GatewayState::new(
            cfg,
            Arc::new(crate::cascade_features::MetricsRegistry::init()),
            Arc::new(crate::db::Db::new_in_memory().unwrap()),
        ));

        assert!(super::reachable(&state, &origin).await);
        let captured = seen.lock().unwrap().clone();
        assert_eq!(
            captured.as_slice(),
            &[(
                Some("prov-key".to_string()),
                Some("proxy-sec".to_string()),
                Some("admin".to_string()),
            )]
        );

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/web/api/provisioner/inference-nodes/gpu_1/logs")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = super::proxy(
            axum::extract::State(state),
            axum::http::Method::GET,
            axum::extract::Path("inference-nodes/gpu_1/logs".to_string()),
            req,
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/plain; charset=utf-8")
        );
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&body[..], b"line1\nline2");

        // Unreachable port: 502 body must not leak internal URL.
        let dead = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_addr = dead.local_addr().unwrap();
        drop(dead);
        let mut cfg2 = crate::config::AppConfig::from_env();
        cfg2.provisioner_url = Some(format!("http://{}", dead_addr));
        let state2 = Arc::new(crate::state::GatewayState::new(
            cfg2,
            Arc::new(crate::cascade_features::MetricsRegistry::init()),
            Arc::new(crate::db::Db::new_in_memory().unwrap()),
        ));
        let req2 = axum::http::Request::builder()
            .method("GET")
            .uri("/web/api/provisioner/instances")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp2 = super::proxy(
            axum::extract::State(state2),
            axum::http::Method::GET,
            axum::extract::Path("instances".to_string()),
            req2,
        )
        .await;
        assert_eq!(resp2.status(), axum::http::StatusCode::BAD_GATEWAY);
        let err_body = String::from_utf8(
            resp2.into_body().collect().await.unwrap().to_bytes().to_vec(),
        )
        .unwrap();
        assert!(!err_body.contains(&dead_addr.to_string()));
    }

    #[tokio::test]
    async fn standalone_provisioner_status_flavors_settings_and_instances() {
        use http_body_util::BodyExt;
        use std::sync::Arc;
        let mut cfg = crate::config::AppConfig::from_env();
        cfg.standalone = true;
        cfg.provisioner_url = None;
        let state = Arc::new(crate::state::GatewayState::new(
            cfg,
            Arc::new(crate::cascade_features::MetricsRegistry::init()),
            Arc::new(crate::db::Db::new_in_memory().unwrap()),
        ));

        let st = super::status(axum::extract::State(state.clone())).await;
        assert_eq!(st.status(), axum::http::StatusCode::OK);
        let st_json: serde_json::Value = serde_json::from_slice(&st.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(st_json["configured"], true);
        assert_eq!(st_json["mode"], "standalone");

        let req_settings = axum::http::Request::builder()
            .method("PUT")
            .uri("/web/api/provisioner/settings")
            .body(axum::body::Body::from(r#"{"runpod_api_key":"rpa_secret_123456","idle_reap_minutes":15}"#))
            .unwrap();
        let set_resp = super::proxy(
            axum::extract::State(state.clone()),
            axum::http::Method::PUT,
            axum::extract::Path("settings".to_string()),
            req_settings,
        )
        .await;
        let set_text = String::from_utf8(set_resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(!set_text.contains("rpa_secret_123456"));
        assert!(set_text.contains("****3456"));

        let req_create = axum::http::Request::builder()
            .method("POST")
            .uri("/web/api/provisioner/instances")
            .body(axum::body::Body::from(r#"{"id":"gpu-test-1","provider":"runpod","flavor":"T4","role":"main","endpoint_url":"http://127.0.0.1:9123"}"#))
            .unwrap();
        let create_resp = super::proxy(
            axum::extract::State(state.clone()),
            axum::http::Method::POST,
            axum::extract::Path("instances".to_string()),
            req_create,
        )
        .await;
        assert_eq!(create_resp.status(), axum::http::StatusCode::CREATED);
        assert!(state.registry.read().await.get("gpu-test-1").is_some());

        let req_del = axum::http::Request::builder()
            .method("DELETE")
            .uri("/web/api/provisioner/instances/gpu-test-1")
            .body(axum::body::Body::empty())
            .unwrap();
        let del_resp = super::proxy(
            axum::extract::State(state.clone()),
            axum::http::Method::DELETE,
            axum::extract::Path("instances/gpu-test-1".to_string()),
            req_del,
        )
        .await;
        assert_eq!(del_resp.status(), axum::http::StatusCode::OK);
        assert!(state.registry.read().await.get("gpu-test-1").is_none());
    }
}

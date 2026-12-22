//! Axum router assembly — shared by the binary and integration tests.

use crate::{access, auth, cascade_features, handlers, state::GatewayState};
use axum::{
    extract::{ConnectInfo, DefaultBodyLimit, State},
    http::{HeaderValue, Method, StatusCode},
    middleware,
    response::Response,
    routing::{delete, get, post, put},
    Router,
};
use http_body_util::Limited;
use std::net::SocketAddr;
use std::sync::Arc;

const ADMIN_BODY_LIMIT: usize = 64 * 1024;
const LOGIN_BODY_LIMIT: usize = 2 * 1024 * 1024;
const INFERENCE_BODY_LIMIT: usize = 32 * 1024 * 1024;

pub fn build_router(state: Arc<GatewayState>) -> Router {
    // Mutating dashboard/pipeline routes: guarded by the admin key or session
    // cookie as soon as admin auth is configured. `route_layer` runs before
    // body extraction so unauthenticated or cross-origin requests cannot reach
    // the handler or parse JSON at all.
    let admin_routes = Router::new()
        .route("/web/api/settings", put(handlers::update_settings))
        .route(
            "/web/api/routing-strategy",
            put(handlers::set_routing_strategy),
        )
        .route("/web/api/providers", post(handlers::add_provider))
        .route(
            "/web/api/providers/:id",
            put(handlers::update_provider).delete(handlers::delete_provider),
        )
        .route("/web/api/providers/:id/test", post(handlers::test_provider))
        .route("/api/providers", post(handlers::add_provider))
        .route(
            "/api/providers/:id",
            put(handlers::update_provider).delete(handlers::delete_provider),
        )
        .route("/api/providers/:id/test", post(handlers::test_provider))
        .route(
            "/web/api/providers/discover",
            post(handlers::discover_provider_models),
        )
        .route(
            "/api/providers/discover",
            post(handlers::discover_provider_models),
        )
        .route(
            "/extraction/v1/backends",
            post(handlers::register_extraction_backend_handler),
        )
        .route(
            "/extraction/v1/backends/:id",
            delete(handlers::remove_extraction_backend_handler),
        )
        // Usage metering summary (see usage.rs). Admin-only: exposes per-tenant consumption.
        .route("/web/api/v1/admin/usage", get(crate::usage::admin_usage))
        .route("/api/v1/admin/usage", get(crate::usage::admin_usage))
        // External access: public URL + endpoint catalog, service key reveal, and metered keys.
        .route("/web/api/access", get(access::access_info))
        .route("/api/access", get(access::access_info))
        .route(
            "/web/api/access/service-key",
            get(access::reveal_service_key),
        )
        .route("/api/access/service-key", get(access::reveal_service_key))
        .route(
            "/web/api/access/keys",
            get(access::list_keys).post(access::create_key),
        )
        .route(
            "/api/access/keys",
            get(access::list_keys).post(access::create_key),
        )
        .route("/web/api/access/keys/:id", delete(access::delete_key))
        .route("/api/access/keys/:id", delete(access::delete_key))
        // GPU provisioner passthrough (admin-only, allowlisted inside `provisioner::proxy`).
        .route(
            "/web/api/provisioner/status",
            get(crate::provisioner::status),
        )
        .route("/api/provisioner/status", get(crate::provisioner::status))
        .route(
            "/web/api/provisioner/*tail",
            get(crate::provisioner::proxy)
                .post(crate::provisioner::proxy)
                .put(crate::provisioner::proxy)
                .delete(crate::provisioner::proxy),
        )
        .route(
            "/api/provisioner/*tail",
            get(crate::provisioner::proxy)
                .post(crate::provisioner::proxy)
                .put(crate::provisioner::proxy)
                .delete(crate::provisioner::proxy),
        )
        // Host engine passthrough.
        .route("/web/api/host-engine/status", get(crate::engine::status))
        .route("/api/host-engine/status", get(crate::engine::status))
        .route(
            "/web/api/host-engine/*tail",
            get(crate::engine::proxy).post(crate::engine::proxy),
        )
        .route(
            "/api/host-engine/*tail",
            get(crate::engine::proxy).post(crate::engine::proxy),
        )
        // Optional one-stop endpoint services (STT / TTS / image), admin-only toggles.
        .route(
            "/web/api/services/:id/enable",
            post(crate::services::enable),
        )
        .route("/api/services/:id/enable", post(crate::services::enable))
        .route(
            "/web/api/services/:id/disable",
            post(crate::services::disable),
        )
        .route("/api/services/:id/disable", post(crate::services::disable))
        // Kaggle/Colab notebook hosting: credentials, launches and quota ticks.
        .route(
            "/web/api/notebooks/credentials",
            put(crate::notebooks::save_credentials).post(crate::notebooks::save_credentials),
        )
        .route(
            "/api/notebooks/credentials",
            put(crate::notebooks::save_credentials).post(crate::notebooks::save_credentials),
        )
        .route("/web/api/notebooks/launch", post(crate::notebooks::launch))
        .route("/api/notebooks/launch", post(crate::notebooks::launch))
        // Notebook IPynb download and endpoint update routes
        .route("/web/api/notebooks/:id/ipynb", get(crate::notebooks::ipynb))
        .route("/api/notebooks/:id/ipynb", get(crate::notebooks::ipynb))
        .route(
            "/web/api/notebooks/:id/endpoint",
            post(crate::notebooks::set_endpoint),
        )
        .route(
            "/api/notebooks/:id/endpoint",
            post(crate::notebooks::set_endpoint),
        )
        .route("/web/api/notebooks/:id/stop", post(crate::notebooks::stop))
        .route("/api/notebooks/:id/stop", post(crate::notebooks::stop))
        .route(
            "/web/api/notebooks/:id/role",
            post(crate::notebooks::set_role),
        )
        .route("/api/notebooks/:id/role", post(crate::notebooks::set_role))
        .route("/web/api/notebooks/:id", delete(crate::notebooks::delete))
        .route("/api/notebooks/:id", delete(crate::notebooks::delete))
        .route(
            "/web/api/notebooks/quota/tick",
            post(crate::notebooks::quota_tick),
        )
        .route(
            "/api/notebooks/quota/tick",
            post(crate::notebooks::quota_tick),
        )
        // Standalone local `llama.cpp` launcher mutations (admin-only).
        .route(
            "/web/api/local-engine/hardware/refresh",
            post(crate::local_runtime::refresh_hardware),
        )
        .route(
            "/api/local-engine/hardware/refresh",
            post(crate::local_runtime::refresh_hardware),
        )
        .route(
            "/web/api/local-engine/install",
            post(crate::local_runtime::install_runtime),
        )
        .route(
            "/api/local-engine/install",
            post(crate::local_runtime::install_runtime),
        )
        .route(
            "/web/api/local-engine/launch",
            post(crate::local_runtime::launch_model),
        )
        .route(
            "/api/local-engine/launch",
            post(crate::local_runtime::launch_model),
        )
        .route(
            "/web/api/local-engine/instances/:id/stop",
            post(crate::local_runtime::stop_instance),
        )
        .route(
            "/api/local-engine/instances/:id/stop",
            post(crate::local_runtime::stop_instance),
        )
        .route(
            "/web/api/local-engine/instances/:id",
            delete(crate::local_runtime::delete_instance),
        )
        .route(
            "/api/local-engine/instances/:id",
            delete(crate::local_runtime::delete_instance),
        )
        .route(
            "/web/api/local-engine/dirs",
            put(crate::local_runtime::update_dirs),
        )
        .route(
            "/api/local-engine/dirs",
            put(crate::local_runtime::update_dirs),
        )
        // Dynamic upstream registry mutations + admin endpoints (guarded before JSON extraction).
        .route(
            "/web/api/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        .route(
            "/api/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        .route(
            "/web/api/v1/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        .route(
            "/api/v1/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        .route(
            "/web/api/v1/inference-nodes/:id/activate",
            post(handlers::activate_node),
        )
        .route(
            "/web/api/v1/inference-nodes/:id/deactivate",
            post(handlers::deactivate_node),
        )
        .route(
            "/web/api/v1/admin/upstreams",
            get(handlers::admin_upstreams),
        )
        .route(
            "/web/api/v1/admin/upstreams/probe",
            post(handlers::probe_upstreams),
        )
        .route(
            "/web/api/v1/admin/upstreams/refresh-models",
            post(handlers::refresh_models_upstreams),
        )
        .route(
            "/api/v1/inference-nodes/:id/activate",
            post(handlers::activate_node),
        )
        .route(
            "/api/v1/inference-nodes/:id/deactivate",
            post(handlers::deactivate_node),
        )
        .route("/api/v1/admin/upstreams", get(handlers::admin_upstreams))
        .route(
            "/api/v1/admin/upstreams/probe",
            post(handlers::probe_upstreams),
        )
        .route(
            "/api/v1/admin/upstreams/refresh-models",
            post(handlers::refresh_models_upstreams),
        )
        // Sovereign governance admin API (OC-2E), duplicated for /web/api and /api.
        .route(
            "/web/api/governance/settings",
            get(crate::guard_handlers::get_governance_settings)
                .put(crate::guard_handlers::put_governance_settings),
        )
        .route(
            "/api/governance/settings",
            get(crate::guard_handlers::get_governance_settings)
                .put(crate::guard_handlers::put_governance_settings),
        )
        .route(
            "/web/api/governance/autonomy",
            post(crate::guard_handlers::post_autonomy),
        )
        .route(
            "/api/governance/autonomy",
            post(crate::guard_handlers::post_autonomy),
        )
        .route(
            "/web/api/governance/autonomy/simulate",
            get(crate::guard_handlers::simulate_autonomy),
        )
        .route(
            "/api/governance/autonomy/simulate",
            get(crate::guard_handlers::simulate_autonomy),
        )
        .route(
            "/web/api/governance/autonomy/undo/:audit_id",
            post(crate::guard_handlers::undo_autonomy),
        )
        .route(
            "/api/governance/autonomy/undo/:audit_id",
            post(crate::guard_handlers::undo_autonomy),
        )
        .route(
            "/web/api/governance/guardrails/presets",
            get(crate::guard_handlers::list_presets),
        )
        .route(
            "/api/governance/guardrails/presets",
            get(crate::guard_handlers::list_presets),
        )
        .route(
            "/web/api/governance/guardrails",
            get(crate::guard_handlers::list_guardrails)
                .post(crate::guard_handlers::create_guardrail),
        )
        .route(
            "/api/governance/guardrails",
            get(crate::guard_handlers::list_guardrails)
                .post(crate::guard_handlers::create_guardrail),
        )
        .route(
            "/web/api/governance/guardrails/test",
            post(crate::guard_handlers::test_guardrail),
        )
        .route(
            "/api/governance/guardrails/test",
            post(crate::guard_handlers::test_guardrail),
        )
        .route(
            "/web/api/governance/guardrails/:id",
            get(crate::guard_handlers::get_guardrail)
                .put(crate::guard_handlers::update_guardrail)
                .delete(crate::guard_handlers::delete_guardrail),
        )
        .route(
            "/api/governance/guardrails/:id",
            get(crate::guard_handlers::get_guardrail)
                .put(crate::guard_handlers::update_guardrail)
                .delete(crate::guard_handlers::delete_guardrail),
        )
        .route(
            "/web/api/governance/guardrails/:id/history",
            get(crate::guard_handlers::guardrail_history),
        )
        .route(
            "/api/governance/guardrails/:id/history",
            get(crate::guard_handlers::guardrail_history),
        )
        .route(
            "/web/api/governance/guardrails/:id/revert",
            post(crate::guard_handlers::revert_guardrail),
        )
        .route(
            "/api/governance/guardrails/:id/revert",
            post(crate::guard_handlers::revert_guardrail),
        )
        .route(
            "/web/api/governance/guardrails/:id/eval",
            post(crate::guard_handlers::eval_guardrail),
        )
        .route(
            "/api/governance/guardrails/:id/eval",
            post(crate::guard_handlers::eval_guardrail),
        )
        .route(
            "/web/api/governance/matches",
            get(crate::guard_handlers::list_matches),
        )
        .route(
            "/api/governance/matches",
            get(crate::guard_handlers::list_matches),
        )
        .route(
            "/web/api/governance/matches/stats",
            get(crate::guard_handlers::match_stats),
        )
        .route(
            "/api/governance/matches/stats",
            get(crate::guard_handlers::match_stats),
        )
        .route(
            "/web/api/governance/matches/export",
            get(crate::guard_handlers::export_matches),
        )
        .route(
            "/api/governance/matches/export",
            get(crate::guard_handlers::export_matches),
        )
        .route(
            "/web/api/governance/matches/:id/fp",
            post(crate::guard_handlers::mark_match_fp)
                .delete(crate::guard_handlers::unmark_match_fp),
        )
        .route(
            "/api/governance/matches/:id/fp",
            post(crate::guard_handlers::mark_match_fp)
                .delete(crate::guard_handlers::unmark_match_fp),
        )
        .route(
            "/web/api/governance/pii/settings",
            get(crate::guard_handlers::get_pii_settings)
                .put(crate::guard_handlers::put_pii_settings),
        )
        .route(
            "/api/governance/pii/settings",
            get(crate::guard_handlers::get_pii_settings)
                .put(crate::guard_handlers::put_pii_settings),
        )
        .route(
            "/web/api/governance/key-policies",
            get(crate::guard_handlers::list_key_policies),
        )
        .route(
            "/api/governance/key-policies",
            get(crate::guard_handlers::list_key_policies),
        )
        .route(
            "/web/api/governance/key-policies/:key_hash",
            get(crate::guard_handlers::get_key_policy)
                .put(crate::guard_handlers::put_key_policy)
                .delete(crate::guard_handlers::delete_key_policy),
        )
        .route(
            "/api/governance/key-policies/:key_hash",
            get(crate::guard_handlers::get_key_policy)
                .put(crate::guard_handlers::put_key_policy)
                .delete(crate::guard_handlers::delete_key_policy),
        )
        .route(
            "/web/api/governance/audit",
            get(crate::guard_handlers::list_audit),
        )
        .route(
            "/api/governance/audit",
            get(crate::guard_handlers::list_audit),
        )
        .route_layer(middleware::from_fn(|req, next| {
            enforce_body_limit(ADMIN_BODY_LIMIT, req, next)
        }))
        .route_layer(middleware::from_fn(csrf_guard))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            handlers::require_admin,
        ))
        .layer(DefaultBodyLimit::max(ADMIN_BODY_LIMIT));

    // Console read routes: open in NetAI Stack SE (protected by Caddy forward_auth),
    // and protected by session cookie when CASCADE_STANDALONE=true + MD5 login is set.
    let console_read_routes = Router::new()
        .route("/metrics", get(cascade_features::metrics_handler))
        .route("/web/metrics", get(cascade_features::metrics_handler))
        .route("/web/models", get(handlers::list_models))
        .route("/web/api/models", get(handlers::list_models))
        .route("/api/models", get(handlers::list_models))
        .route("/web/api/active-models", get(handlers::active_models))
        .route("/api/active-models", get(handlers::active_models))
        .route("/web/api/health", get(handlers::health_check))
        .route("/api/health", get(handlers::health_check))
        .route("/web/api/dashboard", get(handlers::dashboard_api))
        .route("/api/dashboard", get(handlers::dashboard_api))
        .route("/web/api/overview", get(handlers::overview))
        .route("/api/overview", get(handlers::overview))
        .route("/web/api/settings", get(handlers::get_settings))
        .route("/web/api/providers", get(handlers::list_providers))
        .route("/api/providers", get(handlers::list_providers))
        .route("/web/api/providers/:id", get(handlers::get_provider))
        .route("/api/providers/:id", get(handlers::get_provider))
        .route("/web/api/upstreams", get(handlers::list_upstreams))
        .route("/api/upstreams", get(handlers::list_upstreams))
        .route(
            "/extraction/v1/backends",
            get(handlers::list_extraction_backends),
        )
        .route(
            "/web/api/extraction-backends",
            get(handlers::list_extraction_backends),
        )
        .route(
            "/api/extraction-backends",
            get(handlers::list_extraction_backends),
        )
        .route("/web/api/services", get(crate::services::list))
        .route("/api/services", get(crate::services::list))
        .route("/web/api/services/:id/logs", get(crate::services::logs))
        .route("/api/services/:id/logs", get(crate::services::logs))
        .route("/web/api/notebooks", get(crate::notebooks::status))
        .route("/api/notebooks", get(crate::notebooks::status))
        // Standalone local engine read + Hugging Face GGUF catalog routes.
        .route(
            "/web/api/local-engine/status",
            get(crate::local_runtime::status),
        )
        .route(
            "/api/local-engine/status",
            get(crate::local_runtime::status),
        )
        .route(
            "/web/api/local-engine/catalog",
            get(crate::local_runtime::catalog),
        )
        .route(
            "/api/local-engine/catalog",
            get(crate::local_runtime::catalog),
        )
        .route(
            "/web/api/local-engine/instances",
            get(crate::local_runtime::instances),
        )
        .route(
            "/api/local-engine/instances",
            get(crate::local_runtime::instances),
        )
        .route(
            "/web/api/local-engine/instances/:id/logs",
            get(crate::local_runtime::instance_logs),
        )
        .route(
            "/api/local-engine/instances/:id/logs",
            get(crate::local_runtime::instance_logs),
        )
        .route("/web/api/hf/search", get(crate::local_runtime::hf_search))
        .route("/api/hf/search", get(crate::local_runtime::hf_search))
        .route(
            "/web/api/hf/model/:owner/:repo",
            get(crate::local_runtime::hf_model_detail),
        )
        .route(
            "/api/hf/model/:owner/:repo",
            get(crate::local_runtime::hf_model_detail),
        )
        .route_layer(middleware::from_fn(|req, next| {
            enforce_body_limit(ADMIN_BODY_LIMIT, req, next)
        }))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            handlers::require_standalone_session,
        ))
        .layer(DefaultBodyLimit::max(ADMIN_BODY_LIMIT));

    // Inference / model endpoints: optional client API key enforcement when
    // CASCADE_STANDALONE=true and CASCADE_API_KEY is configured.
    let inference_routes = Router::new()
        .route("/v1/chat/completions", post(handlers::chat_completions))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route(
            "/v1/messages/count_tokens",
            post(crate::anthropic::count_tokens),
        )
        .route("/v1/models", get(handlers::list_models))
        .route("/v1/models/:id", get(handlers::get_model_by_id))
        .route("/models", get(handlers::list_models))
        .route("/model", get(handlers::get_model))
        .route("/v1/audio/speech", post(handlers::tts))
        .route("/v1/audio/transcriptions", post(handlers::stt))
        .route("/v1/realtime", get(crate::realtime::realtime_ws))
        .route("/v1/audio/diarize", post(handlers::stt_diarize))
        .route("/v1/embeddings", post(handlers::embeddings))
        .route("/v1/rerank", post(handlers::rerank))
        .route("/v1/images/generations", post(handlers::image_generation))
        .route("/v1/video/generations", post(handlers::video_generation))
        .route("/v1/rag/extract", post(handlers::rag_extract))
        // Sovereign-governance guard utility endpoints (OC-2E).
        .route(
            "/v1/guard/pii/detect",
            post(crate::guard_handlers::pii_detect),
        )
        .route("/v1/guard/detect", post(crate::guard_handlers::pii_detect))
        .route(
            "/v1/guard/pii/redact",
            post(crate::guard_handlers::pii_redact),
        )
        .route("/v1/guard/redact", post(crate::guard_handlers::pii_redact))
        .route(
            "/v1/guard/classify",
            post(crate::guard_handlers::guard_classify),
        )
        .route(
            "/v1/guard/filter",
            post(crate::guard_handlers::guard_filter),
        )
        // Standalone/stack root aliases for the guard utilities (OC-2E).
        .route("/detect", post(crate::guard_handlers::pii_detect))
        .route("/redact", post(crate::guard_handlers::pii_redact))
        .route("/classify", post(crate::guard_handlers::guard_classify))
        .route("/filter", post(crate::guard_handlers::guard_filter))
        .route(
            "/extraction/v1/chat/completions",
            post(handlers::extraction_completions),
        )
        .route(
            "/web/extraction/v1/chat/completions",
            post(handlers::extraction_completions),
        )
        .route_layer(middleware::from_fn(|req, next| {
            enforce_body_limit(INFERENCE_BODY_LIMIT, req, next)
        }))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            strip_untrusted_billing_headers,
        ))
        .route_layer(middleware::from_fn(csrf_guard))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            handlers::require_standalone_api_key,
        ))
        .layer(DefaultBodyLimit::max(INFERENCE_BODY_LIMIT));

    // Login endpoints: explicit 2 MiB body limit + per-client rate limiter.
    let auth_login_routes = Router::new()
        .route("/web/api/auth/login", post(handlers::auth_login))
        .route("/api/auth/login", post(handlers::auth_login))
        .route_layer(middleware::from_fn(|req, next| {
            enforce_body_limit(LOGIN_BODY_LIMIT, req, next)
        }))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            login_rate_limit,
        ))
        .layer(DefaultBodyLimit::max(LOGIN_BODY_LIMIT));

    // Logout endpoints: CSRF-guarded for cookie-authenticated callers + 64 KiB cap.
    let auth_logout_routes = Router::new()
        .route("/web/api/auth/logout", post(handlers::auth_logout))
        .route("/api/auth/logout", post(handlers::auth_logout))
        .route_layer(middleware::from_fn(|req, next| {
            enforce_body_limit(ADMIN_BODY_LIMIT, req, next)
        }))
        .route_layer(middleware::from_fn(csrf_guard))
        .layer(DefaultBodyLimit::max(ADMIN_BODY_LIMIT));

    // Public auth status, health check, and Web UI shell routes (64 KiB cap).
    let public_routes = Router::new()
        .route("/web/api/auth/status", get(handlers::auth_status))
        .route("/api/auth/status", get(handlers::auth_status))
        .route("/health", get(handlers::health_check))
        .route("/", get(handlers::dashboard))
        .route("/web", get(handlers::dashboard))
        .route("/web/", get(handlers::dashboard))
        .route("/web/test-ping.wav", get(handlers::test_audio_wav))
        .route("/test-ping.wav", get(handlers::test_audio_wav))
        .route("/web/settings", get(handlers::settings_page))
        .route("/web/docs/:name", get(handlers::docs_page))
        .route("/web/docs/:lang/:name", get(handlers::docs_page_localized))
        .route("/settings", get(handlers::settings_redirect))
        .layer(DefaultBodyLimit::max(ADMIN_BODY_LIMIT));

    // Streamable HTTP MCP endpoint (`/mcp`), guarded by the same standalone API key
    // and CSRF checks as the inference routes.
    let mcp_routes = Router::new()
        .nest_service("/mcp", crate::mcp_server::service(state.clone()))
        .route_layer(middleware::from_fn(|req, next| {
            enforce_body_limit(INFERENCE_BODY_LIMIT, req, next)
        }))
        .route_layer(middleware::from_fn(csrf_guard))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            handlers::require_standalone_api_key,
        ));

    Router::new()
        .merge(admin_routes)
        .merge(console_read_routes)
        .merge(inference_routes)
        .merge(mcp_routes)
        .merge(auth_login_routes)
        .merge(auth_logout_routes)
        .merge(public_routes)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            count_endpoint_hit,
        ))
        .with_state(state)
}

fn json_error(status: StatusCode, body: serde_json::Value) -> Response {
    let mut resp = Response::new(axum::body::Body::from(body.to_string()));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

/// Rejects requests whose `Content-Length` exceeds `max_bytes` with `413 Payload Too Large`
/// and caps chunked/un-sized bodies so handlers using `Request<Body>` cannot OOM.
async fn enforce_body_limit(
    max_bytes: usize,
    req: axum::extract::Request,
    next: middleware::Next,
) -> Response {
    if let Some(len) = req
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        if len > max_bytes {
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                serde_json::json!({
                    "error": {
                        "message": format!("Request body exceeds {} byte limit", max_bytes),
                        "type": "payload_too_large",
                        "code": 413
                    }
                }),
            );
        }
    }
    let limited =
        req.map(|body| axum::body::Body::new(Limited::new(body, max_bytes.saturating_add(1024))));
    next.run(limited).await
}

/// Enforces `auth::verify_csrf_origin` on cookie-authenticated state-changing requests
/// and `/v1/realtime` WebSocket handshakes.
async fn csrf_guard(req: axum::extract::Request, next: middleware::Next) -> Response {
    let cookie_authed = auth::AdminSessionStore::extract_cookie(req.headers()).is_some();
    let is_mutating = !matches!(*req.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let is_ws_handshake = req.uri().path() == "/v1/realtime";

    if cookie_authed && (is_mutating || is_ws_handshake) && !auth::verify_csrf_origin(req.headers())
    {
        return json_error(
            StatusCode::FORBIDDEN,
            serde_json::json!({"error": "csrf origin check failed"}),
        );
    }
    next.run(req).await
}

/// Binds the per-client IP rate-limit bucket around `handlers::auth_login`.
async fn login_rate_limit(
    State(state): State<Arc<GatewayState>>,
    req: axum::extract::Request,
    next: middleware::Next,
) -> Response {
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|c| c.0);
    let client_key = auth::extract_client_ip(req.headers(), peer);
    if !state.admin_sessions.check_rate_limit_for(&client_key) {
        return json_error(
            StatusCode::TOO_MANY_REQUESTS,
            serde_json::json!({"error": "Too many failed login attempts, please wait a minute"}),
        );
    }
    auth::scope_login_client(client_key, next.run(req)).await
}

/// Strips caller-spoofed billing/tenant headers in standalone mode or when
/// `KNOWLEDGE_PROXY_SECRET` is configured without a valid `x-knowledge-proxy-secret`.
async fn strip_untrusted_billing_headers(
    State(state): State<Arc<GatewayState>>,
    mut req: axum::extract::Request,
    next: middleware::Next,
) -> Response {
    let trusted = if state.config.standalone {
        false
    } else if let Some(expected) = state
        .config
        .proxy_secret
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        req.headers()
            .get("x-knowledge-proxy-secret")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| auth::ct_eq(v.as_bytes(), expected.as_bytes()))
    } else {
        true
    };

    if !trusted {
        let headers = req.headers_mut();
        headers.remove("x-billing-tenant");
        headers.remove("x-billing-plan");
        headers.remove("x-billing-metered");
        headers.remove("x-knowledge-user-tenant");
    }

    next.run(req).await
}

/// Counts one hit per request on the endpoints listed in
/// `MetricsRegistry::endpoint_path_labels`, for the overview's per-endpoint chart.
async fn count_endpoint_hit(
    State(state): State<Arc<GatewayState>>,
    req: axum::extract::Request,
    next: middleware::Next,
) -> Response {
    if let Some(label) = cascade_features::MetricsRegistry::endpoint_path_label(req.uri().path()) {
        state.metrics.record_request(label);
    }
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cascade_features::MetricsRegistry, config::AppConfig, db::Db};

    async fn spawn_router_with_standalone_key() -> String {
        let mut cfg = AppConfig::from_env();
        cfg.standalone = true;
        cfg.service_api_key = Some("sk-test-123".into());
        let state = Arc::new(GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        ));
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{}", addr)
    }

    #[tokio::test]
    async fn web_without_trailing_slash_serves_dashboard() {
        let base = spawn_router_with_standalone_key().await;
        let client = reqwest::Client::new();
        for path in ["/web", "/web/"] {
            let resp = client.get(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::OK,
                "GET {path} should succeed"
            );
        }
    }

    #[tokio::test]
    async fn extraction_completions_shares_inference_api_key_guard() {
        let base = spawn_router_with_standalone_key().await;
        let client = reqwest::Client::new();
        for path in [
            "/extraction/v1/chat/completions",
            "/web/extraction/v1/chat/completions",
        ] {
            let resp = client
                .post(format!("{base}{path}"))
                .json(&serde_json::json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}]
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                reqwest::StatusCode::UNAUTHORIZED,
                "POST {path} must require API key"
            );
        }
    }
}

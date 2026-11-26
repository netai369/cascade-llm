//! Axum router assembly — shared by the binary and integration tests.

use crate::{access, cascade_features, handlers, state::GatewayState};
use axum::{
    extract::DefaultBodyLimit,
    middleware,
    routing::{delete, get, post, put},
    Router,
};
use std::sync::Arc;

pub fn build_router(state: Arc<GatewayState>) -> Router {
    // Mutating dashboard/pipeline routes: guarded by the admin key as soon as
    // one is configured. `route_layer` runs before body extraction so an
    // unauthenticated request cannot reach the handler at all.
    let admin_routes = Router::new()
        .route(
            "/web/api/settings",
            put(handlers::update_settings),
        )
        .route(
            "/web/api/routing-strategy",
            put(handlers::set_routing_strategy),
        )
        .route(
            "/web/api/providers",
            post(handlers::add_provider),
        )
        .route(
            "/web/api/providers/:id",
            put(handlers::update_provider).delete(handlers::delete_provider),
        )
        .route(
            "/web/api/providers/:id/test",
            post(handlers::test_provider),
        )
        .route(
            "/api/providers",
            post(handlers::add_provider),
        )
        .route(
            "/api/providers/:id",
            put(handlers::update_provider).delete(handlers::delete_provider),
        )
        .route(
            "/api/providers/:id/test",
            post(handlers::test_provider),
        )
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
        // GPU provisioner passthrough (admin-only, allowlisted inside
        // `provisioner::proxy`). Both the /web and the bare /api mount exist so
        // the dashboard's relative fetch works on either mount — Caddy serves
        // the UI from /web* and /api/v1* straight to the gateway.
        //
        // `status` is a *static* route so it wins over the wildcard below; the
        // wildcard exists because a forwarded path has several segments
        // (`inference-nodes/gpu_…/activate`), which a `:param` cannot match.
        // Usage metering summary (see usage.rs). Admin-only: exposes per-tenant
        // consumption, so it sits behind the same require_admin layer.
        .route("/web/api/v1/admin/usage", get(crate::usage::admin_usage))
        .route("/api/v1/admin/usage", get(crate::usage::admin_usage))
        // External access: public URL + endpoint catalog, the stack service
        // key (reveal on demand), and the caller's own metered API keys.
        // Key CRUD is proxied to billing, which owns the key store and scopes
        // it to the forward_auth identity Caddy copied onto this request.
        .route("/web/api/access", get(access::access_info))
        .route("/api/access", get(access::access_info))
        .route(
            "/web/api/access/service-key",
            get(access::reveal_service_key),
        )
        .route(
            "/api/access/service-key",
            get(access::reveal_service_key),
        )
        .route(
            "/web/api/access/keys",
            get(access::list_keys).post(access::create_key),
        )
        .route(
            "/api/access/keys",
            get(access::list_keys).post(access::create_key),
        )
        .route(
            "/web/api/access/keys/:id",
            delete(access::delete_key),
        )
        .route("/api/access/keys/:id", delete(access::delete_key))
        .route("/web/api/provisioner/status", get(crate::provisioner::status))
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
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            handlers::require_admin,
        ));

    // Console read routes: open in NetAI Stack SE (protected by Caddy forward_auth),
    // and protected by session cookie when CASCADE_STANDALONE=true + MD5 login is set.
    let console_read_routes = Router::new()
        .route("/web/models", get(handlers::list_models))
        .route("/web/metrics", get(cascade_features::metrics_handler))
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
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            handlers::require_standalone_session,
        ));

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
        .route(
            "/extraction/v1/chat/completions",
            post(handlers::extraction_completions),
        )
        .route(
            "/web/extraction/v1/chat/completions",
            post(handlers::extraction_completions),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            handlers::require_standalone_api_key,
        ));

    Router::new()
        .merge(admin_routes)
        .merge(console_read_routes)
        .merge(inference_routes)
        .merge(cascade_features::build_router::<Arc<GatewayState>>())
        // Auth endpoints (always reachable so browser console can render/submit login)
        .route("/web/api/auth/status", get(handlers::auth_status))
        .route("/api/auth/status", get(handlers::auth_status))
        .route("/web/api/auth/login", post(handlers::auth_login))
        .route("/api/auth/login", post(handlers::auth_login))
        .route("/web/api/auth/logout", post(handlers::auth_logout))
        .route("/api/auth/logout", post(handlers::auth_logout))
        // Health check (always public for Docker/orchestrator probes)
        .route("/health", get(handlers::health_check))
        // Web UI shell + static fixtures
        .route("/", get(handlers::dashboard))
        .route("/web/", get(handlers::dashboard))
        .route("/web/test-ping.wav", get(handlers::test_audio_wav))
        .route("/test-ping.wav", get(handlers::test_audio_wav))
        .route("/web/settings", get(handlers::settings_page))
        .route("/web/docs/:name", get(handlers::docs_page))
        // Dynamic upstream registry API
        .route("/web/api/upstreams", get(handlers::list_upstreams))
        .route(
            "/web/api/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        .route("/api/upstreams", get(handlers::list_upstreams))
        .route(
            "/api/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        // v1 admin aliases under /web — the dashboard is served at both "/"
        // and "/web/" (Caddy rewrites /cascade/* to /web*), so relative
        // fetch('api/v1/...') must resolve on both mounts.
        .route(
            "/web/api/v1/inference-nodes/:id/activate",
            post(handlers::activate_node),
        )
        .route(
            "/web/api/v1/inference-nodes/:id/deactivate",
            post(handlers::deactivate_node),
        )
        .route("/web/api/v1/admin/upstreams", get(handlers::admin_upstreams))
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
        // `/web/api/v1/upstreams/{role}` is the sibling of the v1 inference-node
        // routes above, and it did not exist: the console's Remove button used it
        // for symmetry, answered 404, and left the node in the pool while the
        // table still showed it. A UI that guesses a path gets a silent no-op,
        // so the admin namespace is complete now.
        .route(
            "/web/api/v1/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        .route(
            "/api/v1/upstreams/:role",
            put(handlers::put_upstream).delete(handlers::delete_upstream),
        )
        .route("/settings", get(handlers::settings_redirect))
        .layer(middleware::from_fn_with_state(state.clone(), count_endpoint_hit))
        .with_state(state)
        .layer(DefaultBodyLimit::disable())
}

/// Counts one hit per request on the endpoints listed in
/// `MetricsRegistry::endpoint_path_labels`, for the overview's per-endpoint chart.
async fn count_endpoint_hit(
    axum::extract::State(state): axum::extract::State<Arc<GatewayState>>,
    req: axum::extract::Request,
    next: middleware::Next,
) -> axum::response::Response {
    if let Some(label) = cascade_features::MetricsRegistry::endpoint_path_label(req.uri().path()) {
        state.metrics.record_request(label);
    }
    next.run(req).await
}

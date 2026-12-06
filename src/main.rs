use std::sync::Arc;

use cascade_llm::{cascade_features, config, db, handlers, notebooks, registry, router, services, state::GatewayState, usage};
use tokio::net::TcpListener;
use tracing::{info, warn};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

fn main() {
    // Load `.env` while the process is strictly single-threaded so `set_var`
    // cannot race with Tokio worker threads reading `environ`.
    let dotenv_loaded = config::load_dotenv();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to build Tokio runtime");

    runtime.block_on(async_main(dotenv_loaded));
}

async fn probe_large_model_multimodal(capability_url: &str) -> Option<bool> {
    let url = capability_url.trim_end_matches('/');
    let client = reqwest::Client::new();
    match tokio::time::timeout(
        std::time::Duration::from_secs(5),
        client.get(url).send(),
    )
    .await
    {
        Ok(Ok(resp)) => {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if status.is_success() {
                let is_mm = body.trim() == "multimodal";
                if is_mm {
                    info!("Auto-detected: large model supports multimodal via capability signal");
                } else {
                    info!(
                        "Auto-detected: large model is text-only (capability endpoint returned: {})",
                        body.trim()
                    );
                }
                Some(is_mm)
            } else {
                warn!("Multimodal capability endpoint returned HTTP {}: {}", status, body.trim());
                None
            }
        }
        Ok(Err(e)) => {
            warn!(
                "Failed to fetch multimodal capability endpoint (main inference server not ready?): {}",
                e
            );
            None
        }
        Err(_) => {
            warn!("Multimodal capability probe timed out");
            None
        }
    }
}

async fn async_main(dotenv_loaded: Option<(String, usize)>) {
    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::new(
            std::env::var("RUST_LOG")
                .unwrap_or_else(|_| "info".to_string()),
        ))
        .with(tracing_subscriber::fmt::layer())
        .init();

    info!("cascade-llm v{}", env!("CARGO_PKG_VERSION"));
    if let Some((path, count)) = dotenv_loaded {
        info!("Loaded {} variable(s) from {}", count, path);
    }

    let mut app_config = config::AppConfig::from_env();
    // Saved TTS/STT URL overrides (console "Chat upstream overrides" era),
    // migrated into registry nodes below.
    let mut saved_tts_url: Option<String> = None;
    let mut saved_stt_url: Option<String> = None;

    let large_model_multimodal = match std::env::var("LARGE_MODEL_MULTIMODAL") {
        Ok(v) if !v.trim().is_empty() => v.trim().eq_ignore_ascii_case("true"),
        _ if app_config.standalone && !app_config.multimodal_url_explicit => {
            info!("Standalone mode: defaulting LARGE_MODEL_MULTIMODAL=true");
            true
        }
        _ => {
            info!("LARGE_MODEL_MULTIMODAL not set, auto-detecting...");
            // Retry a few times: at boot the inference container may not be
            // listening yet. Transport errors / ECONNREFUSED must NOT be read
            // as "text-only" (default true if unreachable after retries).
            let mut probe = None;
            for attempt in 1..=3 {
                if let Some(detected) = probe_large_model_multimodal(&app_config.multimodal_capability_url).await {
                    probe = Some(detected);
                    break;
                }
                warn!("Multimodal capability probe attempt {} unreachable/not ready (retrying)", attempt);
                if attempt < 3 {
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                }
            }
            probe.unwrap_or_else(|| {
                warn!("Multimodal capability probe unreachable after 3 attempts, defaulting to true");
                true
            })
        }
    };
    app_config.large_model_multimodal = large_model_multimodal;

    let metrics = Arc::new(cascade_features::MetricsRegistry::init());

    // Persisted settings/providers survive restarts (file DB; falls back to memory).
    let db_path = std::env::var("CASCADE_DB")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if std::path::Path::new("/data").is_dir() {
                "/data/cascade.db".to_string()
            } else if app_config.standalone {
                "./cascade.db".to_string()
            } else {
                "/data/cascade.db".to_string()
            }
        });
    let db = match db::Db::new(&db_path) {
        Ok(d) => Arc::new(d),
        Err(e) => {
            warn!("Cannot open {} ({}), using in-memory DB", db_path, e);
            Arc::new(db::Db::new_in_memory().expect("Failed to init database"))
        }
    };

    // Restore saved settings BEFORE the state is built so thresholds/defaults
    // apply from the first request on.
    if let Ok(Some(raw)) = db.load_config("settings") {
        match serde_json::from_str::<cascade_llm::types::Settings>(&raw) {
            Ok(saved) => {
                info!("Restoring persisted settings from {}", db_path);
                app_config.router_threshold = saved.routing.router_threshold;
                app_config.confidence_threshold = saved.routing.confidence_threshold;
                app_config.route_tools_to_large = saved.routing.route_tools_to_large;
                app_config.default_route = saved.routing.default_route.clone();
                // Only override the env default when the field was actually
                // persisted — see the `Option` note on RoutingSettings::hybrid_auto.
                if let Some(v) = saved.routing.hybrid_auto { app_config.hybrid_auto = v; }
                if let Some(n) = saved.routing.hybrid_aux_max_chars { app_config.hybrid_aux_max_chars = n; }
                app_config.marker_mode = saved.routing.marker_mode.clone();
                if let Some(u) = &saved.audio.tts_url {
                    app_config.tts_url = migrate_tts_url(u);
                    saved_tts_url = Some(app_config.tts_url.clone());
                }
                if let Some(u) = &saved.audio.stt_url {
                    app_config.stt_url = u.clone();
                    saved_stt_url = Some(u.clone());
                }
            }
            Err(e) => warn!("Persisted settings unreadable: {}", e),
        }
    }

    let routing_strategy = app_config.routing_strategy;
    let upstream_seeds = app_config.take_upstream_seeds();
    let mut state = GatewayState::new(app_config, metrics, db.clone());
    state.usage = usage::spawn_worker(db.clone(), state.http_client.clone());
    let state = Arc::new(state);

    state.registry.write().await.set_strategy(routing_strategy);
    for seed in upstream_seeds {
        match registry::canonical_role(&seed.role) {
            Some(role) => {
                state.registry.write().await.upsert(role, seed.node);
            }
            None => warn!("Config seed: unknown role '{}', skipping", seed.role),
        }
    }

    // Restore operator-registered local/cloud upstreams from SQLite. Health
    // observations intentionally start fresh and are repopulated by the
    // background prober; endpoint identity and active/inactive state persist.
    match db.load_upstreams() {
        Ok(saved) => {
            for (role, request) in saved {
                if let Some(role) = registry::canonical_role(&role) {
                    state.registry.write().await.upsert(role, request);
                }
            }
            if !state.registry.read().await.nodes().is_empty() {
                info!("Restored persisted dynamic upstreams");
            }
        }
        Err(e) => warn!("Cannot restore persisted upstreams: {}", e),
    }

    restore_routing_strategy(&state).await;
    services::restore(&state).await;
    notebooks::restore(&state).await;

    // Saved TTS/STT URLs become `manual-speech` / `manual-transcription` nodes.
    // Idempotent (fixed node ids); the static TTS_URL / STT_URL stay the fallback.
    {
        let mut registry = state.registry.write().await;
        let migrated = registry::migrate_audio_overrides(
            &mut registry,
            saved_tts_url.as_deref(),
            saved_stt_url.as_deref(),
            // The migrated node is an upstream, so it needs the service key the
            // static URL would have carried (`audio.rs::select_audio_upstream`).
            state.config.tts_api_key.clone(),
            state.config.stt_api_key.clone(),
        );
        if migrated > 0 {
            info!("Migrated {} saved TTS/STT URL override(s) into registry nodes", migrated);
        }
    }

    // Providers saved earlier re-enter the runtime registry here.
    match db.load_providers() {
        Ok(list) if !list.is_empty() => {
            state.runtime.write().await.providers = list.clone();
            for provider in list {
                // Same reconciliation as the create/edit paths, so a provider
                // the operator *disabled* stays out of the pool across a restart.
                // Registering unconditionally here resurrected disabled
                // providers — the setting read as persisted and silently stopped
                // applying on the next deploy.
                handlers::sync_provider_node(&state, &provider).await;
            }
            info!("Restored persisted providers");
        }
        _ => {}
    }

    // Background health prober: periodically probes all registered upstreams,
    // demotes failing nodes and recovers healthy ones (zero-downtime swaps).
    registry::spawn_health_prober(state.clone());

    if state.config.standalone {
        info!(
            "Standalone mode enabled (md5_login={}, admin_user={}, admin_key={}, api_key_guard={})",
            state.config.admin_password_md5.is_some(),
            state.config.admin_user,
            state.config.admin_key.is_some(),
            state.config.service_api_key.is_some(),
        );
        if state.config.admin_password_md5.is_none() && state.config.admin_key.is_none() {
            warn!(
                "Standalone mode without CASCADE_ADMIN_PASSWORD_MD5 or CASCADE_ADMIN_KEY — \
                 admin API endpoints are disabled until configured in .env"
            );
        }
    }

    let bind_addr = format!("{}:{}", state.config.listen_host, state.config.listen_port);
    let shutdown_state = state.clone();
    let app = router::build_router(state);

    let listener = TcpListener::bind(&bind_addr)
        .await
        .unwrap_or_else(|e| panic!("Failed to bind {}: {}", bind_addr, e));
    let local_addr = listener.local_addr().unwrap();
    info!("Cascade LLM Gateway listening on {}", local_addr);
    info!("Web UI: http://{}/web/", local_addr);
    info!(
        "Features: Dynamic Upstream Registry, Health Prober, Multi-Modal Routing, RAG Workers, Prometheus, Web Dashboard"
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(shutdown_state))
        .await
        .unwrap();
}

async fn shutdown_signal(state: Arc<GatewayState>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutting down managed local inference processes...");
    state.local_runtime.shutdown_all(&state).await;
    state.services.shutdown_all(&state).await;
    state.notebooks.shutdown_all(&state).await;
}

fn migrate_tts_url(url: &str) -> String {
    url.replace("http://supertonic-tts:8800", "http://speech-tts:8800")
}

async fn restore_routing_strategy(state: &GatewayState) {
    match state.db.load_config("routing_strategy") {
        Ok(Some(raw)) => match registry::RoutingStrategy::parse(&raw) {
            Some(strategy) => {
                state.registry.write().await.set_strategy(strategy);
                info!("Restored persisted routing strategy: {}", strategy);
            }
            None => warn!(
                "Persisted routing_strategy '{}' is invalid, keeping configured strategy",
                raw
            ),
        },
        Ok(None) => {}
        Err(e) => warn!("Cannot restore persisted routing_strategy: {}", e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn restore_routing_strategy_applies_persisted_value_and_ignores_invalid() {
        let db = Arc::new(db::Db::new_in_memory().unwrap());
        db.save_config("routing_strategy", "least_latency").unwrap();

        let state = GatewayState::new(
            config::AppConfig::from_env(),
            Arc::new(cascade_features::MetricsRegistry::init()),
            db.clone(),
        );
        assert_eq!(
            state.registry.read().await.strategy(),
            registry::RoutingStrategy::RoundRobin
        );

        restore_routing_strategy(&state).await;
        assert_eq!(
            state.registry.read().await.strategy(),
            registry::RoutingStrategy::LeastLatency
        );

        db.save_config("routing_strategy", "not_a_strategy").unwrap();
        restore_routing_strategy(&state).await;
        assert_eq!(
            state.registry.read().await.strategy(),
            registry::RoutingStrategy::LeastLatency
        );
    }
}

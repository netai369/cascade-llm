use std::sync::Arc;

use cascade_llm::{cascade_features, config, db, handlers, registry, router, state::{self, GatewayState}, usage};
use tokio::net::TcpListener;
use tracing::{info, warn};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() {
    let dotenv_loaded = config::load_dotenv();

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
        Ok(v) => v.eq_ignore_ascii_case("true"),
        Err(_) if app_config.standalone && !app_config.multimodal_url_explicit => {
            info!("Standalone mode: defaulting LARGE_MODEL_MULTIMODAL=true");
            true
        }
        Err(_) => {
            info!("LARGE_MODEL_MULTIMODAL not set, auto-detecting...");
            // Retry a few times: at boot the llama.cpp container may not be
            // listening yet. Transport errors must NOT be read as "text-only".
            let mut probe = false;
            for attempt in 1..=3 {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    state::fetch_large_model_multimodal_async(&app_config.multimodal_capability_url),
                )
                .await
                {
                    Ok(true) => { probe = true; break; }
                    Ok(false) => {
                        warn!("Multimodal capability probe attempt {} returned false (retrying)", attempt);
                        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    }
                    Err(_) => {
                        warn!("Multimodal capability probe timeout (attempt {}), defaulting to true", attempt);
                        probe = true;
                        break;
                    }
                }
            }
            probe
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
    axum::serve(listener, app).await.unwrap();
}

fn migrate_tts_url(url: &str) -> String {
    url.replace("http://supertonic-tts:8800", "http://speech-tts:8800")
}

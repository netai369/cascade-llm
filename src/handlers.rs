use crate::registry::{RegisterUpstreamRequest, UpstreamNode};
use crate::state::GatewayState;
use crate::types::*;
use axum::{
    body::Body,
    extract::{Path, Request, State},
    http::{HeaderValue, StatusCode},
    response::Response,
    Json,
};
use http_body_util::BodyExt;
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

fn json_response(body: serde_json::Value, status: StatusCode) -> Response {
    let body_str = body.to_string();
    let mut resp = Response::new(Body::from(body_str));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static("application/json"));
    resp
}

fn redact_provider(mut provider: ProviderConfig) -> ProviderConfig {
    provider.api_key = None;
    provider
}

pub async fn chat_completions(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    let headers = req.headers().clone();
    let origin = headers
        .get("x-request-origin")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("unknown");
    state.metrics.record_request_origin(origin);
    let body_bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return json_response(
                serde_json::json!({
                    "error": {
                        "message": "Invalid request body",
                        "type": "cascade_proxy_error",
                        "param": serde_json::Value::Null,
                        "code": 400
                    }
                }),
                StatusCode::BAD_REQUEST,
            );
        }
    };

    let json: ChatCompletionRequest = match serde_json::from_slice(&body_bytes) {
        Ok(j) => j,
        Err(e) => {
            // Name the parse failure. The message used to be a flat "Invalid
            // JSON" for *every* deserialization problem, so the single most
            // common cause — omitting `model`, which this struct requires —
            // read as a client bug with no way to tell.
            return json_response(
                serde_json::json!({
                    "error": {
                        "message": format!("Invalid request body: {}", e),
                        "type": "cascade_proxy_error",
                        "param": serde_json::Value::Null,
                        "code": 400
                    }
                }),
                StatusCode::BAD_REQUEST,
            );
        }
    };

    let is_streaming = json.stream.unwrap_or(false);

    let permit = match state.tenant_limiter.acquire(&headers).await {
        Ok(permit) => permit,
        Err(rej) => return crate::tenant_limit::rejection_response(rej),
    };

    // ★ Audio bridge: the models behind this gateway are text-only, so an
    // `input_audio` part cannot reach them. Transcribe it with the stack's
    // own STT service FIRST and hand the model the transcript as text. Without
    // this the main model rejects the request with "This servable supports
    // only text input" and the aux model silently drops the clip and claims
    // it cannot hear. Runs before routing (and after tenant fair-share
    // acquisition), so throttled tenants cannot flood STT and the payload is
    // text-only afterwards.
    let mut headers = headers;
    let origin = headers
        .get("x-request-origin")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("unknown")
        .to_string();
    let tier = headers
        .get("x-tier")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("standard")
        .to_string();
    let direct_audio = headers
        .get("x-cascade-direct-audio")
        .and_then(|v| v.to_str().ok())
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
        || headers
            .get("x-cascade-route")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.eq_ignore_ascii_case("auxiliary-audio"))
            .unwrap_or(false);

    let mut json = json;
    if direct_audio {
        if !headers.contains_key("x-cascade-route")
            || headers
                .get("x-cascade-route")
                .and_then(|v| v.to_str().ok())
                .map(|v| v.eq_ignore_ascii_case("auxiliary-audio"))
                .unwrap_or(false)
        {
            if let Ok(v) = axum::http::HeaderValue::from_str("auxiliary-server") {
                headers.insert("x-cascade-route", v);
            }
        }
    } else {
        crate::audio_bridge::audio_parts_to_text_with_state(&state, &mut json).await;
    }

    match state
        .route_request_with_fallback(json, is_streaming, &tier, &headers, &origin)
        .await
    {
        Ok((hdrs, res_body)) => {
            let res_body = crate::tenant_limit::guard_response_body(res_body, permit);
            let mut response = Response::new(res_body);
            *response.headers_mut() = hdrs;
            response
        }
        Err(e) => {
            let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_GATEWAY);
            if let Some(code) = &e.code {
                return json_response(
                    serde_json::json!({
                        "error": {
                            "message": e.context,
                            "type": code,
                            "code": code,
                            "skip_retry": e.skip_retry,
                            "guard": e.guard_meta,
                        }
                    }),
                    status,
                );
            }
            let (err_type, details) = if e.unreachable {
                (
                    "cascade_backend_unavailable".to_string(),
                    format!("{} is unreachable: {}", e.backend, e.context),
                )
            } else {
                (
                    "cascade_backend_error".to_string(),
                    format!("{}: {}", e.backend, e.context),
                )
            };
            json_response(
                serde_json::json!({
                    "error": {
                        "message": details,
                        "type": err_type,
                        "backend": e.backend,
                        "service_action": e.service_action,
                        "param": serde_json::Value::Null,
                        "code": serde_json::Value::Number(status.as_u16().into())
                    }
                }),
                status,
            )
        }
    }
}

#[derive(Clone)]
enum ModelProbeAuth {
    None,
    Bearer(String),
    Anthropic(String),
    Gemini(String),
}

impl ModelProbeAuth {
    fn from_bearer(token: Option<&str>) -> Self {
        match token.map(str::trim).filter(|t| !t.is_empty()) {
            Some(t) => Self::Bearer(t.to_string()),
            None => Self::None,
        }
    }

    fn apply(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self {
            Self::None => req,
            Self::Bearer(t) => req.bearer_auth(t),
            Self::Anthropic(t) => {
                let req = req.header("anthropic-version", "2023-06-01");
                if t.is_empty() {
                    req
                } else {
                    req.header("x-api-key", t)
                }
            }
            Self::Gemini(t) => {
                if t.is_empty() {
                    req
                } else {
                    req.header("x-goog-api-key", t)
                }
            }
        }
    }
}

#[derive(Clone)]
struct ModelProbeCandidate {
    url: String,
    auth: ModelProbeAuth,
}

#[derive(Clone)]
struct ModelProbeSpec {
    role: &'static str,
    discovered_via: String,
    candidates: Vec<ModelProbeCandidate>,
}

fn static_models_base(url: &str, suffixes: &[&str]) -> String {
    let mut b = url.trim().trim_end_matches('/').to_string();
    for suffix in suffixes {
        if b.len() >= suffix.len() && b[b.len() - suffix.len()..].eq_ignore_ascii_case(suffix) {
            b.truncate(b.len() - suffix.len());
            b = b.trim_end_matches('/').to_string();
            break;
        }
    }
    b
}

fn registry_role_to_cap_role(role: &str) -> &'static str {
    match role {
        "main" => "Main",
        "auxiliary" => "Auxiliary",
        "ocr" => "OCR",
        "image" => "Image",
        "embeddings" => "Embeddings",
        "rerank" => "Rerank",
        "speech" => "Speech",
        "transcription" => "Transcription",
        _ => "Main",
    }
}

fn parse_models_payload(val: &serde_json::Value, model_type: &str) -> Vec<serde_json::Value> {
    let mut models: Vec<serde_json::Value> = val
        .get("data")
        .and_then(|d| d.as_array())
        .cloned()
        .unwrap_or_default();
    if models.is_empty() {
        if let Some(arr) = val.get("models").and_then(|m| m.as_array()) {
            models = arr
                .iter()
                .filter_map(|item| {
                    let id = item
                        .get("id")
                        .or_else(|| item.get("name"))
                        .or_else(|| item.get("model"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.strip_prefix("models/").unwrap_or(s))?;
                    Some(serde_json::json!({
                        "id": id,
                        "object": "model",
                        "owned_by": "upstream",
                    }))
                })
                .collect();
        }
    }
    for m in &mut models {
        if let Some(obj) = m.as_object_mut() {
            obj.insert(
                "model_type".to_string(),
                serde_json::Value::String(model_type.to_string()),
            );
        }
    }
    models
}

async fn fetch_models_spec(
    client: &reqwest::Client,
    spec: ModelProbeSpec,
) -> (ModelProbeSpec, Vec<serde_json::Value>) {
    let timeout = Duration::from_secs(3);
    let mut models = Vec::new();
    for cand in &spec.candidates {
        let req = cand.auth.apply(client.get(&cand.url).timeout(timeout));
        match tokio::time::timeout(timeout, req.send()).await {
            Ok(Ok(resp)) if resp.status().is_success() => {
                match resp.json::<serde_json::Value>().await {
                    Ok(val) => {
                        models = parse_models_payload(&val, spec.role);
                        if !models.is_empty() {
                            break;
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Failed to parse models from {}: {}", cand.url, e);
                    }
                }
            }
            Ok(Ok(resp)) => {
                tracing::warn!(
                    "Models fetch from {} returned HTTP {}",
                    cand.url,
                    resp.status()
                );
            }
            Ok(Err(e)) => {
                tracing::warn!("Failed to connect to {}: {}", cand.url, e);
            }
            Err(_) => {
                tracing::warn!("Timed out fetching models from {}", cand.url);
            }
        }
    }
    (spec, models)
}

fn provider_model_probe_candidates(p: &ProviderConfig) -> (String, Vec<ModelProbeCandidate>) {
    let probe_base = resolve_provider_url(&p.base_url);
    let probe_lower = probe_base.to_ascii_lowercase();
    let key = p
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty());
    let bearer = ModelProbeAuth::from_bearer(key);

    let is_anthropic =
        p.provider_type == ProviderType::Anthropic || probe_lower.contains("api.anthropic.com");
    let is_gemini = p.provider_type == ProviderType::Gemini
        || probe_lower.contains("generativelanguage.googleapis.com");

    let mut candidates = Vec::new();
    if is_anthropic {
        candidates.push(ModelProbeCandidate {
            url: anthropic_models_url(&probe_base),
            auth: ModelProbeAuth::Anthropic(key.unwrap_or("").to_string()),
        });
    } else if is_gemini {
        let g_auth = ModelProbeAuth::Gemini(key.unwrap_or("").to_string());
        if probe_lower.ends_with("/openai") {
            candidates.push(ModelProbeCandidate {
                url: format!("{}/models", probe_base),
                auth: bearer,
            });
        } else if probe_lower.ends_with("/v1beta") || probe_lower.ends_with("/v1") {
            candidates.push(ModelProbeCandidate {
                url: format!("{}/openai/models", probe_base),
                auth: bearer,
            });
            candidates.push(ModelProbeCandidate {
                url: format!("{}/models", probe_base),
                auth: g_auth,
            });
        } else {
            candidates.push(ModelProbeCandidate {
                url: format!("{}/v1beta/openai/models", probe_base),
                auth: bearer,
            });
            candidates.push(ModelProbeCandidate {
                url: format!("{}/v1beta/models", probe_base),
                auth: g_auth,
            });
        }
    } else if probe_lower.ends_with("/v1") || probe_lower.ends_with("/openai") {
        candidates.push(ModelProbeCandidate {
            url: format!("{}/models", probe_base),
            auth: bearer,
        });
    } else {
        candidates.push(ModelProbeCandidate {
            url: format!("{}/v1/models", probe_base),
            auth: bearer.clone(),
        });
        candidates.push(ModelProbeCandidate {
            url: format!("{}/models", probe_base),
            auth: bearer.clone(),
        });
        if p.provider_type == ProviderType::Ollama {
            candidates.push(ModelProbeCandidate {
                url: format!("{}/api/tags", probe_base),
                auth: bearer,
            });
        }
    }
    (probe_base, candidates)
}

fn openai_base_candidates(base: &str, auth: ModelProbeAuth) -> Vec<ModelProbeCandidate> {
    vec![
        ModelProbeCandidate {
            url: format!("{}/v1/models", base),
            auth: auth.clone(),
        },
        ModelProbeCandidate {
            url: format!("{}/models", base),
            auth,
        },
    ]
}

fn model_is_denied(policy: &CapabilityPolicy, id: &str) -> bool {
    policy.deny.iter().any(|d| d.eq_ignore_ascii_case(id))
}

async fn collect_discovered_models(state: &Arc<GatewayState>) -> Vec<serde_json::Value> {
    let policy = state.config.capability_policy();
    let active_nodes: Vec<UpstreamNode> = {
        let registry = state.registry.read().await;
        registry
            .nodes()
            .into_iter()
            .filter(|n| n.active)
            .cloned()
            .collect()
    };
    let enabled_providers: Vec<ProviderConfig> = {
        let rt = state.runtime.read().await;
        rt.providers.iter().filter(|p| p.enabled).cloned().collect()
    };

    let large_base = static_models_base(
        &state.config.large_text_url,
        &["/v1/chat/completions", "/chat/completions", "/v1"],
    );
    let small_base = static_models_base(
        &state.config.small_mllm_url,
        &["/v1/chat/completions", "/chat/completions", "/v1"],
    );
    let ocr_base = static_models_base(
        &state.config.ocr_server_url,
        &["/v1/chat/completions", "/chat/completions", "/v1"],
    );
    let tts_base = static_models_base(&state.config.tts_url, &["/v1/audio", "/audio"]);
    let stt_base = static_models_base(&state.config.stt_url, &["/v1/audio", "/audio"]);
    let emb_base = static_models_base(
        &state.config.embeddings_url,
        &["/v1/embeddings", "/embeddings", "/v1"],
    );
    let rerank_base =
        static_models_base(&state.config.rerank_url, &["/v1/rerank", "/rerank", "/v1"]);

    // Build all probe targets first so registry nodes, providers, embeddings,
    // rerank, and static upstreams execute in parallel via `join_all`.
    let mut node_specs: Vec<(Option<String>, ModelProbeSpec)> = Vec::new();
    let mut node_static_only: Vec<(String, &'static str, String)> = Vec::new();
    for node in &active_nodes {
        let has_provider_record = node.id.starts_with("provider-")
            && enabled_providers
                .iter()
                .any(|p| format!("provider-{}", p.id) == node.id);
        if has_provider_record {
            continue;
        }
        let cap_role = registry_role_to_cap_role(&node.role);
        let origin = crate::registry::origin_of(&node.endpoint_url);
        if node.provider.as_deref() == Some("pollinations") {
            if let Some(m) = node.model.as_deref().filter(|m| !m.trim().is_empty()) {
                node_static_only.push((m.to_string(), cap_role, origin));
            }
            continue;
        }
        let candidates = if node.provider.as_deref() == Some("anthropic") {
            vec![ModelProbeCandidate {
                url: anthropic_models_url(&origin),
                auth: ModelProbeAuth::Anthropic(
                    node.bearer_token
                        .as_deref()
                        .unwrap_or("")
                        .trim()
                        .to_string(),
                ),
            }]
        } else {
            openai_base_candidates(
                &origin,
                ModelProbeAuth::from_bearer(node.bearer_token.as_deref()),
            )
        };
        node_specs.push((
            node.model.clone().filter(|m| !m.trim().is_empty()),
            ModelProbeSpec {
                role: cap_role,
                discovered_via: origin,
                candidates,
            },
        ));
    }

    let mut provider_specs: Vec<(Vec<String>, ModelProbeSpec)> = Vec::new();
    for p in &enabled_providers {
        let cap_role = p
            .use_as
            .as_deref()
            .and_then(crate::registry::canonical_role)
            .map(registry_role_to_cap_role)
            .unwrap_or("Main");
        let (probe_base, candidates) = provider_model_probe_candidates(p);
        provider_specs.push((
            p.models.clone(),
            ModelProbeSpec {
                role: cap_role,
                discovered_via: probe_base,
                candidates,
            },
        ));
    }

    let mut static_specs: Vec<ModelProbeSpec> = Vec::new();
    let llama_auth = ModelProbeAuth::from_bearer(state.config.llama_api_key.as_deref());
    static_specs.push(ModelProbeSpec {
        role: "Main",
        discovered_via: large_base.clone(),
        candidates: openai_base_candidates(&large_base, llama_auth.clone()),
    });
    static_specs.push(ModelProbeSpec {
        role: "Auxiliary",
        discovered_via: small_base.clone(),
        candidates: openai_base_candidates(&small_base, llama_auth.clone()),
    });
    if state.config.ocr_discovery_enabled {
        static_specs.push(ModelProbeSpec {
            role: "OCR",
            discovered_via: ocr_base.clone(),
            candidates: openai_base_candidates(&ocr_base, llama_auth),
        });
    }
    static_specs.push(ModelProbeSpec {
        role: "Speech",
        discovered_via: tts_base.clone(),
        candidates: openai_base_candidates(
            &tts_base,
            ModelProbeAuth::from_bearer(state.config.tts_api_key.as_deref()),
        ),
    });
    static_specs.push(ModelProbeSpec {
        role: "Transcription",
        discovered_via: stt_base.clone(),
        candidates: openai_base_candidates(
            &stt_base,
            ModelProbeAuth::from_bearer(state.config.stt_api_key.as_deref()),
        ),
    });
    static_specs.push(ModelProbeSpec {
        role: "Embeddings",
        discovered_via: emb_base.clone(),
        candidates: openai_base_candidates(
            &emb_base,
            ModelProbeAuth::from_bearer(state.config.embeddings_api_key.as_deref()),
        ),
    });
    if rerank_base != emb_base || state.config.rerank_api_key != state.config.embeddings_api_key {
        static_specs.push(ModelProbeSpec {
            role: "Rerank",
            discovered_via: rerank_base.clone(),
            candidates: openai_base_candidates(
                &rerank_base,
                ModelProbeAuth::from_bearer(state.config.rerank_api_key.as_deref()),
            ),
        });
    }

    let node_count = node_specs.len();
    let provider_count = provider_specs.len();
    let mut all_specs: Vec<ModelProbeSpec> =
        Vec::with_capacity(node_count + provider_count + static_specs.len());
    all_specs.extend(node_specs.iter().map(|(_, s)| s.clone()));
    all_specs.extend(provider_specs.iter().map(|(_, s)| s.clone()));
    all_specs.extend(static_specs);

    let results = futures_util::future::join_all(
        all_specs
            .into_iter()
            .map(|spec| fetch_models_spec(&state.http_client, spec)),
    )
    .await;

    // Unified model identity leads the list.
    let hybrid_id = state.config.cascade_model_name.clone();
    let hybrid = build_model_info(&hybrid_id);
    let mut all_models = vec![serde_json::to_value(hybrid)
        .map(|mut m| {
            if let Some(obj) = m.as_object_mut() {
                obj.insert("advertised_identity".into(), serde_json::json!(true));
            }
            apply_model_capabilities(&mut m, &hybrid_id, "Main", &policy);
            m
        })
        .unwrap_or_default()];

    let mut seen: std::collections::HashSet<String> = all_models
        .iter()
        .filter_map(|m| m.get("id").and_then(|v| v.as_str()).map(str::to_string))
        .collect();

    let append = |models: Vec<serde_json::Value>,
                  origin: &str,
                  role: &str,
                  seen: &mut std::collections::HashSet<String>,
                  out: &mut Vec<serde_json::Value>| {
        for mut m in models {
            if let Some(obj) = m.as_object_mut() {
                obj.insert("discovered_via".into(), serde_json::json!(origin));
            }
            let id = m
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            if id.is_empty() || !seen.insert(id.clone()) {
                continue;
            }
            apply_model_capabilities(&mut m, &id, role, &policy);
            out.push(m);
        }
    };

    let push_static = |id: &str,
                       role: &str,
                       origin: &str,
                       seen: &mut std::collections::HashSet<String>,
                       out: &mut Vec<serde_json::Value>| {
        if id.is_empty() || !seen.insert(id.to_string()) {
            return;
        }
        let mut m = serde_json::to_value(build_model_info(id)).unwrap_or_default();
        if let Some(obj) = m.as_object_mut() {
            obj.insert("discovered_via".into(), serde_json::json!(origin));
        }
        apply_model_capabilities(&mut m, id, role, &policy);
        out.push(m);
    };

    let mut iter = results.into_iter();
    for (configured_model, _) in &node_specs {
        if let Some((spec, models)) = iter.next() {
            append(
                models,
                &spec.discovered_via,
                spec.role,
                &mut seen,
                &mut all_models,
            );
            if let Some(m) = configured_model {
                push_static(
                    m,
                    spec.role,
                    &spec.discovered_via,
                    &mut seen,
                    &mut all_models,
                );
            }
        }
    }
    for (id, role, origin) in node_static_only {
        push_static(&id, role, &origin, &mut seen, &mut all_models);
    }

    for (configured_models, _) in &provider_specs {
        if let Some((spec, models)) = iter.next() {
            append(
                models,
                &spec.discovered_via,
                spec.role,
                &mut seen,
                &mut all_models,
            );
            for m in configured_models {
                push_static(
                    m,
                    spec.role,
                    &spec.discovered_via,
                    &mut seen,
                    &mut all_models,
                );
            }
        }
    }

    let mut ocr_found = false;
    let mut tts_found = false;
    let mut stt_found = false;
    for (spec, models) in iter {
        let non_empty = !models.is_empty();
        match spec.role {
            "OCR" => ocr_found |= non_empty,
            "Speech" => tts_found |= non_empty,
            "Transcription" => stt_found |= non_empty,
            _ => {}
        }
        append(
            models,
            &spec.discovered_via,
            spec.role,
            &mut seen,
            &mut all_models,
        );
    }

    // In NetAI Stack SE (`!standalone`), keep advertising configured static
    // service fallback IDs even if those services are temporarily unreachable.
    // In `standalone` mode, never invent hardcoded NetAI fallback names when
    // nothing is configured/reachable.
    if !state.config.standalone {
        if !ocr_found {
            let ocr_origin = if state.config.ocr_discovery_enabled {
                ocr_base.as_str()
            } else {
                "configured (OCR_MODEL_NAME)"
            };
            push_static(
                &state.config.ocr_model_name,
                "OCR",
                ocr_origin,
                &mut seen,
                &mut all_models,
            );
        }
        if !tts_found {
            push_static(
                &state.config.tts_model_name,
                "Speech",
                &tts_base,
                &mut seen,
                &mut all_models,
            );
        }
        if !stt_found {
            push_static(
                &state.config.stt_model_name,
                "Transcription",
                &stt_base,
                &mut seen,
                &mut all_models,
            );
        }
        push_static(
            &state.config.image_model_name,
            "Image",
            &state.config.image_generation_url,
            &mut seen,
            &mut all_models,
        );
    }

    if !policy.deny.is_empty() {
        all_models.retain(|m| {
            m.get("id")
                .and_then(|v| v.as_str())
                .map(|id| !model_is_denied(&policy, id))
                .unwrap_or(true)
        });
    }

    all_models
}

/// Model-list shape for Anthropic clients (Claude Code uses this to populate
/// its `/model` picker when `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`).
///
/// Two things are deliberate:
///   * only ids beginning with `claude`/`anthropic` survive Claude Code's
///     discovery filter — the gateway's real ids (`netai-hybrid`, `netai-aux`)
///     are silently dropped, which is what "0 Modelle gefunden" looked like;
///   * the ids are pure aliases. `anthropic::messages` already replaces the
///     requested model with the gateway identity, so any of them works without
///     touching the upstream model name.
fn anthropic_model_page(state: &GatewayState) -> serde_json::Value {
    let now = chrono::Utc::now().to_rfc3339();
    let entries = [
        ("claude-netai-hybrid", "NetAI Hybrid (gateway identity)"),
        ("claude-netai-main", "NetAI Main (chat and tools)"),
        ("claude-netai-aux", "NetAI Auxiliary (fast)"),
    ];
    let data: Vec<serde_json::Value> = entries
        .iter()
        .map(|(id, label)| {
            serde_json::json!({
                "type": "model",
                "id": id,
                "display_name": label,
                "created_at": now,
                // OpenAI clients ignore these; keeping them makes one payload
                // valid for both dialects.
                "object": "model",
                "created": 1740000000,
                "owned_by": "netai-stack",
                "description": format!("Alias for the gateway model `{}`. The Messages route retargets it.", state.config.cascade_model_name),
            })
        })
        .collect();
    let first = data
        .first()
        .and_then(|m| m.get("id"))
        .cloned()
        .unwrap_or_default();
    let last = data
        .last()
        .and_then(|m| m.get("id"))
        .cloned()
        .unwrap_or_default();
    serde_json::json!({"data": data, "has_more": false, "first_id": first, "last_id": last})
}

pub async fn list_models(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    if headers.contains_key("anthropic-version") {
        return json_response(anthropic_model_page(&state), StatusCode::OK);
    }
    let all_models = collect_discovered_models(&state).await;
    json_response(
        serde_json::json!({
            "data": all_models,
            "object": "list"
        }),
        StatusCode::OK,
    )
}

pub async fn get_model(State(state): State<Arc<GatewayState>>) -> Response {
    let id = state.config.cascade_model_name.clone();
    let mut model = serde_json::to_value(build_model_info(&id)).unwrap_or_default();
    apply_model_capabilities(&mut model, &id, "Main", &state.config.capability_policy());
    json_response(model, StatusCode::OK)
}

/// `GET /v1/models/{id}`. Anthropic clients (and Claude Code's discovery)
/// expect the Anthropic model shape; OpenAI clients return discovered/allowed
/// models or `404 Not Found` for unknown or denied IDs.
pub async fn get_model_by_id(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    headers: axum::http::HeaderMap,
) -> Response {
    let policy = state.config.capability_policy();
    if headers.contains_key("anthropic-version") {
        if !model_is_denied(&policy, &id) {
            let page = anthropic_model_page(&state);
            if let Some(found) = page["data"]
                .as_array()
                .and_then(|a| a.iter().find(|m| m["id"] == serde_json::json!(id)).cloned())
            {
                return json_response(found, StatusCode::OK);
            }
        }
        return json_response(
            serde_json::json!({
                "type": "error",
                "error": {"type": "not_found_error", "message": format!("model {} not found", id)}
            }),
            StatusCode::NOT_FOUND,
        );
    }
    if model_is_denied(&policy, &id) {
        return json_response(
            serde_json::json!({
                "error": {
                    "message": format!("The model '{}' does not exist", id),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            }),
            StatusCode::NOT_FOUND,
        );
    }
    let models = collect_discovered_models(&state).await;
    if let Some(found) = models
        .into_iter()
        .find(|m| m.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
    {
        return json_response(found, StatusCode::OK);
    }
    json_response(
        serde_json::json!({
            "error": {
                "message": format!("The model '{}' does not exist", id),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found"
            }
        }),
        StatusCode::NOT_FOUND,
    )
}

pub async fn active_models(State(state): State<Arc<GatewayState>>) -> Response {
    let nodes: Vec<UpstreamNode> = {
        let registry = state.registry.read().await;
        registry.nodes().into_iter().cloned().collect()
    };
    let providers = state.runtime.read().await.providers.clone();
    let declared: std::collections::HashMap<&str, Option<String>> = {
        let registry = state.registry.read().await;
        crate::registry::ROLES
            .iter()
            .map(|r| {
                (
                    *r,
                    registry.get_by_role_active(r).and_then(|n| n.model.clone()),
                )
            })
            .collect()
    };

    let main_preferred = declared.get("main").cloned().flatten().unwrap_or_else(|| {
        if state.config.standalone {
            String::new()
        } else {
            state.config.main_model_name.clone()
        }
    });
    let aux_preferred = declared
        .get("auxiliary")
        .cloned()
        .flatten()
        .unwrap_or_else(|| {
            if state.config.standalone {
                String::new()
            } else {
                state.config.small_model_name.clone()
            }
        });

    let mut extra_roles: Vec<&str> = Vec::new();
    for &role in crate::registry::ROLES {
        if role == "main" || role == "auxiliary" {
            continue;
        }
        if nodes.iter().any(|n| n.role == role && n.active) {
            extra_roles.push(role);
        }
    }

    let main_fut = role_active_status(
        &state.http_client,
        &nodes,
        &providers,
        "main",
        &state.config.large_text_url,
        if state.config.standalone {
            None
        } else {
            Some(state.config.main_model_name.as_str())
        },
        &main_preferred,
        state.config.llama_api_key.as_deref(),
        state.config.standalone,
    );
    let aux_fut = role_active_status(
        &state.http_client,
        &nodes,
        &providers,
        "auxiliary",
        &state.config.small_mllm_url,
        if state.config.standalone {
            None
        } else {
            Some(state.config.small_model_name.as_str())
        },
        &aux_preferred,
        state.config.llama_api_key.as_deref(),
        state.config.standalone,
    );
    let extra_futs = futures_util::future::join_all(extra_roles.iter().map(|&role| {
        let preferred = declared.get(role).cloned().flatten().unwrap_or_default();
        let nodes = &nodes;
        let providers = &providers;
        let client = &state.http_client;
        let standalone = state.config.standalone;
        async move {
            let status = role_active_status(
                client, nodes, providers, role, "", None, &preferred, None, standalone,
            )
            .await;
            (role, status)
        }
    }));

    let (main, auxiliary, extra_results) = tokio::join!(main_fut, aux_fut, extra_futs);

    let mut roles_map = serde_json::Map::new();
    roles_map.insert("main".to_string(), main.clone());
    roles_map.insert("auxiliary".to_string(), auxiliary.clone());
    for (role, status) in extra_results {
        roles_map.insert(role.to_string(), status);
    }

    json_response(
        serde_json::json!({
            "cascade_model": state.config.cascade_model_name,
            "main": main,
            "auxiliary": auxiliary,
            "roles": roles_map,
        }),
        StatusCode::OK,
    )
}

fn pretty_model_name(id: &str) -> String {
    let id = id.rsplit('/').next().unwrap_or(id);
    id.strip_suffix(".gguf").unwrap_or(id).to_string()
}

fn extract_raw_model_ids(val: &serde_json::Value) -> Vec<String> {
    let mut raw_ids: Vec<String> = val
        .get("data")
        .and_then(|d| d.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    if raw_ids.is_empty() {
        raw_ids = val
            .get("models")
            .and_then(|m| m.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|m| {
                        m.get("id")
                            .or_else(|| m.get("name"))
                            .or_else(|| m.get("model"))
                            .and_then(|i| i.as_str())
                            .map(|s| s.strip_prefix("models/").unwrap_or(s).to_string())
                    })
                    .collect()
            })
            .unwrap_or_default();
    }
    raw_ids
}

async fn fetch_reported_model(
    client: &reqwest::Client,
    endpoint: &str,
    preferred: &str,
    bearer_token: Option<&str>,
    is_anthropic: bool,
) -> Option<String> {
    if endpoint.trim().is_empty() {
        return None;
    }
    let origin = crate::registry::origin_of(endpoint);
    let timeout = Duration::from_secs(3);
    let paths: &[&str] = if is_anthropic {
        &["/v1/models"]
    } else {
        &["/v1/models", "/models"]
    };
    for path in paths {
        let url = if is_anthropic {
            anthropic_models_url(&origin)
        } else {
            format!("{}{}", origin, path)
        };
        let mut req = client.get(&url).timeout(timeout);
        if is_anthropic {
            req = req.header("anthropic-version", "2023-06-01");
            if let Some(tok) = bearer_token.filter(|t| !t.is_empty()) {
                req = req.header("x-api-key", tok);
            }
        } else if let Some(tok) = bearer_token.filter(|t| !t.is_empty()) {
            req = req.bearer_auth(tok);
        }
        let Ok(Ok(resp)) = tokio::time::timeout(timeout, req.send()).await else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(val) = resp.json::<serde_json::Value>().await else {
            continue;
        };
        let raw_ids = extract_raw_model_ids(&val);
        if raw_ids.is_empty() {
            continue;
        }
        // Prefer the model this role is configured to serve.
        let preferred_pretty = pretty_model_name(preferred);
        if !preferred.is_empty() {
            if let Some(hit) = raw_ids.iter().find(|id| {
                id.as_str() == preferred
                    || pretty_model_name(id) == preferred
                    || pretty_model_name(id) == preferred_pretty
            }) {
                return Some(pretty_model_name(hit));
            }
        }
        return Some(pretty_model_name(&raw_ids[0]));
    }
    None
}

#[allow(clippy::too_many_arguments)]
async fn role_active_status(
    client: &reqwest::Client,
    nodes: &[UpstreamNode],
    providers: &[ProviderConfig],
    role: &str,
    fallback_endpoint: &str,
    fallback_model: Option<&str>,
    preferred_model: &str,
    fallback_bearer: Option<&str>,
    standalone: bool,
) -> serde_json::Value {
    let node = nodes
        .iter()
        .find(|n| n.role == role && n.active && n.healthy)
        .or_else(|| nodes.iter().find(|n| n.role == role && n.active));
    let endpoint = node
        .map(|n| Some(n.endpoint_url.clone()))
        .unwrap_or_else(|| {
            if standalone || fallback_endpoint.trim().is_empty() {
                None
            } else {
                Some(fallback_endpoint.to_string())
            }
        });
    let provider = node.and_then(|node| {
        providers.iter().find(|p| {
            format!("provider-{}", p.id) == node.id
                || (p.use_as.as_deref() == Some(role)
                    && node.label.as_deref() == Some(p.name.as_str()))
        })
    });
    let bearer = node
        .and_then(|n| n.bearer_token.as_deref())
        .filter(|t| !t.is_empty())
        .or(fallback_bearer);
    let is_anthropic = node.and_then(|n| n.provider.as_deref()) == Some("anthropic");
    let skip_probe = node.and_then(|n| n.provider.as_deref()) == Some("pollinations");
    let reported = if skip_probe {
        None
    } else if let Some(ep) = endpoint.as_deref() {
        fetch_reported_model(client, ep, preferred_model, bearer, is_anthropic).await
    } else {
        None
    };
    let model_val = reported
        .clone()
        .or_else(|| node.and_then(|n| n.model.clone()))
        .or_else(|| fallback_model.map(str::to_string));
    serde_json::json!({
        "role": role,
        "model": model_val,
        "source": provider
            .map(|p| p.name.clone())
            .or_else(|| node.and_then(|n| n.label.clone()))
            .unwrap_or_else(|| "local".to_string()),
        "endpoint": endpoint,
        "active": reported.is_some() || node.map(|n| n.active && n.healthy).unwrap_or(false),
        "provider": provider.is_some(),
    })
}

pub async fn health_check(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    let extract_backends = state.extraction_backends.read().await;
    let extract_summary: Vec<serde_json::Value> = extract_backends
        .iter()
        .map(|b| {
            serde_json::json!({
                "id": b.id,
                "type": b.backend_type,
                "enabled": b.enabled,
                "healthy": b.healthy,
                "priority": b.priority,
            })
        })
        .collect();
    drop(extract_backends);

    // Lightweight liveness probe so /health reflects a dead backend instead
    // of always reporting "ok" (the compose healthcheck would otherwise never
    // notice an outage). The configured URLs include the API path
    // (/v1/chat/completions), so probe the origin's /health.
    fn origin_of(url: &str) -> String {
        let trimmed = url.trim_end_matches('/');
        match trimmed.find("://") {
            Some(i) => {
                let rest = &trimmed[i + 3..];
                match rest.find('/') {
                    Some(j) => trimmed[..i + 3 + j].to_string(),
                    None => trimmed.to_string(),
                }
            }
            None => trimmed.to_string(),
        }
    }
    async fn probe(client: &reqwest::Client, base: &str) -> bool {
        let url = format!("{}/health", origin_of(base));
        matches!(
            tokio::time::timeout(Duration::from_secs(3), client.get(&url).send()).await,
            Ok(Ok(r)) if r.status().is_success()
        )
    }
    let (large_up, small_up) = tokio::join!(
        probe(&state.http_client, &state.config.large_text_url),
        probe(&state.http_client, &state.config.small_mllm_url),
    );
    let registry_up = state
        .registry
        .read()
        .await
        .nodes()
        .iter()
        .any(|n| n.active && n.healthy);
    let status = if large_up || small_up || registry_up {
        "ok"
    } else {
        "degraded"
    };

    // Keep HTTP 200 on `/health` even when `status == "degraded"`, because
    // integration tests (`standalone_md5_login_session_lifecycle`,
    // `gateway_paths_the_console_needs_exist_under_the_web_namespace`) and
    // console diagnostics expect 200 OK with JSON `"status": "degraded"`.
    // Omit internal upstream URLs unless the caller is admin-authorized so
    // unauthenticated `/health` probes never leak internal topology URLs.
    let is_admin = admin_authorized(&state, &headers);
    let mut payload = serde_json::json!({
        "status": status,
        "standalone": state.config.standalone,
        "inference_reachable": large_up,
        "auxiliary_reachable": small_up,
        "uptime_seconds": state.start_time.elapsed().as_secs(),
    });
    if is_admin || !state.config.standalone {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "large_model_multimodal".into(),
                serde_json::json!(state.config.large_model_multimodal),
            );
            obj.insert(
                "router_threshold".into(),
                serde_json::json!(state.config.router_threshold),
            );
            obj.insert(
                "confidence_threshold".into(),
                serde_json::json!(state.config.confidence_threshold),
            );
            obj.insert(
                "session_cache_entries".into(),
                serde_json::json!(state.session_cache.entry_count()),
            );
            obj.insert(
                "providers".into(),
                serde_json::json!(state.runtime.read().await.providers.len()),
            );
            obj.insert(
                "extraction_backends".into(),
                serde_json::json!(extract_summary),
            );
            if is_admin {
                obj.insert(
                    "ocr_server_url".into(),
                    serde_json::json!(state.config.ocr_server_url),
                );
                obj.insert(
                    "auxiliary_server_url".into(),
                    serde_json::json!(state.config.small_mllm_url),
                );
                obj.insert(
                    "inference_server_url".into(),
                    serde_json::json!(state.config.large_text_url),
                );
                obj.insert(
                    "extract_fallback_url".into(),
                    serde_json::json!(state.config.extract_fallback_url),
                );
            }
        }
    }
    json_response(payload, StatusCode::OK)
}

pub async fn tts(State(state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    crate::audio::tts_handler(State(state), req).await
}

pub async fn stt(State(state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    crate::audio::stt_handler(State(state), req).await
}

/// Speaker diarization — same byte proxy as STT, different leaf.
pub async fn stt_diarize(State(state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    crate::audio::stt_diarize_handler(State(state), req).await
}

pub async fn embeddings(State(state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    crate::embeddings::embeddings_handler(State(state), req).await
}

pub async fn rerank(State(state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    crate::embeddings::rerank_handler(State(state), req).await
}

pub async fn image_generation(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    crate::media::image_generation_handler(State(state), req).await
}

pub async fn video_generation(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    crate::media::video_generation_handler(State(state), req).await
}

fn strip_marker_block(input: &str, start_marker: &str, end_marker: &str) -> String {
    if let (Some(start), Some(end_rel)) = (input.find(start_marker), input.find(end_marker)) {
        let end = end_rel + end_marker.len();
        if start < end {
            let mut out = String::with_capacity(input.len());
            out.push_str(&input[..start]);
            out.push_str(&input[end..]);
            return out;
        }
    }
    input.to_string()
}

/// The single-page console. One document for every section — the previous pair
/// of pages (`dashboard.html` + `settings.html`) duplicated the chrome, the
/// styles and the fetch layer, and had already drifted apart.
pub async fn dashboard(State(state): State<Arc<GatewayState>>) -> Response {
    let raw = include_str!("web/app.html");
    let html: std::borrow::Cow<'static, str> = if state.config.standalone {
        let stripped =
            strip_marker_block(raw, "<!--NETAI_THEME_START-->", "<!--NETAI_THEME_END-->");
        let stripped = strip_marker_block(
            &stripped,
            "<!--NETAI_LOGO_START-->",
            "<!--NETAI_LOGO_END-->",
        );
        std::borrow::Cow::Owned(stripped)
    } else {
        std::borrow::Cow::Borrowed(raw)
    };
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/html; charset=utf-8")
        .header("cache-control", "no-store")
        .body(Body::from(html.into_owned()))
        .unwrap()
}

/// `/web/settings` was the second page's canonical URL. It now serves the same
/// document and lets the client-side section routing pick the view, so existing
/// bookmarks keep working.
pub async fn settings_page(_state: State<Arc<GatewayState>>) -> Response {
    dashboard(_state).await
}

/// Persistent test audio fixture used by the HUD to test STT transcription and speaker diarization endpoints.
pub async fn test_audio_wav(_state: State<Arc<GatewayState>>) -> Response {
    let bytes: &'static [u8] = include_bytes!("web/test-ping.wav");
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "audio/wav")
        .header("cache-control", "public, max-age=3600")
        .body(Body::from(bytes))
        .unwrap()
}

const DOCS: &[(&str, &str)] = &[
    (
        "routing-settings.md",
        include_str!("../docs/routing-settings.md"),
    ),
    (
        "dynamic-upstreams.md",
        include_str!("../docs/dynamic-upstreams.md"),
    ),
    ("anthropic-api.md", include_str!("../docs/anthropic-api.md")),
    ("notebooks-mcp.md", include_str!("../docs/notebooks-mcp.md")),
    ("configuration.md", include_str!("../docs/configuration.md")),
    ("guide.md", include_str!("../docs/en/guide.md")),
    ("help.md", include_str!("../docs/en/help.md")),
];

const LOCALIZED_DOCS: &[(&str, &str, &str)] = &[
    ("en", "guide.md", include_str!("../docs/en/guide.md")),
    ("en", "help.md", include_str!("../docs/en/help.md")),
    ("de", "guide.md", include_str!("../docs/de/guide.md")),
    ("de", "help.md", include_str!("../docs/de/help.md")),
    ("fr", "guide.md", include_str!("../docs/fr/guide.md")),
    ("fr", "help.md", include_str!("../docs/fr/help.md")),
    ("it", "guide.md", include_str!("../docs/it/guide.md")),
    ("it", "help.md", include_str!("../docs/it/help.md")),
    ("es", "guide.md", include_str!("../docs/es/guide.md")),
    ("es", "help.md", include_str!("../docs/es/help.md")),
];

fn normalize_doc_lang(raw: &str) -> &'static str {
    let base = raw
        .trim()
        .split(['-', '_'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match base.as_str() {
        "en" => "en",
        "de" => "de",
        "fr" => "fr",
        "it" => "it",
        "es" => "es",
        _ => "",
    }
}

fn markdown_doc_response(body: &'static str) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/markdown; charset=utf-8")
        .header("cache-control", "public, max-age=300")
        .body(Body::from(body))
        .unwrap()
}

fn doc_not_found_response() -> Response {
    Response::builder()
        .status(StatusCode::NOT_FOUND)
        .header("content-type", "application/json")
        .body(Body::from(r#"{"error":"doc not found"}"#))
        .unwrap()
}

/// Serves the built-in markdown docs (settings reference / dynamic upstreams /
/// configuration / English guide & help) so console links work offline.
pub async fn docs_page(axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    for (doc, body) in DOCS {
        if *doc == name {
            return markdown_doc_response(body);
        }
    }
    doc_not_found_response()
}

/// Serves localized documentation and help pages (`en`, `de`, `fr`, `it`, `es`).
pub async fn docs_page_localized(
    axum::extract::Path((lang, name)): axum::extract::Path<(String, String)>,
) -> Response {
    let norm = normalize_doc_lang(&lang);
    if !norm.is_empty() {
        for (doc_lang, doc_name, body) in LOCALIZED_DOCS {
            if *doc_lang == norm && *doc_name == name {
                return markdown_doc_response(body);
            }
        }
    }
    doc_not_found_response()
}

/// Canonical settings mount is /web/settings; redirect keeps relative links
/// working when the dashboard is served from "/".
pub async fn settings_redirect(_state: State<Arc<GatewayState>>) -> Response {
    Response::builder()
        .status(StatusCode::TEMPORARY_REDIRECT)
        .header("location", "/web/settings")
        .body(Body::empty())
        .unwrap()
}

/// Collects the counter snapshot shared by `/web/api/dashboard` and
/// `/web/api/overview`, so the two can never disagree.
fn dashboard_metrics(state: &Arc<GatewayState>) -> DashboardMetrics {
    let cache_entries = state.session_cache.entry_count();

    // ★ EVERY endpoint, including the idle ones.
    //
    // This used to drop `val == 0`, so the chart showed only what had already
    // been used — and an endpoint that is wired but never reached (the entire
    // `ocr`, `rag_worker`, `image`, `extraction` set, and `small` vs
    // `auxiliary`, which are two counters for one upstream) simply did not
    // appear. A reader then cannot tell "no traffic" from "does not exist",
    // which is exactly the question the owner asked about `small`. Zeroes are
    // now part of the answer.
    // Report by REAL ENDPOINT, not by metric label.
    //
    // Several labels are routing outcomes on the same upstream (`small` and
    // `auxiliary` both resolve to `small_mllm_url`), and six more could never
    // be recorded at all. Charting labels made one backend look like three and
    // filled the list with permanent zeroes — the owner's "das passt nicht
    // zusammen mit den realen endpoints". `total_requests` still sums every
    // label, so the KPI cannot silently lose a count.
    let mut requests_by_backend = std::collections::HashMap::new();
    let mut total_requests: u64 = 0;
    for label in crate::cascade_features::MetricsRegistry::backend_labels() {
        total_requests += state
            .metrics
            .requests_total
            .with_label_values(&[label])
            .get() as u64;
    }
    for (endpoint, labels) in crate::cascade_features::MetricsRegistry::endpoint_groups() {
        let sum: u64 = labels
            .iter()
            .map(|l| state.metrics.requests_total.with_label_values(&[l]).get() as u64)
            .sum();
        requests_by_backend.insert(endpoint.to_string(), sum);
    }

    let mut fallback_by_reason = std::collections::HashMap::new();
    for reason in crate::cascade_features::MetricsRegistry::fallback_reasons() {
        let v = state
            .metrics
            .fallback_triggered
            .with_label_values(&[reason])
            .get() as u64;
        if v > 0 {
            fallback_by_reason.insert(reason.to_string(), v);
        }
    }

    let origin_counts = state.metrics.get_origin_counts().clone();
    let requests_by_origin: std::collections::HashMap<String, u64> = origin_counts
        .iter()
        .filter(|(_, count)| **count > 0)
        .map(|(k, v)| (k.clone(), *v))
        .collect();

    DashboardMetrics {
        requests_total: total_requests,
        requests_by_backend,
        fallback_count: fallback_by_reason.values().sum(),
        uptime_seconds: state.start_time.elapsed().as_secs(),
        session_cache_entries: cache_entries,
        large_model_multimodal: state.config.large_model_multimodal,
        requests_by_origin,
        fallback_by_reason,
    }
}

pub async fn dashboard_api(State(state): State<Arc<GatewayState>>) -> Response {
    json_response(
        serde_json::to_value(dashboard_metrics(&state)).unwrap(),
        StatusCode::OK,
    )
}

pub async fn get_settings(State(state): State<Arc<GatewayState>>) -> Response {
    let mut s = state.config.to_settings();
    let rt = state.runtime.read().await;
    // runtime wins over env defaults
    s.routing.router_threshold = rt.router_threshold;
    s.routing.confidence_threshold = rt.confidence_threshold;
    s.routing.route_tools_to_large = rt.route_tools_to_large;
    s.routing.default_route = rt.default_route.clone();
    s.routing.hybrid_auto = Some(rt.hybrid_auto);
    s.routing.hybrid_aux_max_chars = Some(rt.hybrid_aux_max_chars);
    s.routing.marker_mode = rt.marker_mode.clone();
    s.audio.tts_url = Some(rt.tts_url.clone());
    s.audio.stt_url = Some(rt.stt_url.clone());
    if !rt.providers.is_empty() {
        s.providers = rt.providers.iter().cloned().map(redact_provider).collect();
    }
    // Report the *effective* chat URLs. `to_settings()` returns the env
    // defaults, so a UI that reloaded the form after saving showed the old URL
    // again while a `manual-main` / `manual-auxiliary` node carrying the new one
    // sat in the pool — an override that looked like it had been reverted.
    {
        let registry = state.registry.read().await;
        if let Some(n) = registry.get("manual-main") {
            s.large_text_url = Some(n.endpoint_url.clone());
        }
        if let Some(n) = registry.get("manual-auxiliary") {
            s.small_mllm_url = Some(n.endpoint_url.clone());
        }
    }
    s.routing_strategy = Some(state.registry.read().await.strategy().to_string());
    json_response(serde_json::to_value(s).unwrap(), StatusCode::OK)
}

fn is_http_url(s: &str) -> bool {
    let t = s.trim();
    t.starts_with("http://") || t.starts_with("https://")
}

fn normalize_api_key_input(raw: &str) -> Result<Option<String>, &'static str> {
    let mut t = raw.trim().to_string();
    if t.is_empty() {
        return Ok(None);
    }
    if t.len() >= 7 && t[..7].eq_ignore_ascii_case("bearer ") {
        t = t[7..].trim().to_string();
    } else if t.len() >= 6
        && t[..6].eq_ignore_ascii_case("bearer")
        && t.as_bytes().get(6) == Some(&b' ')
    {
        t = t[6..].trim().to_string();
    }
    if t.is_empty() {
        return Ok(None);
    }
    if t.starts_with("***") || t.starts_with("****") {
        return Err("Please enter the full API key, not the masked placeholder");
    }
    Ok(Some(t))
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[derive(serde::Deserialize, Default)]
#[serde(default)]
struct RoutingPatch {
    router_threshold: Option<f64>,
    confidence_threshold: Option<f64>,
    route_tools_to_large: Option<bool>,
    #[serde(deserialize_with = "deserialize_double_option_str")]
    default_route: Option<Option<String>>,
    hybrid_auto: Option<bool>,
    hybrid_aux_max_chars: Option<usize>,
    marker_mode: Option<String>,
}

fn deserialize_double_option_str<'de, D>(
    deserializer: D,
) -> Result<Option<Option<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Some(<Option<String> as serde::Deserialize>::deserialize(
        deserializer,
    )?))
}

pub async fn update_settings(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let Some(obj) = body.as_object() else {
        return json_response(
            serde_json::json!({"error": "settings payload must be a JSON object"}),
            StatusCode::BAD_REQUEST,
        );
    };

    let routing_patch: Option<RoutingPatch> = match obj.get("routing") {
        Some(v) if !v.is_null() => match serde_json::from_value(v.clone()) {
            Ok(p) => Some(p),
            Err(e) => {
                return json_response(
                    serde_json::json!({"error": format!("invalid routing settings: {}", e)}),
                    StatusCode::UNPROCESSABLE_ENTITY,
                )
            }
        },
        _ => None,
    };

    if let Some(ref patch) = routing_patch {
        if let Some(v) = patch.router_threshold {
            if !v.is_finite() {
                return json_response(
                    serde_json::json!({"error": "router_threshold must be finite"}),
                    StatusCode::BAD_REQUEST,
                );
            }
        }
        if let Some(v) = patch.confidence_threshold {
            if !v.is_finite() {
                return json_response(
                    serde_json::json!({"error": "confidence_threshold must be finite"}),
                    StatusCode::BAD_REQUEST,
                );
            }
        }
    }

    let audio_obj = obj.get("audio").and_then(|v| v.as_object());
    for key in ["tts_url", "stt_url"] {
        if let Some(val) = audio_obj.and_then(|a| a.get(key)) {
            if let Some(s) = val.as_str() {
                let t = s.trim();
                if !t.is_empty() && !is_http_url(t) {
                    return json_response(
                        serde_json::json!({"error": format!("{} must start with http:// or https://", key)}),
                        StatusCode::BAD_REQUEST,
                    );
                }
            } else if !val.is_null() {
                return json_response(
                    serde_json::json!({"error": format!("{} must be a string or null", key)}),
                    StatusCode::UNPROCESSABLE_ENTITY,
                );
            }
        }
    }

    for key in ["small_mllm_url", "large_text_url"] {
        if let Some(val) = obj.get(key) {
            if let Some(s) = val.as_str() {
                let t = s.trim();
                if !t.is_empty() && !is_http_url(t) {
                    return json_response(
                        serde_json::json!({"error": format!("{} must start with http:// or https://", key)}),
                        StatusCode::BAD_REQUEST,
                    );
                }
            } else if !val.is_null() {
                return json_response(
                    serde_json::json!({"error": format!("{} must be a string or null", key)}),
                    StatusCode::UNPROCESSABLE_ENTITY,
                );
            }
        }
    }

    // Read any prior persisted audio overrides so partial updates (e.g. `{ routing: ... }`)
    // preserve saved audio overrides instead of wiping or fabricating them.
    let prev_persisted_audio = state
        .db
        .load_config("settings")
        .ok()
        .flatten()
        .and_then(|raw| serde_json::from_str::<Settings>(&raw).ok())
        .map(|s| s.audio)
        .unwrap_or(AudioSettings {
            tts_url: None,
            stt_url: None,
        });

    let (persisted_routing, persisted_tts, persisted_stt);
    {
        let mut rt = state.runtime.write().await;
        if let Some(patch) = routing_patch {
            if let Some(v) = patch.router_threshold {
                rt.router_threshold = v.clamp(0.0, 1.0);
            }
            if let Some(v) = patch.confidence_threshold {
                rt.confidence_threshold = v.clamp(0.0, 1.0);
            }
            if let Some(v) = patch.route_tools_to_large {
                rt.route_tools_to_large = v;
            }
            if let Some(dr_opt) = patch.default_route {
                rt.default_route = dr_opt
                    .as_deref()
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| matches!(s.as_str(), "inference" | "auxiliary" | "auto"));
            }
            if let Some(v) = patch.hybrid_auto {
                rt.hybrid_auto = v;
            }
            if let Some(n) = patch.hybrid_aux_max_chars {
                rt.hybrid_aux_max_chars = n.min(100_000);
            }
            if let Some(mode) = patch.marker_mode {
                rt.marker_mode = match mode.as_str() {
                    "prefix" => "prefix".to_string(),
                    _ => "substring".to_string(),
                };
            }
        }

        // Clamp/normalize runtime thresholds unconditionally before persisting.
        rt.router_threshold = if rt.router_threshold.is_finite() {
            rt.router_threshold.clamp(0.0, 1.0)
        } else {
            0.5
        };
        rt.confidence_threshold = if rt.confidence_threshold.is_finite() {
            rt.confidence_threshold.clamp(0.0, 1.0)
        } else {
            0.7
        };
        rt.hybrid_aux_max_chars = rt.hybrid_aux_max_chars.min(100_000);

        persisted_tts = match audio_obj.and_then(|a| a.get("tts_url")) {
            Some(v) => {
                let s = v.as_str().map(str::trim).unwrap_or("");
                if s.is_empty() {
                    rt.tts_url = state.config.tts_url.clone();
                    None
                } else {
                    rt.tts_url = s.to_string();
                    Some(rt.tts_url.clone())
                }
            }
            None => prev_persisted_audio.tts_url,
        };

        persisted_stt = match audio_obj.and_then(|a| a.get("stt_url")) {
            Some(v) => {
                let s = v.as_str().map(str::trim).unwrap_or("");
                if s.is_empty() {
                    rt.stt_url = state.config.stt_url.clone();
                    None
                } else {
                    rt.stt_url = s.to_string();
                    Some(rt.stt_url.clone())
                }
            }
            None => prev_persisted_audio.stt_url,
        };

        persisted_routing = RoutingSettings {
            router_threshold: rt.router_threshold,
            confidence_threshold: rt.confidence_threshold,
            route_tools_to_large: rt.route_tools_to_large,
            default_route: rt.default_route.clone(),
            hybrid_auto: Some(rt.hybrid_auto),
            hybrid_aux_max_chars: Some(rt.hybrid_aux_max_chars),
            marker_mode: rt.marker_mode.clone(),
        };
    }

    // Only reconcile `manual-main` / `manual-auxiliary` when those fields were
    // actually present in the payload. Partial `{ routing: ... }` updates must
    // not wipe existing manual overrides.
    for (role, field, default) in [
        ("auxiliary", "small_mllm_url", &state.config.small_mllm_url),
        ("main", "large_text_url", &state.config.large_text_url),
    ] {
        let Some(raw_val) = obj.get(field) else {
            continue;
        };
        let node_id = format!("manual-{}", role);
        let wanted = raw_val
            .as_str()
            .map(str::trim)
            .filter(|u| !u.is_empty() && is_http_url(u));
        match wanted {
            Some(url) if url != default => {
                let req = RegisterUpstreamRequest {
                    endpoint_url: Some(url.to_string()),
                    id: Some(node_id),
                    ..Default::default()
                };
                state.registry.write().await.upsert(role, req);
            }
            _ => {
                state.registry.write().await.remove_id(&node_id);
            }
        }
    }

    // Reconcile `manual-speech` / `manual-transcription` only when `audio.tts_url`
    // or `audio.stt_url` was explicitly present in this update.
    for (role, field, bearer) in [
        ("speech", "tts_url", &state.config.tts_api_key),
        ("transcription", "stt_url", &state.config.stt_api_key),
    ] {
        let Some(raw_val) = audio_obj.and_then(|a| a.get(field)) else {
            continue;
        };
        let base = raw_val.as_str().map(str::trim).unwrap_or("");
        match crate::registry::audio_override_request(role, base, bearer.clone()) {
            Some((_, req)) => {
                state.registry.write().await.upsert(role, req);
            }
            None => {
                let id = if role == "speech" {
                    "manual-speech"
                } else {
                    "manual-transcription"
                };
                state.registry.write().await.remove_id(id);
            }
        }
    }

    let persisted_audio = AudioSettings {
        tts_url: persisted_tts,
        stt_url: persisted_stt,
    };
    let persisted = serde_json::json!({
        "routing": persisted_routing,
        "audio": persisted_audio,
    });
    if let Err(e) = state.db.save_config("settings", &persisted.to_string()) {
        return json_response(
            serde_json::json!({"error": format!("Failed to save: {}", e)}),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }
    info!("SETTINGS updated via UI/API");
    json_response(serde_json::json!({"status": "ok"}), StatusCode::OK)
}

/// Public view of a provider: never the key itself, but *whether* one is set and
/// its last four characters — the same masking convention as `mask_bearer` and
/// `list_extraction_backends`. Without this the settings page could not tell
/// "no key" from "key stripped by redaction", and a user re-entering a key on
/// every page load had no way to know one was already stored.
fn provider_view(p: &ProviderConfig) -> serde_json::Value {
    let mut v = serde_json::to_value(redact_provider(p.clone())).unwrap_or(serde_json::Value::Null);
    if let Some(obj) = v.as_object_mut() {
        obj.insert("has_key".into(), serde_json::json!(p.api_key.is_some()));
        obj.insert(
            "key_masked".into(),
            serde_json::json!(mask_bearer(&p.api_key)),
        );
    }
    v
}

pub async fn list_providers(State(state): State<Arc<GatewayState>>) -> Response {
    let rt = state.runtime.read().await;
    json_response(
        serde_json::to_value(rt.providers.iter().map(provider_view).collect::<Vec<_>>())
            .unwrap_or(serde_json::Value::Array(vec![])),
        StatusCode::OK,
    )
}

fn normalize_provider_base_url(raw: &str) -> String {
    let mut b = raw.trim().trim_end_matches('/').to_string();
    loop {
        let lower = b.to_ascii_lowercase();
        let stripped = if lower.ends_with("/chat/completions") {
            Some(b.len() - "/chat/completions".len())
        } else if lower.ends_with("/messages") {
            Some(b.len() - "/messages".len())
        } else if lower.ends_with("/models") {
            Some(b.len() - "/models".len())
        } else {
            None
        };
        if let Some(new_len) = stripped {
            b.truncate(new_len);
            b = b.trim_end_matches('/').to_string();
        } else {
            break;
        }
    }
    b
}

fn resolve_provider_url(raw: &str) -> String {
    let normalized = normalize_provider_base_url(raw);
    let host_gateway =
        std::env::var("CASCADE_HOST_GATEWAY").is_ok_and(|v| v.eq_ignore_ascii_case("true"));
    crate::registry::resolve_host_gateway_url(&normalized, host_gateway)
}

fn url_has_path(url: &str) -> bool {
    if let Some(idx) = url.find("://") {
        let rest = &url[idx + 3..];
        if let Some(slash) = rest.find('/') {
            return !rest[slash + 1..].trim_matches('/').is_empty();
        }
    }
    false
}

fn anthropic_messages_url(base: &str) -> String {
    let b = normalize_provider_base_url(base);
    if b.to_ascii_lowercase().ends_with("/v1") {
        format!("{}/messages", b)
    } else {
        format!("{}/v1/messages", b)
    }
}

fn anthropic_models_url(base: &str) -> String {
    let b = normalize_provider_base_url(base);
    if b.to_ascii_lowercase().ends_with("/v1") {
        format!("{}/models", b)
    } else {
        format!("{}/v1/models", b)
    }
}

fn gemini_chat_completions_url(base: &str) -> String {
    let b = normalize_provider_base_url(base);
    let lower = b.to_ascii_lowercase();
    if lower.ends_with("/openai") {
        format!("{}/chat/completions", b)
    } else if lower.ends_with("/v1beta") || lower.ends_with("/v1") {
        format!("{}/openai/chat/completions", b)
    } else {
        format!("{}/v1beta/openai/chat/completions", b)
    }
}

fn gemini_native_generate_url(base: &str, model: &str) -> String {
    let b = normalize_provider_base_url(base);
    let b_trimmed = if b.to_ascii_lowercase().ends_with("/openai") {
        b[..b.len() - "/openai".len()].trim_end_matches('/')
    } else {
        b.as_str()
    };
    let lower = b_trimmed.to_ascii_lowercase();
    let m = model.trim().strip_prefix("models/").unwrap_or(model.trim());
    if lower.ends_with("/v1beta") || lower.ends_with("/v1") {
        format!("{}/models/{}:generateContent", b_trimmed, m)
    } else {
        format!("{}/v1beta/models/{}:generateContent", b_trimmed, m)
    }
}

fn openai_chat_completions_url(base: &str, is_ollama: bool) -> String {
    let b = normalize_provider_base_url(base);
    let lower = b.to_ascii_lowercase();
    if lower.ends_with("/v1")
        || lower.ends_with("/v2")
        || lower.ends_with("/v3")
        || lower.ends_with("/v4")
        || lower.ends_with("/v1beta")
        || lower.ends_with("/openai")
    {
        format!("{}/chat/completions", b)
    } else if !url_has_path(&b) || is_ollama {
        format!("{}/v1/chat/completions", b)
    } else {
        format!("{}/chat/completions", b)
    }
}

fn provider_endpoint_url(provider_type: &ProviderType, base_url: &str) -> String {
    match provider_type {
        ProviderType::Anthropic => anthropic_messages_url(base_url),
        ProviderType::Gemini => gemini_chat_completions_url(base_url),
        ProviderType::Ollama => openai_chat_completions_url(base_url, true),
        ProviderType::OpenAi | ProviderType::Local | ProviderType::Custom => {
            openai_chat_completions_url(base_url, false)
        }
    }
}

pub async fn add_provider(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Json(mut provider): Json<ProviderConfig>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let role = match provider
        .use_as
        .as_deref()
        .and_then(crate::registry::canonical_role)
    {
        Some(r) if matches!(r, "main" | "auxiliary") => r.to_string(),
        Some(r) => {
            return json_response(
                serde_json::json!({"error": format!(
                    "providers back the main/auxiliary chat roles only (got '{}')",
                    r
                )}),
                StatusCode::BAD_REQUEST,
            )
        }
        None if provider.use_as.is_some() => {
            return json_response(
                serde_json::json!({"error": "use_as must be main or auxiliary"}),
                StatusCode::BAD_REQUEST,
            )
        }
        None => {
            return json_response(
                serde_json::json!({"error": "Choose whether this provider is used as main or auxiliary"}),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    provider.use_as = Some(role);
    if !is_http_url(&provider.base_url) {
        return json_response(
            serde_json::json!({"error": "base_url must start with http:// or https://"}),
            StatusCode::BAD_REQUEST,
        );
    }
    provider.base_url = normalize_provider_base_url(&provider.base_url);
    provider.api_key = match provider.api_key.take() {
        Some(k) => match normalize_api_key_input(&k) {
            Ok(v) => v,
            Err(msg) => {
                return json_response(serde_json::json!({"error": msg}), StatusCode::BAD_REQUEST);
            }
        },
        None => None,
    };
    provider.models = provider
        .models
        .into_iter()
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .collect();
    let model = provider.models.first().cloned().unwrap_or_default();
    if model.is_empty() {
        return json_response(
            serde_json::json!({"error": "At least one model is required"}),
            StatusCode::BAD_REQUEST,
        );
    }
    let (_, answer) = match probe_provider(&state.http_client, &provider, &model).await {
        Ok(ok) => ok,
        Err((status, body)) => return json_response(body, status),
    };
    if let Err(e) = state.db.save_provider(&provider) {
        return json_response(
            serde_json::json!({"error": format!("Failed to save: {}", e)}),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }
    sync_provider_node(&state, &provider).await;
    {
        let mut rt = state.runtime.write().await;
        rt.providers.retain(|p| p.id != provider.id);
        rt.providers.push(provider.clone());
    }
    json_response(
        serde_json::json!({"status": "created", "id": provider.id, "tested": true, "answer": answer}),
        StatusCode::CREATED,
    )
}

pub async fn get_provider(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
) -> Response {
    match state
        .runtime
        .read()
        .await
        .providers
        .iter()
        .find(|p| p.id == id)
    {
        Some(p) => json_response(provider_view(p), StatusCode::OK),
        None => json_response(
            serde_json::json!({"error": "Provider not found"}),
            StatusCode::NOT_FOUND,
        ),
    }
}

fn extract_upstream_error_detail(body: &serde_json::Value, raw_text: &str) -> String {
    let from_json = body
        .pointer("/error/message")
        .or_else(|| body.get("error").filter(|v| v.is_string()))
        .or_else(|| body.get("detail"))
        .or_else(|| body.get("message"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    if let Some(msg) = from_json {
        return truncate_chars(&msg, 300).to_string();
    }
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        truncate_chars(trimmed, 300).to_string()
    }
}

fn extract_openai_probe_answer(body: &serde_json::Value) -> (String, bool) {
    let answer = body
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            body.pointer("/choices/0/message/reasoning_content")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            body.pointer("/choices/0/message/reasoning")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| {
            body.pointer("/choices/0/text")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or("")
        .trim()
        .to_string();
    let finish_reason = body
        .pointer("/choices/0/finish_reason")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or("");
    if !answer.is_empty() {
        (answer, true)
    } else if !finish_reason.is_empty() {
        (format!("(ok, finish_reason={})", finish_reason), true)
    } else {
        (String::new(), false)
    }
}

/// Live chat probe against a provider's own endpoint, using a caller-supplied
/// model. Reused by `add_provider` and exposed standalone so an *existing*
/// provider can be tested — previously "test" only happened as a side effect of
/// adding, which meant a provider whose key later expired could only be
/// diagnosed by deleting and re-adding it.
async fn probe_provider(
    client: &reqwest::Client,
    provider: &ProviderConfig,
    model: &str,
) -> Result<(StatusCode, String), (StatusCode, serde_json::Value)> {
    let resolved_base = resolve_provider_url(&provider.base_url);
    let key_opt = provider
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty());

    if provider.provider_type == ProviderType::Anthropic {
        let endpoint = anthropic_messages_url(&resolved_base);
        let mut request = client
            .post(&endpoint)
            .header("anthropic-version", "2023-06-01")
            .json(&serde_json::json!({
                "model": model,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Hello, are you there? respond with yes"}],
            }));
        if let Some(key) = key_opt {
            request = request.header("x-api-key", key);
        }
        let response = match request.send().await {
            Ok(r) => r,
            Err(error) => {
                return Err((
                    StatusCode::BAD_GATEWAY,
                    serde_json::json!({"error": format!("Provider is unreachable: {}", error)}),
                ))
            }
        };
        let status = response.status();
        let raw_text = response.text().await.unwrap_or_default();
        let body: serde_json::Value = serde_json::from_str(&raw_text).unwrap_or_default();
        let answer = body
            .get("content")
            .and_then(|c| c.as_array())
            .and_then(|arr| {
                arr.iter().find_map(|item| {
                    item.get("text")
                        .or_else(|| item.get("thinking"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                })
            })
            .unwrap_or_default();
        let stop_reason = body
            .get("stop_reason")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if status.is_success() && (!answer.is_empty() || !stop_reason.is_empty()) {
            let reply = if answer.is_empty() {
                format!("(ok, stop_reason={})", stop_reason)
            } else {
                answer
            };
            return Ok((status, reply));
        }
        let detail = extract_upstream_error_detail(&body, &raw_text);
        return Err((
            StatusCode::BAD_GATEWAY,
            serde_json::json!({
                "error": if detail.is_empty() {
                    format!("Anthropic provider returned HTTP {} without a valid message response", status.as_u16())
                } else {
                    format!("Anthropic error (HTTP {}): {}", status.as_u16(), detail)
                },
                "upstream_status": status.as_u16(),
            }),
        ));
    }

    let endpoint = provider_endpoint_url(&provider.provider_type, &resolved_base);
    let mut request = client.post(&endpoint).json(&serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "Hello, are you there? respond with yes"}],
        "max_tokens": 64
    }));
    if let Some(key) = key_opt {
        request = request.bearer_auth(key);
    }
    let response = match request.send().await {
        Ok(r) => r,
        Err(error) => {
            return Err((
                StatusCode::BAD_GATEWAY,
                serde_json::json!({"error": format!("Provider is unreachable: {}", error)}),
            ))
        }
    };
    let status = response.status();
    let raw_text = response.text().await.unwrap_or_default();
    let body: serde_json::Value = serde_json::from_str(&raw_text).unwrap_or_default();
    let (answer, valid) = extract_openai_probe_answer(&body);
    if status.is_success() && valid {
        return Ok((status, answer));
    }

    // Native Gemini fallback when caller points `ProviderType::Gemini` at a
    // native REST endpoint without `/openai` compat.
    if provider.provider_type == ProviderType::Gemini && status == reqwest::StatusCode::NOT_FOUND {
        let native_url = gemini_native_generate_url(&resolved_base, model);
        let mut native_req = client.post(&native_url).json(&serde_json::json!({
            "contents": [{"parts": [{"text": "Hello, are you there? respond with yes"}]}],
            "generationConfig": {"maxOutputTokens": 64}
        }));
        if let Some(key) = key_opt {
            native_req = native_req.header("x-goog-api-key", key);
        }
        if let Ok(native_resp) = native_req.send().await {
            let n_status = native_resp.status();
            let n_raw = native_resp.text().await.unwrap_or_default();
            let n_body: serde_json::Value = serde_json::from_str(&n_raw).unwrap_or_default();
            let n_answer = n_body
                .pointer("/candidates/0/content/parts/0/text")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("")
                .to_string();
            let n_finish = n_body
                .pointer("/candidates/0/finishReason")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .unwrap_or("");
            if n_status.is_success() && (!n_answer.is_empty() || !n_finish.is_empty()) {
                let reply = if n_answer.is_empty() {
                    format!("(ok, finishReason={})", n_finish)
                } else {
                    n_answer
                };
                return Ok((n_status, reply));
            }
            let detail = extract_upstream_error_detail(&n_body, &n_raw);
            return Err((
                StatusCode::BAD_GATEWAY,
                serde_json::json!({
                    "error": if detail.is_empty() {
                        format!("Gemini error (HTTP {})", n_status.as_u16())
                    } else {
                        format!("Gemini error (HTTP {}): {}", n_status.as_u16(), detail)
                    },
                    "upstream_status": n_status.as_u16(),
                }),
            ));
        }
    }

    let detail = extract_upstream_error_detail(&body, &raw_text);
    Err((
        StatusCode::BAD_GATEWAY,
        serde_json::json!({
            "error": if detail.is_empty() {
                format!("Provider did not return a valid chat response (HTTP {})", status.as_u16())
            } else {
                format!("Provider error (HTTP {}): {}", status.as_u16(), detail)
            },
            "upstream_status": status.as_u16(),
        }),
    ))
}

/// Test body. Either a bare `{"model": …}` against a stored provider, or the
/// full draft of a *not yet registered* provider so a key can be checked before
/// it is committed to the DB.
#[derive(serde::Deserialize, Default)]
pub struct ProviderTestBody {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::types::deserialize_optional_provider_type"
    )]
    pub provider_type: Option<ProviderType>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub models: Vec<String>,
}

pub async fn test_provider(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Path(id): Path<String>,
    body: Option<Json<ProviderTestBody>>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let body = body.map(|Json(b)| b).unwrap_or_default();
    let stored = state
        .runtime
        .read()
        .await
        .providers
        .iter()
        .find(|p| p.id == id)
        .cloned();

    let provider = match stored {
        Some(mut p) => {
            // A posted override wins over the stored value without mutating DB —
            // that is how a user verifies edited fields/keys before committing.
            if let Some(k) = &body.api_key {
                match normalize_api_key_input(k) {
                    Ok(Some(v)) => p.api_key = Some(v),
                    Ok(None) => p.api_key = None,
                    Err(msg) => {
                        return json_response(
                            serde_json::json!({"error": msg}),
                            StatusCode::BAD_REQUEST,
                        );
                    }
                }
            }
            if let Some(ref u) = body.base_url {
                let trimmed = u.trim();
                if !trimmed.is_empty() {
                    if !is_http_url(trimmed) {
                        return json_response(
                            serde_json::json!({"error": "base_url must start with http:// or https://"}),
                            StatusCode::BAD_REQUEST,
                        );
                    }
                    p.base_url = normalize_provider_base_url(trimmed);
                }
            }
            if let Some(pt) = body.provider_type {
                p.provider_type = pt;
            }
            let override_models: Vec<String> = body
                .models
                .iter()
                .map(|m| m.trim().to_string())
                .filter(|m| !m.is_empty())
                .collect();
            if !override_models.is_empty() {
                p.models = override_models;
            }
            p
        }
        None if body
            .base_url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty()) =>
        {
            let raw_url = body.base_url.as_deref().unwrap_or_default().trim();
            if !is_http_url(raw_url) {
                return json_response(
                    serde_json::json!({"error": "base_url must start with http:// or https://"}),
                    StatusCode::BAD_REQUEST,
                );
            }
            let api_key = match body.api_key.as_deref() {
                Some(k) => match normalize_api_key_input(k) {
                    Ok(v) => v,
                    Err(msg) => {
                        return json_response(
                            serde_json::json!({"error": msg}),
                            StatusCode::BAD_REQUEST,
                        );
                    }
                },
                None => None,
            };
            ProviderConfig {
                id: id.clone(),
                name: id.clone(),
                provider_type: body.provider_type.unwrap_or(ProviderType::Custom),
                base_url: normalize_provider_base_url(raw_url),
                api_key,
                models: body
                    .models
                    .into_iter()
                    .map(|m| m.trim().to_string())
                    .filter(|m| !m.is_empty())
                    .collect(),
                enabled: true,
                priority: 10,
                capabilities: Default::default(),
                use_as: None,
            }
        }
        None => {
            return json_response(
                serde_json::json!({"error": "Provider not found"}),
                StatusCode::NOT_FOUND,
            )
        }
    };

    let model = body
        .model
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .or_else(|| provider.models.first().cloned())
        .unwrap_or_default();
    if provider.base_url.is_empty() || model.is_empty() {
        return json_response(
            serde_json::json!({"error": "provider needs a base_url and at least one model"}),
            StatusCode::BAD_REQUEST,
        );
    }
    match probe_provider(&state.http_client, &provider, &model).await {
        Ok((_, answer)) => json_response(
            serde_json::json!({"status": "ok", "model": model, "answer": answer}),
            StatusCode::OK,
        ),
        Err((status, body)) => json_response(body, status),
    }
}

pub async fn update_provider(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Path(id): Path<String>,
    Json(update): Json<ProviderUpdate>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let Some(mut provider) = state
        .runtime
        .read()
        .await
        .providers
        .iter()
        .find(|p| p.id == id)
        .cloned()
    else {
        return json_response(
            serde_json::json!({"error": "Provider not found"}),
            StatusCode::NOT_FOUND,
        );
    };

    if let Some(v) = update.name {
        provider.name = v;
    }
    if let Some(pt) = update.provider_type {
        provider.provider_type = pt;
    }
    if let Some(v) = update.base_url {
        if !is_http_url(&v) {
            return json_response(
                serde_json::json!({"error": "base_url must start with http:// or https://"}),
                StatusCode::BAD_REQUEST,
            );
        }
        provider.base_url = normalize_provider_base_url(&v);
    }
    if let Some(ref k) = update.api_key {
        match normalize_api_key_input(k) {
            Ok(Some(v)) => provider.api_key = Some(v),
            Ok(None) => provider.api_key = None,
            Err(msg) => {
                return json_response(serde_json::json!({"error": msg}), StatusCode::BAD_REQUEST);
            }
        }
    }
    if let Some(v) = update.models {
        let cleaned: Vec<String> = v
            .into_iter()
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty())
            .collect();
        if cleaned.is_empty() {
            return json_response(
                serde_json::json!({"error": "At least one model is required"}),
                StatusCode::BAD_REQUEST,
            );
        }
        provider.models = cleaned;
    }
    if let Some(v) = update.enabled {
        provider.enabled = v;
    }
    if let Some(v) = update.use_as {
        match crate::registry::canonical_role(&v) {
            Some(r) if matches!(r, "main" | "auxiliary") => provider.use_as = Some(r.to_string()),
            Some(r) => {
                return json_response(
                    serde_json::json!({"error": format!(
                        "providers back the main/auxiliary chat roles only (got '{}')",
                        r
                    )}),
                    StatusCode::BAD_REQUEST,
                )
            }
            None => {
                return json_response(
                    serde_json::json!({"error": "use_as must be main or auxiliary"}),
                    StatusCode::BAD_REQUEST,
                )
            }
        }
    }

    // Save first, then reconcile the pool — a failed write must not leave the
    // registry pointing at a configuration that was never stored.
    if let Err(e) = state.db.save_provider(&provider) {
        return json_response(
            serde_json::json!({"error": format!("Failed to save: {}", e)}),
            StatusCode::INTERNAL_SERVER_ERROR,
        );
    }
    sync_provider_node(&state, &provider).await;
    {
        let mut rt = state.runtime.write().await;
        rt.providers.retain(|p| p.id != provider.id);
        rt.providers.push(provider.clone());
    }
    json_response(
        serde_json::json!({"status": "ok", "provider": provider_view(&provider)}),
        StatusCode::OK,
    )
}

/// Adds or withdraws the registry node that makes a provider reachable, and
/// keeps its model name in step with the stored list.
///
/// The single source of truth for the provider ⇄ registry relationship: called
/// by `add_provider`, `update_provider` and the boot-time restore alike. The
/// restore path used to register unconditionally, which resurrected a provider
/// the operator had explicitly disabled — the setting looked persisted right up
/// until the next gateway restart put it back into the pool.
pub async fn sync_provider_node(state: &Arc<GatewayState>, provider: &ProviderConfig) {
    let node_id = format!("provider-{}", provider.id);
    let role = match provider
        .use_as
        .as_deref()
        .and_then(crate::registry::canonical_role)
    {
        Some(r) => r.to_string(),
        None => {
            let mut reg = state.registry.write().await;
            while reg.remove_id(&node_id).is_some() {}
            return;
        }
    };
    if !provider.enabled {
        let mut reg = state.registry.write().await;
        while reg.remove_id(&node_id).is_some() {}
        return;
    }
    let Some(model) = provider.models.first().cloned() else {
        let mut reg = state.registry.write().await;
        while reg.remove_id(&node_id).is_some() {}
        return;
    };
    let resolved_base = resolve_provider_url(&provider.base_url);
    let endpoint = provider_endpoint_url(&provider.provider_type, &resolved_base);
    let register = RegisterUpstreamRequest {
        endpoint_url: Some(endpoint),
        // Pass `Some("")` when cleared so `upsert` overwrites and clears any
        // previously stored token instead of retaining the old key.
        bearer_token: Some(provider.api_key.clone().unwrap_or_default()),
        id: Some(node_id.clone()),
        label: Some(provider.name.clone()),
        provider: Some(provider.provider_type.as_str().to_string()),
        model: Some(model),
        enabled: Some(true),
        ..Default::default()
    };
    let mut reg = state.registry.write().await;
    // If role (`use_as`) changed (e.g. main <-> auxiliary), remove the old
    // role's node first so no ghost duplicate stays behind in the old pool.
    if reg.get(&node_id).is_some_and(|n| n.role != role) {
        while reg.remove_id(&node_id).is_some() {}
    }
    reg.upsert(&role, register);
}

pub async fn delete_provider(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let existed = {
        let mut rt = state.runtime.write().await;
        let before = rt.providers.len();
        rt.providers.retain(|p| p.id != id);
        rt.providers.len() < before
    };
    if !existed {
        return json_response(
            serde_json::json!({"error": "Provider not found"}),
            StatusCode::NOT_FOUND,
        );
    }
    state.db.delete_provider(&id);
    // The registry node created when the provider was added has its own id and
    // was never tied to the provider row, so deleting the provider used to leave
    // a live node in the pool pointing at a removed provider — traffic kept
    // going to it until the gateway restarted.
    {
        let mut reg = state.registry.write().await;
        while reg.remove_id(&format!("provider-{}", id)).is_some() {}
    }
    // Re-persist upstreams cleanly (with `provider-*` filtered out) so a
    // previously stored `provider-*` row in SQLite `upstreams` can never
    // resurrect the deleted provider on restart.
    persist_upstream_registry(&state).await;
    json_response(
        serde_json::json!({"status": "deleted", "id": id}),
        StatusCode::OK,
    )
}

// ============================================================================
// EXTRACTION ENDPOINT  (/v1/extraction)
// ============================================================================

pub async fn extraction_completions(
    State(state): State<Arc<GatewayState>>,
    req: Request<Body>,
) -> Response {
    let request_headers = req.headers().clone();
    let body_bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return json_response(
                serde_json::json!({
                    "error": { "message": "Invalid request body", "type": "proxy_error", "code": 400 }
                }),
                StatusCode::BAD_REQUEST,
            );
        }
    };

    let json: ChatCompletionRequest = match serde_json::from_slice(&body_bytes) {
        Ok(j) => j,
        Err(_) => {
            return json_response(
                serde_json::json!({
                    "error": { "message": "Invalid JSON", "type": "proxy_error", "code": 400 }
                }),
                StatusCode::BAD_REQUEST,
            );
        }
    };

    let is_streaming = json.stream.unwrap_or(false);

    match state
        .route_extraction(json, is_streaming, &request_headers)
        .await
    {
        Ok((hdrs, body)) => {
            let mut response = Response::new(body);
            *response.headers_mut() = hdrs;
            response
        }
        Err(e) => {
            let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_GATEWAY);
            json_response(
                serde_json::json!({
                    "error": {
                        "message": e.context,
                        "type": if e.unreachable { "extraction_backend_unavailable" } else { "extraction_backend_error" },
                        "backend": e.backend,
                        "param": serde_json::Value::Null,
                        "code": status.as_u16()
                    }
                }),
                status,
            )
        }
    }
}

pub async fn list_extraction_backends(State(state): State<Arc<GatewayState>>) -> Response {
    let backends = state.extraction_backends.read().await;
    // Redact secrets: never echo full API keys back out.
    let masked: Vec<serde_json::Value> = backends
        .iter()
        .map(|b| {
            let mut v = serde_json::to_value(b).unwrap_or(serde_json::Value::Null);
            if let Some(obj) = v.as_object_mut() {
                if let Some(Some(key)) = obj.get("api_key").map(|k| k.as_str().map(String::from)) {
                    let tail: String = key
                        .chars()
                        .rev()
                        .take(4)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    obj.insert(
                        "api_key".to_string(),
                        serde_json::Value::String(format!("***{tail}")),
                    );
                }
            }
            v
        })
        .collect();
    json_response(serde_json::json!({ "backends": masked }), StatusCode::OK)
}

// ---------------------------------------------------------------------------
// Dynamic upstream registry API (admin; guarded by CASCADE_ADMIN_KEY or MD5 session)
// ---------------------------------------------------------------------------

pub fn admin_auth_configured(state: &GatewayState) -> bool {
    state.config.admin_key.is_some() || state.config.admin_password_md5.is_some()
}

pub fn admin_authorized(state: &GatewayState, headers: &axum::http::HeaderMap) -> bool {
    if let Some(expected) = state.config.admin_key.as_deref() {
        let key_ok = headers
            .get("x-cascade-admin-key")
            .and_then(|v| v.to_str().ok())
            .map(|v| crate::auth::ct_eq(v.as_bytes(), expected.as_bytes()))
            .unwrap_or(false);
        if key_ok {
            return true;
        }
    }
    state.admin_sessions.validate_headers(headers).is_some()
}

/// True when a mutating route must be rejected: fail closed whenever admin auth
/// is not configured OR the request did not present a valid admin key or session
/// cookie (matches `main.rs` "admin API endpoints are disabled until configured").
pub fn admin_forbidden(state: &GatewayState, headers: &axum::http::HeaderMap) -> bool {
    !admin_auth_configured(state) || !admin_authorized(state, headers)
}

/// Route-level guard for the mutating dashboard/pipeline endpoints. Runs
/// before body extraction, so an unauthenticated request is rejected with
/// 403 even when its payload is malformed.
pub async fn require_admin(
    State(state): State<Arc<GatewayState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if admin_forbidden(&state, req.headers()) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    next.run(req).await
}

/// Standalone console read-guard: when `CASCADE_STANDALONE=true` and admin auth
/// is configured (`CASCADE_ADMIN_PASSWORD_MD5` or `CASCADE_ADMIN_KEY`), console
/// read endpoints require an authenticated session cookie or `x-cascade-admin-key`,
/// returning `401 Unauthorized` so the UI cleanly re-opens `#auth-gate`.
pub async fn require_standalone_session(
    State(state): State<Arc<GatewayState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if state.config.standalone
        && admin_auth_configured(&state)
        && !admin_authorized(&state, req.headers())
    {
        return json_response(
            serde_json::json!({"error": "authentication required"}),
            StatusCode::UNAUTHORIZED,
        );
    }
    next.run(req).await
}

fn percent_decode_query_val(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Standalone client API-key guard: when `CASCADE_STANDALONE=true` and
/// `CASCADE_API_KEY` is configured, `/v1/*` and `/extraction/v1/*` require a
/// matching Bearer token, `x-api-key`, `?api_key=` query param (strictly on
/// `/v1/realtime` for browser WebSockets), or a logged-in admin session.
pub async fn require_standalone_api_key(
    State(state): State<Arc<GatewayState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if state.config.standalone {
        if let Some(expected) = state.config.service_api_key.as_deref() {
            let headers = req.headers();
            let bearer_ok = headers
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|raw| {
                    let trimmed = raw.trim();
                    if trimmed.len() > 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                        Some(trimmed[7..].trim())
                    } else {
                        None
                    }
                })
                .is_some_and(|tok| crate::auth::ct_eq(tok.as_bytes(), expected.as_bytes()));
            let x_api_key_ok = headers
                .get("x-api-key")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|tok| crate::auth::ct_eq(tok.trim().as_bytes(), expected.as_bytes()));
            let is_realtime = req.uri().path().trim_end_matches('/') == "/v1/realtime";
            let query_ok = is_realtime
                && req
                    .uri()
                    .query()
                    .and_then(|q| {
                        q.split('&')
                            .filter_map(|p| p.split_once('='))
                            .find(|(k, _)| *k == "api_key")
                            .map(|(_, v)| percent_decode_query_val(v))
                    })
                    .is_some_and(|tok| crate::auth::ct_eq(tok.as_bytes(), expected.as_bytes()));
            let session_ok = admin_authorized(&state, headers);

            if !(bearer_ok || x_api_key_ok || query_ok || session_ok) {
                return json_response(
                    serde_json::json!({
                        "error": {
                            "message": "Invalid or missing API key",
                            "type": "authentication_error",
                            "code": 401
                        }
                    }),
                    StatusCode::UNAUTHORIZED,
                );
            }
        }
    }
    next.run(req).await
}

fn request_is_https(headers: &axum::http::HeaderMap) -> bool {
    headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(',').next())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("https"))
}

pub async fn auth_status(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    let session_user = state.admin_sessions.validate_headers(&headers);
    let key_authed = state.config.admin_key.as_deref().is_some_and(|expected| {
        headers
            .get("x-cascade-admin-key")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| crate::auth::ct_eq(v.as_bytes(), expected.as_bytes()))
    });
    let (authenticated, username, auth_method) = if let Some(user) = session_user {
        (
            true,
            serde_json::Value::String(user),
            serde_json::json!("session"),
        )
    } else if key_authed {
        (
            true,
            serde_json::json!("admin-key"),
            serde_json::json!("admin_key"),
        )
    } else {
        (false, serde_json::Value::Null, serde_json::Value::Null)
    };
    json_response(
        serde_json::json!({
            "standalone": state.config.standalone,
            "login_enabled": state.config.admin_password_md5.is_some(),
            "admin_key_configured": state.config.admin_key.is_some(),
            "auth_configured": admin_auth_configured(&state),
            "authenticated": authenticated,
            "username": username,
            "auth_method": auth_method,
        }),
        StatusCode::OK,
    )
}

#[derive(serde::Deserialize)]
pub struct AuthLoginBody {
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default)]
    pub password: Option<String>,
    #[serde(default)]
    pub admin_key: Option<String>,
}

pub async fn auth_login(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Json(body): Json<AuthLoginBody>,
) -> Response {
    if !admin_auth_configured(&state) {
        return json_response(
            serde_json::json!({
                "error": "Admin login is not configured (set CASCADE_ADMIN_PASSWORD_MD5 or CASCADE_ADMIN_KEY in .env)"
            }),
            StatusCode::SERVICE_UNAVAILABLE,
        );
    }
    if !state.admin_sessions.check_rate_limit() {
        return json_response(
            serde_json::json!({"error": "Too many failed login attempts, please wait a minute"}),
            StatusCode::TOO_MANY_REQUESTS,
        );
    }
    let secure = request_is_https(&headers);

    if let Some(password) = body.password.as_deref() {
        if let Some(expected_md5) = state.config.admin_password_md5.as_deref() {
            let username = body.username.as_deref().unwrap_or("").trim();
            let user_ok =
                crate::auth::ct_eq(username.as_bytes(), state.config.admin_user.as_bytes());
            let digest = crate::auth::md5_hex(password.as_bytes());
            let pass_ok = crate::auth::ct_eq(digest.as_bytes(), expected_md5.as_bytes());
            if user_ok && pass_ok {
                let token = state.admin_sessions.create(
                    &state.config.admin_user,
                    Duration::from_secs(state.config.session_ttl_secs),
                );
                let cookie = crate::auth::session_cookie_header(
                    &token,
                    state.config.session_ttl_secs,
                    secure,
                );
                let mut resp = json_response(
                    serde_json::json!({
                        "ok": true,
                        "username": state.config.admin_user,
                    }),
                    StatusCode::OK,
                );
                if let Ok(val) = HeaderValue::from_str(&cookie) {
                    resp.headers_mut()
                        .insert(axum::http::header::SET_COOKIE, val);
                }
                return resp;
            }
        }
        state.admin_sessions.record_failure();
        return json_response(
            serde_json::json!({"error": "Invalid username or password"}),
            StatusCode::UNAUTHORIZED,
        );
    }

    if let Some(provided_key) = body
        .admin_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(expected_key) = state.config.admin_key.as_deref() {
            if crate::auth::ct_eq(provided_key.as_bytes(), expected_key.as_bytes()) {
                let token = state
                    .admin_sessions
                    .create("admin", Duration::from_secs(state.config.session_ttl_secs));
                let cookie = crate::auth::session_cookie_header(
                    &token,
                    state.config.session_ttl_secs,
                    secure,
                );
                let mut resp = json_response(
                    serde_json::json!({
                        "ok": true,
                        "username": "admin",
                    }),
                    StatusCode::OK,
                );
                if let Ok(val) = HeaderValue::from_str(&cookie) {
                    resp.headers_mut()
                        .insert(axum::http::header::SET_COOKIE, val);
                }
                return resp;
            }
        }
        state.admin_sessions.record_failure();
        return json_response(
            serde_json::json!({"error": "Invalid admin key"}),
            StatusCode::UNAUTHORIZED,
        );
    }

    json_response(
        serde_json::json!({
            "error": "Missing credentials (provide username/password or admin_key)"
        }),
        StatusCode::BAD_REQUEST,
    )
}

pub async fn auth_logout(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    if let Some(token) = crate::auth::AdminSessionStore::extract_cookie(&headers) {
        state.admin_sessions.revoke(&token);
    }
    let cookie = crate::auth::clear_cookie_header(request_is_https(&headers));
    let mut resp = json_response(serde_json::json!({"ok": true}), StatusCode::OK);
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut()
            .insert(axum::http::header::SET_COOKIE, val);
    }
    resp
}

#[derive(serde::Deserialize)]
pub struct DiscoverProviderBody {
    pub base_url: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(
        default,
        deserialize_with = "crate::types::deserialize_optional_provider_type"
    )]
    pub provider_type: Option<ProviderType>,
}

enum DiscoverAuth {
    Bearer,
    Anthropic,
    GeminiNative,
}

/// Gateway-native OpenAI/Ollama/Anthropic/Gemini model discovery used by
/// standalone provider setup (replaces GPU-provisioner `external-llms/discover`
/// when absent).
pub async fn discover_provider_models(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Json(body): Json<DiscoverProviderBody>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let raw = body.base_url.trim().trim_end_matches('/');
    if !is_http_url(raw) {
        return json_response(
            serde_json::json!({"ok": false, "error": "base_url must start with http:// or https://"}),
            StatusCode::BAD_REQUEST,
        );
    }
    let normalized = normalize_provider_base_url(raw);
    let probe_base = resolve_provider_url(&normalized);
    let probe_lower = probe_base.to_ascii_lowercase();

    let is_anthropic = matches!(body.provider_type, Some(ProviderType::Anthropic))
        || probe_lower.contains("api.anthropic.com");
    let is_gemini = matches!(body.provider_type, Some(ProviderType::Gemini))
        || probe_lower.contains("generativelanguage.googleapis.com");

    let mut candidates: Vec<(String, DiscoverAuth)> = Vec::new();
    if is_anthropic {
        candidates.push((anthropic_models_url(&probe_base), DiscoverAuth::Anthropic));
    } else if is_gemini {
        if probe_lower.ends_with("/openai") {
            candidates.push((format!("{}/models", probe_base), DiscoverAuth::Bearer));
        } else if probe_lower.ends_with("/v1beta") || probe_lower.ends_with("/v1") {
            candidates.push((
                format!("{}/openai/models", probe_base),
                DiscoverAuth::Bearer,
            ));
            candidates.push((format!("{}/models", probe_base), DiscoverAuth::GeminiNative));
        } else {
            candidates.push((
                format!("{}/v1beta/openai/models", probe_base),
                DiscoverAuth::Bearer,
            ));
            candidates.push((
                format!("{}/v1beta/models", probe_base),
                DiscoverAuth::GeminiNative,
            ));
        }
    } else if probe_lower.ends_with("/v1") || probe_lower.ends_with("/openai") {
        candidates.push((format!("{}/models", probe_base), DiscoverAuth::Bearer));
    } else {
        candidates.push((format!("{}/v1/models", probe_base), DiscoverAuth::Bearer));
        candidates.push((format!("{}/models", probe_base), DiscoverAuth::Bearer));
        candidates.push((format!("{}/api/tags", probe_base), DiscoverAuth::Bearer));
    }

    let api_key = body
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty());

    let mut last_error = String::from("no models endpoint responded");
    for (probe_url, auth_kind) in candidates {
        let mut req = state
            .http_client
            .get(&probe_url)
            .timeout(Duration::from_secs(15));
        match auth_kind {
            DiscoverAuth::Anthropic => {
                req = req.header("anthropic-version", "2023-06-01");
                if let Some(key) = api_key {
                    req = req.header("x-api-key", key);
                }
            }
            DiscoverAuth::GeminiNative => {
                if let Some(key) = api_key {
                    req = req.header("x-goog-api-key", key);
                }
            }
            DiscoverAuth::Bearer => {
                if let Some(key) = api_key {
                    req = req.bearer_auth(key);
                }
            }
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                match resp.json::<serde_json::Value>().await {
                    Ok(val) => {
                        let mut ids: Vec<String> = val
                            .get("data")
                            .and_then(|d| d.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|item| {
                                        item.get("id").and_then(|v| v.as_str()).map(String::from)
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        if ids.is_empty() {
                            ids = val
                                .get("models")
                                .and_then(|m| m.as_array())
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|item| {
                                            item.get("id")
                                                .or_else(|| item.get("name"))
                                                .or_else(|| item.get("model"))
                                                .and_then(|v| v.as_str())
                                                .map(|s| {
                                                    s.strip_prefix("models/")
                                                        .unwrap_or(s)
                                                        .to_string()
                                                })
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                        }
                        if !ids.is_empty() {
                            let models: Vec<serde_json::Value> = ids
                                .into_iter()
                                .map(|id| serde_json::json!({"id": id, "kind": serde_json::Value::Null}))
                                .collect();
                            return json_response(
                                serde_json::json!({
                                    "ok": true,
                                    "base_url": normalized,
                                    "models": models,
                                }),
                                StatusCode::OK,
                            );
                        }
                        last_error = format!("{} returned an empty model list", probe_url);
                    }
                    Err(e) => {
                        last_error = format!("invalid JSON from {}: {}", probe_url, e);
                    }
                }
            }
            Ok(resp) => {
                last_error = format!("{} returned HTTP {}", probe_url, resp.status());
            }
            Err(e) => {
                last_error = format!("{} unreachable: {}", probe_url, e);
            }
        }
    }

    json_response(
        serde_json::json!({"ok": false, "base_url": normalized, "error": last_error}),
        StatusCode::BAD_GATEWAY,
    )
}

fn mask_bearer(b: &Option<String>) -> Option<String> {
    b.as_deref().filter(|k| !k.is_empty()).map(|k| {
        let tail: String = k
            .chars()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("***{tail}")
    })
}

async fn persist_upstream_registry(state: &Arc<GatewayState>) {
    // Skip `provider-*` nodes: the `providers` table is their source of truth
    // and boot restores them via `sync_provider_node`.
    let nodes: Vec<_> = state
        .registry
        .read()
        .await
        .nodes()
        .into_iter()
        .filter(|n| !n.id.starts_with("provider-"))
        .cloned()
        .collect();
    if let Err(e) = state.db.save_upstreams(&nodes) {
        warn!("Could not persist upstream registry: {}", e);
    }
}

/// Public JSON view of a node — never leaks the bearer token.
fn node_view(node: &crate::registry::UpstreamNode) -> serde_json::Value {
    let mut v = serde_json::to_value(node).unwrap_or(serde_json::Value::Null);
    if let Some(obj) = v.as_object_mut() {
        let has_token = node.bearer_token.as_deref().is_some_and(|t| !t.is_empty());
        obj.insert("bearer_set".into(), serde_json::json!(has_token));
        obj.insert(
            "bearer_masked".into(),
            serde_json::json!(mask_bearer(&node.bearer_token)),
        );
    }
    v
}

pub async fn list_upstreams(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    if !admin_authorized(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let registry = state.registry.read().await;
    // Backward-compatible flat view (first node per role) alongside the pool.
    let overrides: serde_json::Map<String, serde_json::Value> = crate::registry::ROLES
        .iter()
        .filter_map(|role| {
            registry
                .nodes()
                .into_iter()
                .find(|n| n.role == *role)
                .map(|n| (role.to_string(), serde_json::json!({"url": n.endpoint_url})))
        })
        .collect();
    json_response(
        serde_json::json!({
            "roles": crate::registry::ROLES,
            "role_catalog": crate::registry::role_catalog(),
            "overrides": overrides,
            "nodes": registry.nodes().iter().map(|n| node_view(n)).collect::<Vec<_>>(),
            "strategy": registry.strategy(),
            "defaults": {
                "main": state.config.large_text_url,
                "auxiliary": state.config.small_mllm_url,
                "vision": state.config.ocr_server_url,
                "ocr": state.config.ocr_server_url,
                "image": state.config.image_generation_url,
                "embeddings": state.config.embeddings_url,
                "rag_worker": null,
            }
        }),
        StatusCode::OK,
    )
}

pub async fn put_upstream(
    State(state): State<Arc<GatewayState>>,
    Path(role): Path<String>,
    headers: axum::http::HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if !admin_authorized(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let role = match crate::registry::canonical_role(&role) {
        Some(r) => r.to_string(),
        None => {
            return json_response(
                serde_json::json!({"error": format!("role must be one of {}", crate::registry::ROLES.join("|"))}),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    let req: RegisterUpstreamRequest = match serde_json::from_value(body) {
        Ok(r) => r,
        Err(e) => {
            return json_response(
                serde_json::json!({"error": format!("invalid payload: {}", e)}),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    let url = match req.endpoint_url.as_deref() {
        Some(u) if u.starts_with("http://") || u.starts_with("https://") => u.to_string(),
        _ => {
            return json_response(
                serde_json::json!({"error": "endpoint_url must be http(s)"}),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    let host_gateway =
        std::env::var("CASCADE_HOST_GATEWAY").is_ok_and(|v| v.eq_ignore_ascii_case("true"));
    let url = crate::registry::resolve_host_gateway_url(&url, host_gateway);
    let url = crate::registry::normalize_endpoint_url(&role, &url);
    let health_url = req
        .health_url
        .as_deref()
        .map(|u| crate::registry::resolve_host_gateway_url(u, host_gateway));
    let req = RegisterUpstreamRequest {
        endpoint_url: Some(url),
        health_url,
        ..req
    };

    let result = state.registry.write().await.upsert(&role, req);
    persist_upstream_registry(&state).await;
    info!(
        "UPSTREAM_PUT: role={} id={} created={}",
        role, result.node.id, result.created
    );
    json_response(
        serde_json::json!({
            "status": "ok",
            "role": role,
            "created": result.created,
            "node": node_view(&result.node),
        }),
        if result.created {
            StatusCode::CREATED
        } else {
            StatusCode::OK
        },
    )
}

pub async fn delete_upstream(
    State(state): State<Arc<GatewayState>>,
    Path(role): Path<String>,
    headers: axum::http::HeaderMap,
    axum::extract::Query(query): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    if !admin_authorized(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let role = match crate::registry::canonical_role(&role) {
        Some(r) => r.to_string(),
        None => {
            return json_response(
                serde_json::json!({"error": format!("role must be one of {}", crate::registry::ROLES.join("|"))}),
                StatusCode::BAD_REQUEST,
            )
        }
    };
    // `?id=` targets a single node; without it the whole role pool is cleared.
    if let Some(id) = query.get("id") {
        let belongs = state
            .registry
            .read()
            .await
            .get(id)
            .is_some_and(|n| n.role == role);
        if !belongs {
            return json_response(
                serde_json::json!({"error": "node not found for this role"}),
                StatusCode::NOT_FOUND,
            );
        }
        let removed = state.registry.write().await.remove_id(id);
        persist_upstream_registry(&state).await;
        return match removed {
            Some(n) if n.role == role => json_response(
                serde_json::json!({"status": "cleared", "id": id}),
                StatusCode::OK,
            ),
            _ => json_response(
                serde_json::json!({"error": "node not found for this role"}),
                StatusCode::NOT_FOUND,
            ),
        };
    }
    let removed = state.registry.write().await.remove_role(&role);
    persist_upstream_registry(&state).await;
    info!("UPSTREAM_DELETE: role={} removed={}", role, removed);
    json_response(
        serde_json::json!({"status": "cleared", "removed": removed}),
        StatusCode::OK,
    )
}

async fn set_node_active(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    headers: axum::http::HeaderMap,
    active: bool,
) -> Response {
    if !admin_authorized(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let found = state.registry.read().await.get(&id).is_some();
    if !found {
        return json_response(
            serde_json::json!({"error": format!("node '{}' not found", id)}),
            StatusCode::NOT_FOUND,
        );
    }
    state.registry.write().await.set_active(&id, active);
    persist_upstream_registry(&state).await;
    info!("NODE_TOGGLE: id={} active={}", id, active);
    json_response(
        serde_json::json!({"status": "ok", "id": id, "active": active}),
        StatusCode::OK,
    )
}

pub async fn activate_node(
    state: State<Arc<GatewayState>>,
    path: Path<String>,
    headers: axum::http::HeaderMap,
) -> Response {
    set_node_active(state, path, headers, true).await
}

pub async fn deactivate_node(
    state: State<Arc<GatewayState>>,
    path: Path<String>,
    headers: axum::http::HeaderMap,
) -> Response {
    set_node_active(state, path, headers, false).await
}

/// Pool status for admins/UI: nodes incl. health, latency stats and cloud
/// cost badges, plus effective strategy and static defaults.
pub async fn admin_upstreams(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    if !admin_authorized(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let registry = state.registry.read().await;
    let mut active_roles = serde_json::Map::new();
    for role in crate::registry::ROLES {
        active_roles.insert(
            role.to_string(),
            serde_json::json!(registry.has_active(role)),
        );
    }
    json_response(
        serde_json::json!({
            "roles": crate::registry::ROLES,
            "role_catalog": crate::registry::role_catalog(),
            "active_roles": active_roles,
            "strategy": registry.strategy(),
            "nodes": registry.nodes().iter().map(|n| node_view(n)).collect::<Vec<_>>(),
            "defaults": {
                "main": state.config.large_text_url,
                "auxiliary": state.config.small_mllm_url,
                "vision": state.config.ocr_server_url,
                "ocr": state.config.ocr_server_url,
                "image": state.config.image_generation_url,
                "embeddings": state.config.embeddings_url,
                "video": state.config.video_generation_url,
            },
            "health": {
                "interval_secs": state.config.health_interval_secs,
                "failure_threshold": state.config.health_failure_threshold,
                "timeout_secs": state.config.health_timeout_secs,
            }
        }),
        StatusCode::OK,
    )
}

/// Triggers an immediate health sweep over all registered nodes.
pub async fn probe_upstreams(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    if !admin_authorized(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(
            state.config.health_timeout_secs,
        ))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    crate::registry::run_health_sweep(&state, &client).await;
    let registry = state.registry.read().await;
    json_response(
        serde_json::json!({
            "status": "ok",
            "nodes": registry.nodes().iter().map(|n| node_view(n)).collect::<Vec<_>>(),
        }),
        StatusCode::OK,
    )
}

/// Refreshes model names from all registered upstream nodes by calling
/// `/v1/models` on each node's base URL and updating the registry.
pub async fn refresh_models_upstreams(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    if !admin_authorized(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(
            state.config.health_timeout_secs,
        ))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let nodes: Vec<UpstreamNode> = {
        let registry = state.registry.read().await;
        registry.nodes().into_iter().cloned().collect()
    };

    let fetch_futs = nodes.into_iter().map(|node| {
        let client = client.clone();
        async move {
            if node.provider.as_deref() == Some("pollinations") {
                return (node, Ok(Vec::new()));
            }
            let base_url = crate::registry::origin_of(&node.endpoint_url);
            let is_anthropic = node.provider.as_deref() == Some("anthropic");
            let url = if is_anthropic {
                anthropic_models_url(&base_url)
            } else {
                format!("{}/v1/models", base_url)
            };
            let mut req = client.get(&url);
            if is_anthropic {
                req = req.header("anthropic-version", "2023-06-01");
                if let Some(token) = node.bearer_token.as_deref().filter(|t| !t.is_empty()) {
                    req = req.header("x-api-key", token);
                }
            } else if let Some(token) = node.bearer_token.as_deref().filter(|t| !t.is_empty()) {
                req = req.bearer_auth(token);
            }
            let res = match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    match resp.json::<serde_json::Value>().await {
                        Ok(val) => {
                            let ids = extract_raw_model_ids(&val);
                            if ids.is_empty() {
                                Err(format!(
                                    "{} ({}): no model id in response",
                                    node.id, node.role
                                ))
                            } else {
                                Ok(ids)
                            }
                        }
                        Err(e) => Err(format!("{} ({}): parse error: {}", node.id, node.role, e)),
                    }
                }
                Ok(resp) => Err(format!(
                    "{} ({}): HTTP {}",
                    node.id,
                    node.role,
                    resp.status()
                )),
                Err(e) => Err(format!(
                    "{} ({}): connection error: {}",
                    node.id, node.role, e
                )),
            };
            (node, res)
        }
    });

    let results = futures_util::future::join_all(fetch_futs).await;

    let mut updated = 0;
    let mut errors = Vec::new();
    for (node, res) in results {
        match res {
            Ok(ids) if ids.is_empty() => {}
            Ok(ids) => {
                let target_model: Option<String> = match node
                    .model
                    .as_deref()
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                {
                    None => Some(ids[0].clone()),
                    Some(existing) => {
                        if ids.iter().any(|id| id == existing) {
                            None
                        } else {
                            // Repair legacy stripped ids (e.g. `Llama-3.3-70B` -> `meta-llama/Llama-3.3-70B`)
                            // while preserving distinct operator-chosen model ids.
                            ids.iter()
                                .find(|id| pretty_model_name(id) == existing)
                                .cloned()
                        }
                    }
                };
                if let Some(new_model) = target_model {
                    state
                        .registry
                        .write()
                        .await
                        .update_model(&node.role, &node.id, &new_model);
                    updated += 1;
                    info!(
                        "MODEL_REFRESH: role={} id={} model={}",
                        node.role, node.id, new_model
                    );
                }
            }
            Err(err) => errors.push(err),
        }
    }

    if updated > 0 {
        persist_upstream_registry(&state).await;
    }

    let registry = state.registry.read().await;
    json_response(
        serde_json::json!({
            "status": "ok",
            "updated": updated,
            "errors": errors,
            "nodes": registry.nodes().iter().map(|n| node_view(n)).collect::<Vec<_>>(),
        }),
        StatusCode::OK,
    )
}

pub async fn rag_extract(State(state): State<Arc<GatewayState>>, req: Request<Body>) -> Response {
    let content_type = req
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    let body_bytes = match req.into_body().collect().await {
        Ok(b) => b.to_bytes(),
        Err(_) => {
            return json_response(
                serde_json::json!({
                    "error": { "message": "Invalid request body", "type": "proxy_error", "code": 400 }
                }),
                StatusCode::BAD_REQUEST,
            );
        }
    };

    match state
        .route_rag_extract(content_type.as_deref(), body_bytes)
        .await
    {
        Ok((hdrs, body, _node_id)) => {
            let mut response = Response::new(body);
            *response.headers_mut() = hdrs;
            response
        }
        Err(e) => {
            let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_GATEWAY);
            json_response(
                serde_json::json!({
                    "error": {
                        "message": e.context,
                        "type": if e.unreachable { "rag_worker_unavailable" } else { "rag_worker_error" },
                        "backend": e.backend,
                        "param": serde_json::Value::Null,
                        "code": status.as_u16()
                    }
                }),
                status,
            )
        }
    }
}

/// Everything the UI needs for one coherent header render, in one round trip.
///
/// The old dashboard assembled its header from three independent endpoints on a
/// 5-second timer, so a partial outage left a mixture of live numbers and `—`
/// with no indication which was which. One payload means one atomic snapshot and
/// one place to report "could not load".
///
/// Deliberately *excludes* per-node details: those carry endpoints and token
/// state and stay behind the admin guard (`admin_upstreams`).
pub async fn overview(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
) -> Response {
    let metrics = dashboard_metrics(&state);
    let rt = state.runtime.read().await;
    let (providers_total, providers_enabled, providers_with_key) = {
        let p = &rt.providers;
        (
            p.len(),
            p.iter().filter(|x| x.enabled).count(),
            p.iter().filter(|x| x.api_key.is_some()).count(),
        )
    };
    let (routing_strategy, node_count, active_nodes, roles) = {
        let registry = state.registry.read().await;
        let nodes = registry.nodes();
        let mut roles = serde_json::Map::new();
        for role in crate::registry::ROLES {
            let pool: Vec<_> = nodes.iter().filter(|n| n.role == *role).collect();
            roles.insert(
                role.to_string(),
                serde_json::json!({
                    "total": pool.len(),
                    "active": pool.iter().filter(|n| n.active).count(),
                    "healthy": pool.iter().filter(|n| n.active && n.healthy).count(),
                    "serving": registry.has_active(role),
                }),
            );
        }
        (
            registry.strategy().to_string(),
            nodes.len(),
            nodes.iter().filter(|n| n.active && n.healthy).count(),
            roles,
        )
    };
    drop(rt);

    let ocr_target = state.config.docling_url.as_deref().or_else(|| {
        state
            .config
            .ocr_discovery_enabled
            .then_some(state.config.ocr_server_url.as_str())
    });

    let emb_target = (!state.config.embeddings_url.trim().is_empty()
        && (!state.config.standalone || state.config.embeddings_url != "http://embeddings:8801"))
        .then_some(state.config.embeddings_url.as_str());

    // Health is derived from the same probes /health uses — one definition of
    // "degraded", reused by the compose healthcheck and by this header.
    let (large_up, small_up, ocr_up, emb_up) = tokio::join!(
        probe_origin(&state.http_client, &state.config.large_text_url),
        probe_origin(&state.http_client, &state.config.small_mllm_url),
        async {
            match ocr_target {
                Some(url) => Some(probe_origin(&state.http_client, url).await),
                None => None,
            }
        },
        async {
            match emb_target {
                Some(url) => Some(probe_origin(&state.http_client, url).await),
                None => None,
            }
        },
    );

    let (configured, reachable) = match &state.config.provisioner_url {
        Some(url) => (true, crate::provisioner::reachable(&state, url).await),
        None => (false, false),
    };

    json_response(
        serde_json::json!({
            "status": if large_up || small_up || active_nodes > 0 { "ok" } else { "degraded" },
            "standalone": state.config.standalone,
            "port": state.config.listen_port,
            "uptime_seconds": state.start_time.elapsed().as_secs(),
            "inference_reachable": large_up,
            "auxiliary_reachable": small_up,
            "ocr_reachable": ocr_up,
            "embeddings_reachable": emb_up,
            "cascade_model": state.config.cascade_model_name,
            "main_model": state.config.main_model_name,
            "small_model": state.config.small_model_name,
            "ocr_model": state.config.ocr_model_name,
            "large_model_multimodal": state.config.large_model_multimodal,
            "large_text_url": state.config.large_text_url,
            "small_mllm_url": state.config.small_mllm_url,
            "ocr_server_url": state.config.ocr_server_url,
            "docling_url": state.config.docling_url,
            "image_generation_url": state.config.image_generation_url,
            "tts_url": state.config.tts_url,
            "stt_url": state.config.stt_url,
            "embeddings_url": state.config.embeddings_url,
            "rerank_url": state.config.rerank_url,
            "admin_key_required": admin_auth_configured(&state),
            // Whether *this* caller may write. Through Caddy the key is injected
            // after forward_auth; standalone uses an HttpOnly MD5 session cookie.
            "caller_is_admin": admin_authorized(&state, &headers),
            "routing": {
                "strategy": routing_strategy,
                "default_route": state.runtime.read().await.default_route,
                "hybrid_auto": state.runtime.read().await.hybrid_auto,
                "hybrid_aux_max_chars": state.runtime.read().await.hybrid_aux_max_chars,
                "marker_mode": state.runtime.read().await.marker_mode,
                "router_threshold": state.runtime.read().await.router_threshold,
                "confidence_threshold": state.runtime.read().await.confidence_threshold,
                "route_tools_to_large": state.runtime.read().await.route_tools_to_large,
            },
            "registry": {
                "nodes": node_count,
                "serving": active_nodes,
                "roles": roles,
            },
            "providers": {
                "total": providers_total,
                "enabled": providers_enabled,
                "with_key": providers_with_key,
            },
            "provisioner": { "configured": configured, "reachable": reachable },
            "host_engine": { "configured": state.config.stack_health_url.is_some() },
            "local_engine": state.local_runtime.overview_summary(&state.config, &state.db).await,
            "billing": { "configured": state.config.billing_url.is_some() },
            "metrics": metrics,
            "extraction_backends": state.extraction_backends.read().await.len(),
        }),
        StatusCode::OK,
    )
}

async fn probe_origin(client: &reqwest::Client, url: &str) -> bool {
    let trimmed = url.trim_end_matches('/');
    let probe = match trimmed.find("://") {
        Some(i) => {
            let rest = &trimmed[i + 3..];
            match rest.find('/') {
                Some(j) => format!("{}/health", &trimmed[..i + 3 + j]),
                None => format!("{}/health", trimmed),
            }
        }
        None => format!("{}/health", trimmed),
    };
    matches!(
        tokio::time::timeout(Duration::from_secs(3), client.get(probe).send()).await,
        Ok(Ok(r)) if r.status().is_success()
    )
}

#[derive(serde::Deserialize)]
pub struct StrategyBody {
    pub strategy: String,
}

/// Node selection across a role pool. Previously reachable only through the
/// `CASCADE_ROUTING_STRATEGY` env var at boot, while the dashboard *displayed*
/// the current value as if it were a setting.
pub async fn set_routing_strategy(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Json(body): Json<StrategyBody>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    match crate::registry::RoutingStrategy::parse(&body.strategy) {
        Some(s) => {
            if let Err(e) = state.db.save_config("routing_strategy", &s.to_string()) {
                return json_response(
                    serde_json::json!({"error": format!("Failed to save routing strategy: {}", e)}),
                    StatusCode::INTERNAL_SERVER_ERROR,
                );
            }
            state.registry.write().await.set_strategy(s);
            json_response(
                serde_json::json!({"status": "ok", "strategy": s.to_string()}),
                StatusCode::OK,
            )
        }
        None => json_response(
            serde_json::json!({"error": "strategy must be round_robin or least_latency"}),
            StatusCode::BAD_REQUEST,
        ),
    }
}

pub async fn register_extraction_backend_handler(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Json(entry): Json<ExtractionBackendEntry>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    state.register_extraction_backend(entry.clone()).await;
    json_response(
        serde_json::json!({ "status": "ok", "id": entry.id }),
        StatusCode::OK,
    )
}

pub async fn remove_extraction_backend_handler(
    State(state): State<Arc<GatewayState>>,
    headers: axum::http::HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if admin_forbidden(&state, &headers) {
        return json_response(
            serde_json::json!({"error": "forbidden"}),
            StatusCode::FORBIDDEN,
        );
    }
    let removed = state.remove_extraction_backend(&id).await;
    if removed {
        json_response(
            serde_json::json!({ "status": "deleted", "id": id }),
            StatusCode::OK,
        )
    } else {
        json_response(
            serde_json::json!({ "error": "Backend not found" }),
            StatusCode::NOT_FOUND,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The defect this pins: `dashboard_api` summed a hand-written, *shorter*
    /// list of backend labels than the one `MetricsRegistry::init` creates, so
    /// "Total Requests" under-counted and the charts silently omitted every
    /// backend the router only reaches through the newer paths (`main`,
    /// `image`, `rag_worker`, `extraction`, `large_text`, `fallback`) — while
    /// listing two labels (`session_affinity`, `stt_proxy`) that were never
    /// recorded at all. Both sides now read one list; this asserts the KPI is
    /// exactly the sum of every counter prometheus can report.
    #[test]
    fn dashboard_total_is_the_sum_of_every_backend_counter() {
        // The counters are process-wide statics shared by every test thread,
        // so the KPI is asserted as a delta over a pre-record snapshot.
        let metrics = crate::cascade_features::MetricsRegistry::init();
        let recorder = crate::cascade_features::MetricsRegistry::init();
        let labels = crate::cascade_features::MetricsRegistry::backend_labels();
        let state = Arc::new(GatewayState::new(
            crate::config::AppConfig::from_env(),
            Arc::new(metrics),
            Arc::new(crate::db::Db::new_in_memory().unwrap()),
        ));
        let before = dashboard_metrics(&state).requests_total;
        // Record on every label, so "the total is the sum" cannot pass by
        // accident on an empty fixture.
        for (i, label) in labels.iter().enumerate() {
            for _ in 0..=i {
                recorder.record_request(label);
            }
        }
        let expected: u64 = (0..labels.len() as u64).map(|i| i + 1).sum();

        let snapshot = dashboard_metrics(&state);
        assert_eq!(snapshot.requests_total - before, expected);

        // ★ The chart reports by REAL ENDPOINT, so it is not one key per label
        // any more — but the property that mattered is stronger now, and is
        // asserted as such: every label lands in EXACTLY one group, so no
        // counter can be dropped from the chart, and the chart's numbers must
        // add up to the same total the KPI shows.
        let groups = crate::cascade_features::MetricsRegistry::endpoint_groups();
        let mut seen: Vec<&str> = Vec::new();
        for (_endpoint, members) in groups {
            for label in *members {
                assert!(
                    !seen.contains(label),
                    "label {label} appears in more than one endpoint group — it \
                     would be double-counted in the chart"
                );
                seen.push(label);
            }
        }
        for label in labels {
            assert!(
                seen.contains(label),
                "label {label} is recorded by the router but belongs to no \
                 endpoint group — its traffic would vanish from the chart"
            );
        }

        // Route groups account for the KPI; endpoint-hit groups (keyed by path)
        // are reported beside it and are not part of the KPI total.
        let charted: u64 = snapshot
            .requests_by_backend
            .iter()
            .filter(|(k, _)| !k.starts_with("/v1/"))
            .map(|(_, v)| *v)
            .sum();
        assert_eq!(
            charted, snapshot.requests_total,
            "the chart must account for every request the KPI counts"
        );
    }

    #[test]
    fn fallback_total_is_the_sum_of_every_reason() {
        let metrics = crate::cascade_features::MetricsRegistry::init();
        let reasons = crate::cascade_features::MetricsRegistry::fallback_reasons();
        metrics.record_fallback(reasons[0]);
        metrics.record_fallback(reasons[2]);

        let state = Arc::new(GatewayState::new(
            crate::config::AppConfig::from_env(),
            Arc::new(metrics),
            Arc::new(crate::db::Db::new_in_memory().unwrap()),
        ));
        let snapshot = dashboard_metrics(&state);
        assert_eq!(snapshot.fallback_count, 2);
        assert_eq!(snapshot.fallback_by_reason.len(), 2);
    }

    fn test_state_with(tweak: impl FnOnce(&mut crate::config::AppConfig)) -> Arc<GatewayState> {
        let mut cfg = crate::config::AppConfig::from_env();
        cfg.admin_key = None;
        cfg.admin_password_md5 = None;
        cfg.service_api_key = None;
        tweak(&mut cfg);
        Arc::new(GatewayState::new(
            cfg,
            Arc::new(crate::cascade_features::MetricsRegistry::init()),
            Arc::new(crate::db::Db::new_in_memory().unwrap()),
        ))
    }

    #[test]
    fn admin_forbidden_fails_closed_when_unconfigured() {
        let state = test_state_with(|c| c.standalone = true);
        let headers = axum::http::HeaderMap::new();
        assert!(admin_forbidden(&state, &headers));

        let non_standalone = test_state_with(|c| c.standalone = false);
        assert!(admin_forbidden(&non_standalone, &headers));
    }

    async fn spawn_test_router(app: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{}", addr)
    }

    #[tokio::test]
    async fn standalone_session_guard_requires_auth_in_admin_key_only_mode() {
        use axum::routing::get;

        let state = test_state_with(|c| {
            c.standalone = true;
            c.admin_key = Some("adm-secret".to_string());
        });
        let app = axum::Router::new()
            .route("/web/api/settings", get(|| async { "ok" }))
            .route_layer(axum::middleware::from_fn_with_state(
                state.clone(),
                require_standalone_session,
            ))
            .with_state(state);
        let base = spawn_test_router(app).await;
        let client = reqwest::Client::new();

        let unauth = client
            .get(format!("{}/web/api/settings", base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let authed = client
            .get(format!("{}/web/api/settings", base))
            .header("x-cascade-admin-key", "adm-secret")
            .send()
            .await
            .unwrap();
        assert_eq!(authed.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn standalone_api_key_query_param_restricted_to_realtime() {
        use axum::routing::get;

        let state = test_state_with(|c| {
            c.standalone = true;
            c.service_api_key = Some("svc+key=1".to_string());
        });
        let app = axum::Router::new()
            .route("/v1/chat/completions", get(|| async { "ok" }))
            .route("/v1/realtime", get(|| async { "ok" }))
            .route_layer(axum::middleware::from_fn_with_state(
                state.clone(),
                require_standalone_api_key,
            ))
            .with_state(state);
        let base = spawn_test_router(app).await;
        let client = reqwest::Client::new();

        let chat_query = client
            .get(format!(
                "{}/v1/chat/completions?api_key=svc%2Bkey%3D1",
                base
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(chat_query.status(), StatusCode::UNAUTHORIZED);

        let realtime_query = client
            .get(format!("{}/v1/realtime?api_key=svc%2Bkey%3D1", base))
            .send()
            .await
            .unwrap();
        assert_eq!(realtime_query.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn auth_login_handles_unconfigured_and_empty_json() {
        let unconf_state = test_state_with(|c| c.standalone = true);
        let resp = auth_login(
            State(unconf_state),
            axum::http::HeaderMap::new(),
            Json(AuthLoginBody {
                username: None,
                password: None,
                admin_key: None,
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

        let md5_state = test_state_with(|c| {
            c.standalone = true;
            c.admin_password_md5 = Some(crate::auth::md5_hex(b"pw"));
        });
        let resp = auth_login(
            State(md5_state.clone()),
            axum::http::HeaderMap::new(),
            Json(AuthLoginBody {
                username: None,
                password: None,
                admin_key: None,
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!(!body["error"].as_str().unwrap().contains("not configured"));

        let bad_creds = auth_login(
            State(md5_state),
            axum::http::HeaderMap::new(),
            Json(AuthLoginBody {
                username: Some("admin".into()),
                password: Some("wrong".into()),
                admin_key: None,
            }),
        )
        .await;
        assert_eq!(bad_creds.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn health_check_omits_internal_urls_when_unauthenticated() {
        let state = test_state_with(|c| {
            c.standalone = true;
            c.admin_key = Some("adm".into());
            c.large_text_url = "http://secret-internal:8000/v1/chat/completions".into();
        });
        let anon_resp = health_check(State(state.clone()), axum::http::HeaderMap::new()).await;
        assert_eq!(anon_resp.status(), StatusCode::OK);
        let anon_json: serde_json::Value =
            serde_json::from_slice(&anon_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert!(anon_json.get("inference_server_url").is_none());
        assert!(anon_json.get("auxiliary_server_url").is_none());

        let mut admin_h = axum::http::HeaderMap::new();
        admin_h.insert("x-cascade-admin-key", "adm".parse().unwrap());
        let admin_resp = health_check(State(state), admin_h).await;
        let admin_json: serde_json::Value =
            serde_json::from_slice(&admin_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(
            admin_json["inference_server_url"],
            "http://secret-internal:8000/v1/chat/completions"
        );
    }

    #[tokio::test]
    async fn partial_settings_preserves_manual_nodes_and_resets_empty_audio() {
        let state = test_state_with(|c| {
            c.admin_key = Some("adm".into());
            c.tts_url = "http://default-tts:8800/v1/audio".into();
            c.stt_url = "http://default-stt:8802/v1/audio".into();
        });
        state.registry.write().await.upsert(
            "main",
            RegisterUpstreamRequest {
                endpoint_url: Some("http://manual-main:9000/v1/chat/completions".into()),
                id: Some("manual-main".into()),
                ..Default::default()
            },
        );
        let mut admin_h = axum::http::HeaderMap::new();
        admin_h.insert("x-cascade-admin-key", "adm".parse().unwrap());

        // Partial routing-only update must succeed (200) and NOT drop `manual-main`.
        let res = update_settings(
            State(state.clone()),
            admin_h.clone(),
            Json(serde_json::json!({
                "routing": { "router_threshold": 1.7, "hybrid_auto": true }
            })),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        assert!(state.registry.read().await.get("manual-main").is_some());
        assert_eq!(state.runtime.read().await.router_threshold, 1.0);
        assert!(state.runtime.read().await.hybrid_auto);

        // Set audio override, then clear it with `""` -> restores config URL & drops node.
        let set_audio = update_settings(
            State(state.clone()),
            admin_h.clone(),
            Json(serde_json::json!({
                "audio": { "tts_url": "http://custom-tts:8800/v1/audio" }
            })),
        )
        .await;
        assert_eq!(set_audio.status(), StatusCode::OK);
        assert!(state.registry.read().await.get("manual-speech").is_some());
        assert_eq!(
            state.runtime.read().await.tts_url,
            "http://custom-tts:8800/v1/audio"
        );

        let clear_audio = update_settings(
            State(state.clone()),
            admin_h,
            Json(serde_json::json!({
                "audio": { "tts_url": "" }
            })),
        )
        .await;
        assert_eq!(clear_audio.status(), StatusCode::OK);
        assert!(state.registry.read().await.get("manual-speech").is_none());
        assert_eq!(
            state.runtime.read().await.tts_url,
            "http://default-tts:8800/v1/audio"
        );
    }

    #[tokio::test]
    async fn provider_lifecycle_disabled_create_role_change_key_clear_and_delete() {
        use axum::routing::post;

        let upstream = axum::Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                axum::Json(serde_json::json!({
                    "choices": [{"message": {"role": "assistant", "content": null, "reasoning_content": "yes"}, "finish_reason": "stop"}]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });

        let state = test_state_with(|c| c.admin_key = Some("adm".into()));
        let mut admin_h = axum::http::HeaderMap::new();
        admin_h.insert("x-cascade-admin-key", "adm".parse().unwrap());

        // Disabled-on-create must probe OK, save to DB, and NOT register active node.
        let res = add_provider(
            State(state.clone()),
            admin_h.clone(),
            Json(ProviderConfig {
                id: "p_ollama".into(),
                name: "Ollama".into(),
                provider_type: ProviderType::Ollama,
                base_url: origin.clone(),
                api_key: Some("".into()),
                models: vec!["llama3.2".into()],
                enabled: false,
                priority: 10,
                capabilities: Default::default(),
                use_as: Some("main".into()),
            }),
        )
        .await;
        assert_eq!(res.status(), StatusCode::CREATED);
        assert!(state
            .registry
            .read()
            .await
            .get("provider-p_ollama")
            .is_none());
        assert!(state.runtime.read().await.providers[0].api_key.is_none());

        // Enable on main with key, then move to auxiliary and clear key.
        let res = update_provider(
            State(state.clone()),
            admin_h.clone(),
            Path("p_ollama".into()),
            Json(ProviderUpdate {
                enabled: Some(true),
                api_key: Some("sk-secret".into()),
                ..Default::default()
            }),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        {
            let reg = state.registry.read().await;
            let node = reg.get("provider-p_ollama").unwrap();
            assert_eq!(node.role, "main");
            assert_eq!(node.endpoint_url, format!("{}/v1/chat/completions", origin));
            assert_eq!(node.provider.as_deref(), Some("ollama"));
            assert_eq!(node.bearer_token.as_deref(), Some("sk-secret"));
        }

        let res = update_provider(
            State(state.clone()),
            admin_h.clone(),
            Path("p_ollama".into()),
            Json(ProviderUpdate {
                use_as: Some("auxiliary".into()),
                api_key: Some("".into()),
                ..Default::default()
            }),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        {
            let reg = state.registry.read().await;
            let matches: Vec<_> = reg
                .nodes()
                .into_iter()
                .filter(|n| n.id == "provider-p_ollama")
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "role change must not leave ghost duplicate"
            );
            assert_eq!(matches[0].role, "auxiliary");
            assert!(matches[0].bearer_token.as_deref().unwrap_or("").is_empty());
        }

        // Persist upstreams must skip `provider-*` nodes.
        persist_upstream_registry(&state).await;
        let persisted_ups = state.db.load_upstreams().unwrap();
        assert!(persisted_ups.is_empty());

        // Delete removes node; second delete returns 404.
        let del = delete_provider(
            State(state.clone()),
            admin_h.clone(),
            Path("p_ollama".into()),
        )
        .await;
        assert_eq!(del.status(), StatusCode::OK);
        assert!(state
            .registry
            .read()
            .await
            .get("provider-p_ollama")
            .is_none());

        let del_missing = delete_provider(State(state), admin_h, Path("p_ollama".into())).await;
        assert_eq!(del_missing.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn provider_url_normalization_handles_anthropic_gemini_and_ollama() {
        assert_eq!(
            anthropic_messages_url("https://api.anthropic.com"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            anthropic_messages_url("https://api.anthropic.com/v1"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            anthropic_messages_url("https://api.anthropic.com/v1/messages/"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            openai_chat_completions_url("http://localhost:11434", true),
            "http://localhost:11434/v1/chat/completions"
        );
        assert_eq!(
            openai_chat_completions_url("https://api.openai.com/v1/chat/completions", false),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            gemini_chat_completions_url("https://generativelanguage.googleapis.com/v1beta/openai"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
        assert_eq!(
            gemini_chat_completions_url("https://generativelanguage.googleapis.com"),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        );
    }

    #[tokio::test]
    async fn anthropic_probe_and_discover_send_anthropic_headers() {
        use axum::routing::{get, post};

        let mock = axum::Router::new()
            .route(
                "/v1/models",
                get(|headers: axum::http::HeaderMap| async move {
                    let key = headers
                        .get("x-api-key")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    let ver = headers
                        .get("anthropic-version")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    assert_eq!(key, "sk-ant-test");
                    assert_eq!(ver, "2023-06-01");
                    axum::Json(serde_json::json!({
                        "data": [{"id": "claude-sonnet-4-5", "type": "model"}]
                    }))
                }),
            )
            .route(
                "/v1/messages",
                post(|headers: axum::http::HeaderMap| async move {
                    let key = headers
                        .get("x-api-key")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    let ver = headers
                        .get("anthropic-version")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    assert_eq!(key, "sk-ant-test");
                    assert_eq!(ver, "2023-06-01");
                    axum::Json(serde_json::json!({
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "yes"}],
                        "stop_reason": "end_turn"
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });

        let state = test_state_with(|c| c.admin_key = Some("adm".into()));
        let mut admin_h = axum::http::HeaderMap::new();
        admin_h.insert("x-cascade-admin-key", "adm".parse().unwrap());

        let disc = discover_provider_models(
            State(state.clone()),
            admin_h.clone(),
            Json(DiscoverProviderBody {
                base_url: origin.clone(),
                api_key: Some("sk-ant-test".into()),
                provider_type: Some(ProviderType::Anthropic),
            }),
        )
        .await;
        assert_eq!(disc.status(), StatusCode::OK);
        let disc_json: serde_json::Value =
            serde_json::from_slice(&disc.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(disc_json["models"][0]["id"], "claude-sonnet-4-5");

        let add = add_provider(
            State(state.clone()),
            admin_h,
            Json(ProviderConfig {
                id: "p_ant".into(),
                name: "Anthropic".into(),
                provider_type: ProviderType::Anthropic,
                base_url: origin.clone(),
                api_key: Some("sk-ant-test".into()),
                models: vec!["claude-sonnet-4-5".into()],
                enabled: true,
                priority: 10,
                capabilities: Default::default(),
                use_as: Some("main".into()),
            }),
        )
        .await;
        assert_eq!(add.status(), StatusCode::CREATED);
        let reg = state.registry.read().await;
        let node = reg.get("provider-p_ant").unwrap();
        assert_eq!(node.endpoint_url, format!("{}/v1/messages", origin));
        assert_eq!(node.provider.as_deref(), Some("anthropic"));
    }

    #[tokio::test]
    async fn list_models_queries_all_sources_with_auth_and_omits_standalone_fallbacks() {
        use axum::routing::get;
        use std::sync::Mutex;

        async fn spawn_auth_models_stub(
            ids: Vec<&'static str>,
        ) -> (String, Arc<Mutex<Vec<Option<String>>>>) {
            let seen: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
            let cap = seen.clone();
            let app = axum::Router::new().route(
                "/v1/models",
                get(move |headers: axum::http::HeaderMap| {
                    let cap = cap.clone();
                    let ids = ids.clone();
                    async move {
                        cap.lock().unwrap().push(
                            headers
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .map(str::to_string),
                        );
                        let data: Vec<serde_json::Value> = ids
                            .iter()
                            .map(|id| serde_json::json!({"id": id, "object": "model"}))
                            .collect();
                        axum::Json(serde_json::json!({"object": "list", "data": data}))
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let origin = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            (origin, seen)
        }

        // 1. Standalone with nothing configured must omit NetAI fallback names.
        let standalone_empty = test_state_with(|c| {
            c.standalone = true;
            c.large_text_url = "http://127.0.0.1:1/v1/chat/completions".into();
            c.small_mllm_url = "http://127.0.0.1:1/v1/chat/completions".into();
            c.tts_url = "http://127.0.0.1:1/v1/audio".into();
            c.stt_url = "http://127.0.0.1:1/v1/audio".into();
            c.embeddings_url = "http://127.0.0.1:1".into();
            c.rerank_url = "http://127.0.0.1:1".into();
        });
        let resp = list_models(State(standalone_empty), axum::http::HeaderMap::new()).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let ids: Vec<&str> = body["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect();
        for netai_fallback in [
            "Qwythos-9B-v2",
            "LFM2.5-2.6B",
            "PaddleOCR-VL-1.6",
            "pocket-tts",
            "parakeet-tdt-0.6b-v3",
            "z-image-turbo",
        ] {
            assert!(
                !ids.contains(&netai_fallback),
                "standalone must not emit {netai_fallback}: {ids:?}"
            );
        }

        // 2. Parallel discovery across node, provider, static LLAMA_API_KEY, embeddings, rerank.
        let (node_url, node_auth) = spawn_auth_models_stub(vec!["node-model"]).await;
        let (prov_url, prov_auth) = spawn_auth_models_stub(vec!["prov-model"]).await;
        let (llama_url, llama_auth) = spawn_auth_models_stub(vec!["llama-static"]).await;
        let (emb_url, emb_auth) = spawn_auth_models_stub(vec!["custom-emb"]).await;
        let (rr_url, rr_auth) = spawn_auth_models_stub(vec!["custom-rr"]).await;

        let state = test_state_with(|c| {
            c.standalone = true;
            c.large_text_url = format!("{}/v1/chat/completions", llama_url);
            c.small_mllm_url = "http://127.0.0.1:1/v1/chat/completions".into();
            c.tts_url = "http://127.0.0.1:1/v1/audio".into();
            c.stt_url = "http://127.0.0.1:1/v1/audio".into();
            c.llama_api_key = Some("llama-secret".into());
            c.embeddings_url = emb_url.clone();
            c.embeddings_api_key = Some("emb-secret".into());
            c.rerank_url = rr_url.clone();
            c.rerank_api_key = Some("rr-secret".into());
            c.model_capabilities.deny = vec!["denied-model".into()];
        });
        state.registry.write().await.upsert(
            "main",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("{}/v1/chat/completions", node_url)),
                bearer_token: Some("node-secret".into()),
                id: Some("n1".into()),
                ..Default::default()
            },
        );
        state.runtime.write().await.providers.push(ProviderConfig {
            id: "p1".into(),
            name: "Prov".into(),
            provider_type: ProviderType::Custom,
            base_url: prov_url.clone(),
            api_key: Some("prov-secret".into()),
            models: vec!["prov-model".into(), "denied-model".into()],
            enabled: true,
            priority: 10,
            capabilities: Default::default(),
            use_as: Some("auxiliary".into()),
        });

        let resp = list_models(State(state.clone()), axum::http::HeaderMap::new()).await;
        let body: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        let data = body["data"].as_array().unwrap();
        let find_id = |id: &str| data.iter().find(|m| m["id"] == id);
        assert!(find_id("node-model").is_some());
        assert!(find_id("prov-model").is_some());
        assert!(find_id("llama-static").is_some());
        assert_eq!(
            find_id("custom-emb").unwrap()["capabilities"]["embeddings"],
            true
        );
        assert_eq!(
            find_id("custom-rr").unwrap()["capabilities"]["rerank"],
            true
        );
        assert!(find_id("denied-model").is_none());

        assert_eq!(
            node_auth.lock().unwrap().first().unwrap().as_deref(),
            Some("Bearer node-secret")
        );
        assert_eq!(
            prov_auth.lock().unwrap().first().unwrap().as_deref(),
            Some("Bearer prov-secret")
        );
        assert_eq!(
            llama_auth.lock().unwrap().first().unwrap().as_deref(),
            Some("Bearer llama-secret")
        );
        assert_eq!(
            emb_auth.lock().unwrap().first().unwrap().as_deref(),
            Some("Bearer emb-secret")
        );
        assert_eq!(
            rr_auth.lock().unwrap().first().unwrap().as_deref(),
            Some("Bearer rr-secret")
        );

        // get_model_by_id returns 200 for discovered, 404 for denied or unknown.
        let ok_res = get_model_by_id(
            State(state.clone()),
            Path("custom-emb".into()),
            axum::http::HeaderMap::new(),
        )
        .await;
        assert_eq!(ok_res.status(), StatusCode::OK);

        let denied_res = get_model_by_id(
            State(state.clone()),
            Path("denied-model".into()),
            axum::http::HeaderMap::new(),
        )
        .await;
        assert_eq!(denied_res.status(), StatusCode::NOT_FOUND);

        let missing_res = get_model_by_id(
            State(state),
            Path("does-not-exist".into()),
            axum::http::HeaderMap::new(),
        )
        .await;
        assert_eq!(missing_res.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn active_models_includes_all_canonical_roles_and_omits_standalone_fallbacks() {
        let state = test_state_with(|c| {
            c.standalone = true;
            c.large_text_url = "http://127.0.0.1:1/v1/chat/completions".into();
            c.small_mllm_url = "http://127.0.0.1:1/v1/chat/completions".into();
        });
        state.registry.write().await.upsert(
            "embeddings",
            RegisterUpstreamRequest {
                endpoint_url: Some("http://127.0.0.1:1/v1/embeddings".into()),
                id: Some("emb-1".into()),
                model: Some("bge-m3".into()),
                ..Default::default()
            },
        );
        let resp = active_models(State(state)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert!(
            body["main"]["model"].is_null(),
            "standalone must not fall back to Qwythos-9B-v2"
        );
        assert!(
            body["auxiliary"]["model"].is_null(),
            "standalone must not fall back to LFM2.5-2.6B"
        );
        assert_eq!(body["roles"]["embeddings"]["model"], "bge-m3");
        assert_eq!(body["roles"]["embeddings"]["active"], true);
    }

    #[tokio::test]
    async fn refresh_models_upstreams_preserves_org_prefix_and_operator_model_and_persists() {
        use axum::routing::get;

        let app = axum::Router::new().route(
            "/v1/models",
            get(|| async {
                axum::Json(serde_json::json!({
                    "object": "list",
                    "data": [{"id": "meta-llama/Llama-3.3-70B-Instruct", "object": "model"}]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let state = test_state_with(|c| c.admin_key = Some("adm".into()));
        let mut reg = state.registry.write().await;
        reg.upsert(
            "main",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("{}/v1/chat/completions", origin)),
                id: Some("n-empty".into()),
                ..Default::default()
            },
        );
        reg.upsert(
            "auxiliary",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("{}/v1/chat/completions", origin)),
                id: Some("n-custom".into()),
                model: Some("org/pinned-model".into()),
                ..Default::default()
            },
        );
        drop(reg);

        let mut admin_h = axum::http::HeaderMap::new();
        admin_h.insert("x-cascade-admin-key", "adm".parse().unwrap());
        let resp = refresh_models_upstreams(State(state.clone()), admin_h).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["updated"], 1);

        let reg = state.registry.read().await;
        assert_eq!(
            reg.get("n-empty").unwrap().model.as_deref(),
            Some("meta-llama/Llama-3.3-70B-Instruct")
        );
        assert_eq!(
            reg.get("n-custom").unwrap().model.as_deref(),
            Some("org/pinned-model")
        );
        drop(reg);

        let persisted = state.db.load_upstreams().unwrap();
        let saved_empty = persisted
            .iter()
            .find(|(_, r)| r.id.as_deref() == Some("n-empty"))
            .unwrap();
        assert_eq!(
            saved_empty.1.model.as_deref(),
            Some("meta-llama/Llama-3.3-70B-Instruct")
        );
    }

    #[tokio::test]
    async fn docs_page_serves_anthropic_api_md_and_strategy_persists() {
        let resp = docs_page(Path("anthropic-api.md".into())).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/markdown; charset=utf-8")
        );
        let text = String::from_utf8(
            resp.into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("Anthropic-compatible Messages API"));

        let missing = docs_page(Path("missing.md".into())).await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let state = test_state_with(|c| c.admin_key = Some("adm".into()));
        let mut admin_h = axum::http::HeaderMap::new();
        admin_h.insert("x-cascade-admin-key", "adm".parse().unwrap());
        let res = set_routing_strategy(
            State(state.clone()),
            admin_h,
            Json(StrategyBody {
                strategy: "least_latency".into(),
            }),
        )
        .await;
        assert_eq!(res.status(), StatusCode::OK);
        assert_eq!(
            state.db.load_config("routing_strategy").unwrap().as_deref(),
            Some("least_latency")
        );
    }

    #[tokio::test]
    async fn docs_page_localized_serves_all_five_languages_and_refs() {
        let cases = [
            ("en", "guide.md", "User & Admin Guide"),
            ("en", "help.md", "Help, FAQ & Troubleshooting"),
            ("de", "guide.md", "Benutzer- & Administrationshandbuch"),
            ("de", "help.md", "Hilfe, FAQ & Fehlerbehebung"),
            ("fr", "guide.md", "Guide utilisateur et administrateur"),
            ("fr", "help.md", "Aide, FAQ et dépannage"),
            ("it", "guide.md", "Guida utente e amministratore"),
            ("it", "help.md", "Aiuto, FAQ e risoluzione problemi"),
            ("es", "guide.md", "Guía de usuario y administración"),
            ("es", "help.md", "Ayuda, FAQ y solución de problemas"),
        ];
        for (lang, name, expected) in cases {
            let resp = docs_page_localized(Path((lang.into(), name.into()))).await;
            assert_eq!(resp.status(), StatusCode::OK, "{lang}/{name} must exist");
            assert_eq!(
                resp.headers()
                    .get(axum::http::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok()),
                Some("text/markdown; charset=utf-8")
            );
            let text = String::from_utf8(
                resp.into_body()
                    .collect()
                    .await
                    .unwrap()
                    .to_bytes()
                    .to_vec(),
            )
            .unwrap();
            assert!(
                text.contains(expected),
                "{lang}/{name} did not contain expected heading"
            );
        }

        for (raw_lang, expected) in [
            ("de-DE", "Benutzer- & Administrationshandbuch"),
            ("FR", "Guide utilisateur"),
            ("es_ES", "Guía de usuario"),
            ("it-IT", "Guida utente"),
            ("en-US", "User & Admin Guide"),
        ] {
            let resp = docs_page_localized(Path((raw_lang.into(), "guide.md".into()))).await;
            assert_eq!(resp.status(), StatusCode::OK, "{raw_lang} should normalize");
            let text = String::from_utf8(
                resp.into_body()
                    .collect()
                    .await
                    .unwrap()
                    .to_bytes()
                    .to_vec(),
            )
            .unwrap();
            assert!(text.contains(expected));
        }

        let bad_lang = docs_page_localized(Path(("jp".into(), "guide.md".into()))).await;
        assert_eq!(bad_lang.status(), StatusCode::NOT_FOUND);
        let bad_doc = docs_page_localized(Path(("en".into(), "unknown.md".into()))).await;
        assert_eq!(bad_doc.status(), StatusCode::NOT_FOUND);

        for name in [
            "configuration.md",
            "notebooks-mcp.md",
            "guide.md",
            "help.md",
        ] {
            let resp = docs_page(Path(name.into())).await;
            assert_eq!(resp.status(), StatusCode::OK, "{name} should be served");
        }
    }
}

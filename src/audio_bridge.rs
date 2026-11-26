//! Audio -> text bridge for chat completions.
//!
//! Models behind this gateway may be text-only, so `input_audio` parts are
//! transcribed via the STT backend first and handed to the model as text turns.
//! Failures become explicit neutral English markers rather than silent drops.

use base64::Engine as _;
use moka::future::Cache;
use once_cell::sync::Lazy;
use serde_json::Value;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use crate::state::GatewayState;
use crate::types::{ChatCompletionRequest, MessageContent, MessageContentPart};

const TRANSCRIPT_PREFIX: &str = "[Audio transcript]";
const DEFAULT_STT_MODEL: &str = "whisper-1";
const TRANSCRIPT_CACHE_MAX_ENTRIES: u64 = 256;
const TRANSCRIPT_CACHE_TTL_SECS: u64 = 1800;

static TRANSCRIPT_CACHE: Lazy<Cache<String, String>> = Lazy::new(|| {
    Cache::builder()
        .max_capacity(TRANSCRIPT_CACHE_MAX_ENTRIES)
        .time_to_live(Duration::from_secs(TRANSCRIPT_CACHE_TTL_SECS))
        .build()
});

enum ResolvedSttTarget {
    Ready {
        url: String,
        bearer: Option<String>,
        model: String,
        node_id: Option<String>,
    },
    Unavailable,
}

fn compose_stt_target(base: &str) -> String {
    let trimmed = base.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    if lower.ends_with("/v1/audio/transcriptions") {
        return trimmed.to_string();
    }
    if lower.ends_with("/v1") {
        let root = &trimmed[..trimmed.len() - 3];
        return crate::audio::audio_target(root, "/v1/audio/transcriptions");
    }
    crate::audio::audio_target(trimmed, "/v1/audio/transcriptions")
}

/// Strip an optional `data:audio/...;base64,` data-URI prefix, returning the
/// raw base64 slice and any audio format subtype hinted by the MIME header.
fn strip_data_uri(raw: &str) -> (&str, Option<&str>) {
    let trimmed = raw.trim();
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        if let Some((meta, payload)) = trimmed[5..].split_once(',') {
            let mime_part = meta.split(';').next().unwrap_or("").trim();
            let fmt_hint = mime_part
                .strip_prefix("audio/")
                .or_else(|| mime_part.strip_prefix("AUDIO/"))
                .map(str::trim)
                .filter(|s| !s.is_empty());
            return (payload.trim(), fmt_hint);
        }
    }
    (trimmed, None)
}

fn normalize_format(explicit: Option<&str>, data_uri_hint: Option<&str>) -> String {
    let raw = explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(data_uri_hint)
        .unwrap_or("wav");
    match raw.to_ascii_lowercase().as_str() {
        "mpeg" => "mp3".to_string(),
        "mp4" => "m4a".to_string(),
        "x-wav" => "wav".to_string(),
        other => other.to_string(),
    }
}

fn payload_cache_key(url: &str, model: &str, format: &str, b64: &str) -> String {
    let mut h1 = DefaultHasher::new();
    0x9e37_79b9_7f4a_7c15_u64.hash(&mut h1);
    b64.hash(&mut h1);

    let mut h2 = DefaultHasher::new();
    0xc2b2_ae3d_27d4_eb4f_u64.hash(&mut h2);
    b64.hash(&mut h2);

    format!("{url}|{model}|{format}|{:016x}{:016x}:{}", h1.finish(), h2.finish(), b64.len())
}

fn has_input_audio(payload: &ChatCompletionRequest) -> bool {
    payload.messages.iter().any(|m| {
        matches!(
            &m.content,
            Some(MessageContent::Parts(parts))
                if parts.iter().any(|p| matches!(p, MessageContentPart::InputAudio { .. }))
        )
    })
}

/// Replace every `input_audio` part with the STT transcript using the dynamic
/// `transcription` registry pool first, falling back to `runtime.stt_url` /
/// `config.stt_url` when no `transcription` node is registered.
pub async fn audio_parts_to_text_with_state(
    state: &GatewayState,
    payload: &mut ChatCompletionRequest,
) {
    if !has_input_audio(payload) {
        return;
    }

    let target = {
        let reg = state.registry.read().await;
        let had_pool = reg.nodes().iter().any(|n| n.role == "transcription");
        if let Some(node) = reg.pick("transcription") {
            let model = node
                .model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| {
                    let cfg_m = state.config.stt_model_name.trim();
                    if cfg_m.is_empty() {
                        DEFAULT_STT_MODEL.to_string()
                    } else {
                        cfg_m.to_string()
                    }
                });
            ResolvedSttTarget::Ready {
                url: compose_stt_target(&node.endpoint_url),
                bearer: node.bearer_token,
                model,
                node_id: Some(node.id),
            }
        } else if had_pool {
            ResolvedSttTarget::Unavailable
        } else {
            drop(reg);
            let stt_base = state.runtime.read().await.stt_url.clone();
            let cfg_m = state.config.stt_model_name.trim();
            let model = if cfg_m.is_empty() {
                DEFAULT_STT_MODEL.to_string()
            } else {
                cfg_m.to_string()
            };
            ResolvedSttTarget::Ready {
                url: compose_stt_target(&stt_base),
                bearer: state.config.stt_api_key.clone(),
                model,
                node_id: None,
            }
        }
    };

    match target {
        ResolvedSttTarget::Unavailable => {
            replace_audio_unavailable(payload, "no healthy transcription backend");
        }
        ResolvedSttTarget::Ready {
            url,
            bearer,
            model,
            node_id,
        } => {
            let started = Instant::now();
            let called_upstream = transcribe_audio_parts(
                &state.http_client,
                &url,
                bearer.as_deref(),
                &model,
                payload,
            )
            .await;
            if called_upstream {
                if let Some(id) = node_id {
                    let latency_ms = started.elapsed().as_millis() as u64;
                    state
                        .registry
                        .write()
                        .await
                        .record_request_latency(&id, latency_ms);
                }
            }
        }
    }
}

/// Replace every `input_audio` part with the STT transcript of that clip.
///
/// Best effort: a part whose transcription fails becomes an explicit marker
/// part. The function never fails the request — an untranscribable clip is a
/// degraded answer, not a broken one.
pub async fn audio_parts_to_text(
    client: &reqwest::Client,
    stt_base: &str,
    api_key: Option<&str>,
    payload: &mut ChatCompletionRequest,
) {
    if !has_input_audio(payload) {
        return;
    }
    let stt_url = compose_stt_target(stt_base);
    let _ = transcribe_audio_parts(client, &stt_url, api_key, DEFAULT_STT_MODEL, payload).await;
}

fn replace_audio_unavailable(payload: &mut ChatCompletionRequest, reason: &str) {
    for message in payload.messages.iter_mut() {
        let Some(MessageContent::Parts(parts)) = &mut message.content else {
            continue;
        };
        for part in parts.iter_mut() {
            if matches!(part, MessageContentPart::InputAudio { .. }) {
                *part = MessageContentPart::Text {
                    text: format!("{TRANSCRIPT_PREFIX} (transcription unavailable: {reason})"),
                };
            }
        }
    }
}

async fn transcribe_audio_parts(
    client: &reqwest::Client,
    stt_url: &str,
    api_key: Option<&str>,
    model: &str,
    payload: &mut ChatCompletionRequest,
) -> bool {
    let mut touched = false;
    let mut called_upstream = false;

    for message in payload.messages.iter_mut() {
        let Some(MessageContent::Parts(parts)) = &mut message.content else {
            continue;
        };
        for part in parts.iter_mut() {
            let MessageContentPart::InputAudio { input_audio } = part else {
                continue;
            };
            let raw_data = input_audio.data.clone();
            let (b64_payload, uri_fmt) = strip_data_uri(&raw_data);
            let format = normalize_format(input_audio.format.as_deref(), uri_fmt);
            let cache_key = payload_cache_key(stt_url, model, &format, b64_payload);
            touched = true;

            let transcript = if let Some(cached) = TRANSCRIPT_CACHE.get(&cache_key).await {
                Ok(cached)
            } else {
                called_upstream = true;
                let res =
                    transcribe_one(client, stt_url, api_key, model, b64_payload, &format).await;
                if let Ok(ref text) = res {
                    if !text.trim().is_empty() {
                        TRANSCRIPT_CACHE.insert(cache_key, text.clone()).await;
                    }
                }
                res
            };

            let text = match transcript {
                Ok(t) if !t.trim().is_empty() => format!("{TRANSCRIPT_PREFIX} {}", t.trim()),
                Ok(_) => format!("{TRANSCRIPT_PREFIX} (empty — no recognizable speech in clip)"),
                Err(e) => {
                    tracing::warn!("audio bridge: transcription failed: {e}");
                    format!("{TRANSCRIPT_PREFIX} (transcription failed: {e})")
                }
            };
            *part = MessageContentPart::Text { text };
        }
    }

    if touched {
        tracing::info!("audio bridge: input_audio parts replaced by STT transcripts");
    }
    called_upstream
}

/// POST one clip to the OpenAI-compatible transcription endpoint.
async fn transcribe_one(
    client: &reqwest::Client,
    url: &str,
    api_key: Option<&str>,
    model: &str,
    data_b64: &str,
    format: &str,
) -> Result<String, String> {
    use base64::engine::general_purpose::STANDARD;

    let bytes = STANDARD
        .decode(data_b64.trim())
        .map_err(|_| "invalid base64 audio".to_string())?;

    let part = reqwest::multipart::Part::bytes(bytes)
        .file_name(format!("audio.{format}"))
        .mime_str(mime_for(format))
        .map_err(|_| "invalid audio mime type".to_string())?;
    let form = reqwest::multipart::Form::new()
        .part("file", part)
        .text("model", model.to_string())
        .text("response_format", "json");

    let mut req = client.post(url).multipart(form);
    if let Some(k) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(k);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| {
            tracing::warn!("audio bridge: upstream STT request error: {e}");
            "upstream request failed".to_string()
        })?;
    if !resp.status().is_success() {
        let status = resp.status();
        tracing::warn!("audio bridge: upstream STT returned HTTP {}", status.as_u16());
        return Err(format!("upstream HTTP {}", status.as_u16()));
    }
    let v: Value = resp
        .json()
        .await
        .map_err(|_| "invalid upstream JSON response".to_string())?;
    Ok(v.get("text")
        .and_then(|t| t.as_str())
        .unwrap_or_default()
        .to_string())
}

fn mime_for(format: &str) -> &'static str {
    match format.to_ascii_lowercase().as_str() {
        "mp3" | "mpeg" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        "m4a" | "mp4" => "audio/mp4",
        "webm" => "audio/webm",
        _ => "audio/wav",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cascade_features::MetricsRegistry, config::AppConfig, db::Db,
        registry::RegisterUpstreamRequest,
    };
    use axum::{body::Bytes, http::StatusCode, routing::post, Router};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    fn make_audio_req(data: &str, format: Option<&str>) -> ChatCompletionRequest {
        let mut input_audio = serde_json::json!({ "data": data });
        if let Some(fmt) = format {
            input_audio["format"] = serde_json::json!(fmt);
        }
        serde_json::from_value(serde_json::json!({
            "model": "test-chat",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "input_audio": input_audio
                }]
            }]
        }))
        .unwrap()
    }

    #[test]
    fn strip_data_uri_extracts_payload_and_format_hint() {
        let (b64, fmt) = strip_data_uri("DATA:audio/webm;codecs=opus;base64,SGVsbG8=");
        assert_eq!(b64, "SGVsbG8=");
        assert_eq!(fmt, Some("webm"));

        let (plain, fmt2) = strip_data_uri("  SGVsbG8= ");
        assert_eq!(plain, "SGVsbG8=");
        assert_eq!(fmt2, None);
    }

    #[tokio::test]
    async fn audio_bridge_strips_data_uri_uses_english_and_caches_history() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_c = hits.clone();
        let captured_bytes = Arc::new(tokio::sync::Mutex::new(Vec::<u8>::new()));
        let captured_c = captured_bytes.clone();

        let fake_stt = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |body: Bytes| {
                let hits = hits_c.clone();
                let captured = captured_c.clone();
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    *captured.lock().await = body.to_vec();
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        r#"{"text":"hello world"}"#,
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_stt).await.unwrap() });

        let client = reqwest::Client::new();
        let data_uri = "data:audio/mp3;base64,UklGRg==";
        let mut req1 = make_audio_req(data_uri, None);
        audio_parts_to_text(&client, &format!("http://{addr}"), None, &mut req1).await;

        let raw = captured_bytes.lock().await.clone();
        assert!(
            raw.windows(4).any(|w| w == b"RIFF"),
            "decoded audio bytes must appear in multipart payload"
        );
        assert!(
            String::from_utf8_lossy(&raw).contains("audio.mp3"),
            "data-URI mime subtype should name the file"
        );
        let Some(MessageContent::Parts(parts1)) = &req1.messages[0].content else {
            panic!("expected parts");
        };
        let MessageContentPart::Text { text } = &parts1[0] else {
            panic!("expected text replacement");
        };
        assert_eq!(text, "[Audio transcript] hello world");

        // Second turn re-sending the exact same audio clip hits the cache.
        let mut req2 = make_audio_req(data_uri, None);
        audio_parts_to_text(&client, &format!("http://{addr}"), None, &mut req2).await;
        assert_eq!(hits.load(Ordering::SeqCst), 1, "history clip must not re-transcribe");
    }

    #[tokio::test]
    async fn audio_bridge_hides_raw_upstream_error_body() {
        let fake_stt = Router::new().route(
            "/v1/audio/transcriptions",
            post(|| async {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "SECRET_INTERNAL_TRACEBACK_DO_NOT_EXPOSE",
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_stt).await.unwrap() });

        let mut req = make_audio_req("UklGRg==", Some("wav"));
        audio_parts_to_text(&reqwest::Client::new(), &format!("http://{addr}"), None, &mut req)
            .await;

        let Some(MessageContent::Parts(parts)) = &req.messages[0].content else {
            panic!("expected parts");
        };
        let MessageContentPart::Text { text } = &parts[0] else {
            panic!("expected text");
        };
        assert!(text.starts_with("[Audio transcript] (transcription failed: upstream HTTP 500"));
        assert!(!text.contains("SECRET_INTERNAL_TRACEBACK"));
        assert!(!text.contains("Transkript"));
    }

    #[tokio::test]
    async fn audio_parts_to_text_with_state_uses_transcription_node_model_and_bearer() {
        let seen = Arc::new(tokio::sync::Mutex::new((None::<String>, String::new())));
        let seen_c = seen.clone();
        let fake_stt = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |headers: axum::http::HeaderMap, body: Bytes| {
                let seen = seen_c.clone();
                async move {
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string);
                    let body_str = String::from_utf8_lossy(&body).to_string();
                    *seen.lock().await = (auth, body_str);
                    (
                        StatusCode::OK,
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        r#"{"text":"node transcript"}"#,
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, fake_stt).await.unwrap() });

        let mut cfg = AppConfig::from_env();
        cfg.stt_url = "http://127.0.0.1:9/v1/audio".to_string();
        let state = GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        let node_id = state
            .registry
            .write()
            .await
            .upsert(
                "transcription",
                RegisterUpstreamRequest {
                    endpoint_url: Some(format!("http://{addr}/v1/audio/transcriptions")),
                    bearer_token: Some("stt-pool-secret".to_string()),
                    model: Some("custom-whisper-v3".to_string()),
                    ..Default::default()
                },
            )
            .node
            .id;

        let mut req = make_audio_req("UklGRg==", Some("wav"));
        audio_parts_to_text_with_state(&state, &mut req).await;

        let (auth, body_str) = seen.lock().await.clone();
        assert_eq!(auth.as_deref(), Some("Bearer stt-pool-secret"));
        assert!(body_str.contains("custom-whisper-v3"), "expected custom model in {body_str}");
        assert!(state.registry.read().await.get(&node_id).unwrap().latency_ema_ms.is_some());
    }
}

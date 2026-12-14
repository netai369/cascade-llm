// Cascade LLM Gateway - Advanced Features Module
// Implements: Prometheus Observability

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Mutex, OnceLock};

use axum::{http::StatusCode, response::IntoResponse, routing::get, Router};
use lru::LruCache;
use prometheus::{opts, Encoder, TextEncoder};
use tracing::error;

const MAX_TRACKED_ORIGINS: usize = 512;
const MAX_ORIGIN_KEY_CHARS: usize = 128;

// ============================================================================
// PROMETHEUS METRICS
// ============================================================================

#[allow(dead_code)]
#[derive(Debug)]
pub struct MetricsRegistry {
    pub requests_total: prometheus::CounterVec,
    pub fallback_triggered: prometheus::CounterVec,
    pub guardrail_decisions: prometheus::CounterVec,
    pub pii_detections: prometheus::CounterVec,
    origin_counts: Mutex<LruCache<String, u64>>,
}

#[allow(dead_code)]
impl MetricsRegistry {
    pub fn init() -> Self {
        // Prometheus registers collectors in a process-global registry; use
        // statics so repeated init calls (tests, hot reloads) are idempotent.
        static REQUESTS: OnceLock<prometheus::CounterVec> = OnceLock::new();
        static FALLBACKS: OnceLock<prometheus::CounterVec> = OnceLock::new();
        static GUARDRAIL_DECISIONS: OnceLock<prometheus::CounterVec> = OnceLock::new();
        static PII_DETECTIONS: OnceLock<prometheus::CounterVec> = OnceLock::new();

        let requests_total = REQUESTS
            .get_or_init(|| {
                let counter = prometheus::CounterVec::new(
                    opts!(
                        "cascade_requests_total",
                        "Total number of requests routed to each backend"
                    ),
                    &["selected_backend"],
                )
                .expect("valid cascade_requests_total CounterVec");
                let _ = prometheus::register(Box::new(counter.clone()));
                counter
            })
            .clone();

        let fallback_triggered = FALLBACKS
            .get_or_init(|| {
                let counter = prometheus::CounterVec::new(
                    opts!(
                        "cascade_fallback_triggered_total",
                        "Total number of fallback activations"
                    ),
                    &["reason"],
                )
                .expect("valid cascade_fallback_triggered_total CounterVec");
                let _ = prometheus::register(Box::new(counter.clone()));
                counter
            })
            .clone();

        let guardrail_decisions = GUARDRAIL_DECISIONS
            .get_or_init(|| {
                let counter = prometheus::CounterVec::new(
                    opts!(
                        "cascade_guardrail_decisions_total",
                        "Total number of guardrail decisions by action"
                    ),
                    &["action"],
                )
                .expect("valid cascade_guardrail_decisions_total CounterVec");
                let _ = prometheus::register(Box::new(counter.clone()));
                counter
            })
            .clone();

        let pii_detections = PII_DETECTIONS
            .get_or_init(|| {
                let counter = prometheus::CounterVec::new(
                    opts!(
                        "cascade_pii_detections_total",
                        "Total number of PII detections by entity type"
                    ),
                    &["entity_type"],
                )
                .expect("valid cascade_pii_detections_total CounterVec");
                let _ = prometheus::register(Box::new(counter.clone()));
                counter
            })
            .clone();

        let cap = NonZeroUsize::MIN.saturating_add(MAX_TRACKED_ORIGINS - 1);
        let origin_counts = Mutex::new(LruCache::new(cap));

        // Pre-initialize label values so metrics appear in /metrics from startup
        // (prometheus prunes empty MetricFamilies during gather)
        for backend in Self::backend_labels() {
            requests_total.with_label_values(&[backend]);
        }
        for endpoint in Self::endpoint_path_labels() {
            requests_total.with_label_values(&[endpoint]);
        }
        for reason in Self::fallback_reasons() {
            fallback_triggered.with_label_values(&[reason]);
        }
        for action in Self::guardrail_actions() {
            guardrail_decisions.with_label_values(&[action]);
        }
        for entity in Self::pii_entity_types() {
            pii_detections.with_label_values(&[entity]);
        }

        Self {
            requests_total,
            fallback_triggered,
            guardrail_decisions,
            pii_detections,
            origin_counts,
        }
    }

    pub fn record_request(&self, backend: &str) {
        self.requests_total.with_label_values(&[backend]).inc();
    }

    /// Every `selected_backend` label this process can ACTUALLY record.
    pub fn backend_labels() -> &'static [&'static str] {
        &[
            "inference",        // RouteBackend::InferenceServer
            "auxiliary",        // RouteBackend::AuxiliaryServer
            "small",            // legacy auto-small success path
            "session_affinity", // legacy auto tier with a cached target
            "ocr",              // RouteBackend::OcrServer
            "image",            // /v1/images/generations
            "rag_worker",       // /v1/rag/extract
            "extraction",       // /extraction/v1
        ]
    }

    /// Display grouping: which real endpoint each label's traffic belongs to.
    pub fn endpoint_groups() -> &'static [(&'static str, &'static [&'static str])] {
        &[
            ("inference (main LLM)", &["inference"]),
            ("auxiliary (aux LLM)", &["auxiliary", "small"]),
            ("ocr (OCR node)", &["ocr"]),
            ("image (image backend)", &["image"]),
            ("rag_worker (/v1/rag/extract)", &["rag_worker"]),
            ("extraction (/extraction/v1)", &["extraction"]),
            ("session_affinity (cached target)", &["session_affinity"]),
            // Per-endpoint hit counters: keyed by the full path, so the overview
            // shows the real endpoint without a hand-kept mapping. Idle routes
            // report 0. These are endpoint hits, not route outcomes, and are kept
            // out of the KPI total (see `endpoint_path_labels`).
            ("/v1/messages", &["/v1/messages"]),
            ("/v1/realtime", &["/v1/realtime"]),
            ("/v1/embeddings", &["/v1/embeddings"]),
            ("/v1/rerank", &["/v1/rerank"]),
            ("/v1/audio/transcriptions", &["/v1/audio/transcriptions"]),
            ("/v1/audio/speech", &["/v1/audio/speech"]),
            ("/v1/audio/diarize", &["/v1/audio/diarize"]),
            ("/v1/video/generations", &["/v1/video/generations"]),
            ("/v1/models", &["/v1/models"]),
        ]
    }

    /// Endpoint-hit labels. Counted once per request by the router middleware,
    /// NOT part of `backend_labels`: a `/v1/messages` call is also routed (and
    /// counted) as an inference request, so adding it to the KPI would count
    /// it twice. `/v1/chat/completions`, `/v1/images/generations` and
    /// `/v1/rag/extract` are already counted by their route labels and are
    /// deliberately absent here.
    pub fn endpoint_path_labels() -> &'static [&'static str] {
        &[
            "/v1/messages",
            "/v1/realtime",
            "/v1/embeddings",
            "/v1/rerank",
            "/v1/audio/transcriptions",
            "/v1/audio/speech",
            "/v1/audio/diarize",
            "/v1/video/generations",
            "/v1/models",
        ]
    }

    /// The endpoint-hit label for a request path, if the path is counted.
    pub fn endpoint_path_label(path: &str) -> Option<&'static str> {
        Self::endpoint_path_labels()
            .iter()
            .copied()
            .find(|l| *l == path)
    }

    pub fn fallback_reasons() -> &'static [&'static str] {
        &[
            "primary_failed",
            "quality_low",
            "timeout",
            "backend_unavailable",
            "extraction_backend_unavailable",
        ]
    }

    pub fn record_fallback(&self, reason: &str) {
        self.fallback_triggered.with_label_values(&[reason]).inc();
    }

    pub fn guardrail_actions() -> &'static [&'static str] {
        &["allow", "flag", "mask", "block", "cloak"]
    }

    pub fn pii_entity_types() -> &'static [&'static str] {
        &[
            "PERSON",
            "EMAIL_ADDRESS",
            "PHONE_NUMBER",
            "IBAN_CODE",
            "CREDIT_CARD",
            "IP_ADDRESS",
            "SECRET",
            "OTHER",
        ]
    }

    pub fn record_guardrail_decision(&self, action: &str) {
        self.guardrail_decisions.with_label_values(&[action]).inc();
    }

    pub fn record_pii_detection(&self, entity_type: &str) {
        self.pii_detections.with_label_values(&[entity_type]).inc();
    }

    pub fn record_request_origin(&self, origin: &str) {
        let trimmed = origin.trim();
        let key = if trimmed.is_empty() {
            "unknown".to_string()
        } else {
            trimmed
                .chars()
                .take(MAX_ORIGIN_KEY_CHARS)
                .collect::<String>()
        };
        let mut cache = self.origin_counts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = cache.get_mut(&key) {
            *count = count.saturating_add(1);
        } else {
            cache.put(key, 1);
        }
    }

    pub fn get_origin_counts(&self) -> HashMap<String, u64> {
        let cache = self.origin_counts.lock().unwrap_or_else(|e| e.into_inner());
        cache.iter().map(|(k, v)| (k.clone(), *v)).collect()
    }
}

// ============================================================================
// AXUM ROUTES
// ============================================================================

pub async fn metrics_handler() -> impl IntoResponse {
    let families = prometheus::default_registry().gather();
    let encoder = TextEncoder::new();
    let mut buffer = Vec::new();
    if let Err(e) = encoder.encode(&families, &mut buffer) {
        error!("Prometheus metrics encode error: {e}");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; charset=utf-8",
            )],
            "Failed to encode metrics".to_string(),
        );
    }
    match String::from_utf8(buffer) {
        Ok(body) => (
            StatusCode::OK,
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; version=0.0.4; charset=utf-8",
            )],
            body,
        ),
        Err(e) => {
            error!("Prometheus metrics UTF-8 error: {e}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                [(
                    axum::http::header::CONTENT_TYPE,
                    "text/plain; charset=utf-8",
                )],
                "Failed to encode metrics as UTF-8".to_string(),
            )
        }
    }
}

pub fn build_router<S: Clone + Send + Sync + 'static>() -> Router<S> {
    Router::new().route("/metrics", get(metrics_handler))
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    #[tokio::test]
    async fn init_pre_seeds_all_backend_and_endpoint_path_labels() {
        let _metrics = MetricsRegistry::init();
        let resp = metrics_handler().await.into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();

        for label in MetricsRegistry::backend_labels() {
            assert!(
                text.contains(&format!("selected_backend=\"{label}\"")),
                "missing backend label {label} in /metrics output"
            );
        }
        for path in MetricsRegistry::endpoint_path_labels() {
            assert!(
                text.contains(&format!("selected_backend=\"{path}\"")),
                "missing endpoint_path_label {path} in /metrics output"
            );
        }
    }

    #[tokio::test]
    async fn init_pre_seeds_governance_metrics() {
        let _metrics = MetricsRegistry::init();
        let resp = metrics_handler().await.into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();

        assert!(
            text.contains("cascade_guardrail_decisions_total"),
            "missing cascade_guardrail_decisions_total in /metrics output"
        );
        for action in MetricsRegistry::guardrail_actions() {
            assert!(
                text.contains(&format!("action=\"{action}\"")),
                "missing guardrail action label {action} in /metrics output"
            );
        }
        assert!(
            text.contains("cascade_pii_detections_total"),
            "missing cascade_pii_detections_total in /metrics output"
        );
        for entity in MetricsRegistry::pii_entity_types() {
            assert!(
                text.contains(&format!("entity_type=\"{entity}\"")),
                "missing pii entity label {entity} in /metrics output"
            );
        }
    }

    #[test]
    fn origin_counts_are_bounded_by_lru_and_poison_tolerant() {
        let metrics = MetricsRegistry::init();
        for i in 0..700 {
            metrics.record_request_origin(&format!("origin-{i}"));
        }
        let counts = metrics.get_origin_counts();
        assert_eq!(counts.len(), MAX_TRACKED_ORIGINS);
        assert!(counts.contains_key("origin-699"));
        assert!(!counts.contains_key("origin-0"));

        metrics.record_request_origin("origin-699");
        assert_eq!(metrics.get_origin_counts().get("origin-699"), Some(&2));

        // Poison the mutex and confirm reads/writes do not panic.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = metrics.origin_counts.lock().unwrap();
            panic!("intentional poison");
        }));
        metrics.record_request_origin("after-poison");
        assert_eq!(metrics.get_origin_counts().get("after-poison"), Some(&1));
    }
}

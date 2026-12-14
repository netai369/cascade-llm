use crate::config::AppConfig;
use crate::db::Db;
use crate::intent_routing;
use crate::language;
use crate::types::*;
use crate::usage::UsageEvent;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use futures_util::stream::StreamExt;
use http_body_util::BodyExt;
use lru::LruCache;
use moka::future::Cache;
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Semaphore;
use tracing::{info, warn};

/// Highest keyword score (see `keyword_score`) that still counts as a "simple"
/// prompt. Any complexity marker at all pushes the request to the main model:
/// one code fence is 0.25, one list item 0.1, one keyword 0.2. Keeping this at
/// 0.0 makes the rule "no marker means simple", which is the conservative
/// direction for a router whose whole job is to avoid downgrading real work.
const HYBRID_MAX_KEYWORD_SCORE: f64 = 0.0;

static GOVERNANCE_REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Per-message Tier-2 NER spans grouped by message index for the cloaker.
type Tier2SpanGroups = Vec<(usize, Vec<crate::pii::PiiSpan>)>;

/// Unique per-request governance id (timestamp + atomic counter, hashed).
pub fn new_governance_request_id() -> String {
    let counter = GOVERNANCE_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let digest = crate::crypto::sha256_hex(format!("{nanos}-{counter}").as_bytes());
    format!("req-{}", &digest[..16])
}

/// Detector config from the persisted `pii_settings` blob, else defaults.
pub fn pii_detector_config_from_db(db: &crate::db::Db) -> crate::pii::PiiDetectorConfig {
    let mut cfg = crate::pii::PiiDetectorConfig::default();
    let raw = match db.load_config("pii_settings") {
        Ok(Some(raw)) => raw,
        _ => return cfg,
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return cfg;
    };
    if let Some(arr) = value.get("enabled_entities").and_then(|v| v.as_array()) {
        cfg.enabled_entities = Some(
            arr.iter()
                .filter_map(|v| v.as_str())
                .map(crate::pii::canonical_entity)
                .collect(),
        );
    }
    if let Some(arr) = value
        .get("require_person_context")
        .and_then(|v| v.as_array())
    {
        cfg.require_person_context = arr
            .iter()
            .filter_map(|v| v.as_str())
            .map(crate::pii::canonical_entity)
            .collect();
    }
    for key in ["allowlist", "allowlist_phrases"] {
        if let Some(arr) = value.get(key).and_then(|v| v.as_array()) {
            for phrase in arr.iter().filter_map(|v| v.as_str()) {
                cfg.allowlist.add_phrase(phrase);
            }
        }
    }
    cfg
}

/// Entities active when no `pii_settings` override is stored (all Tier-1
/// detectors except `URL` / `DATE_TIME`, mirroring `enabled_entities: None`).
pub fn default_active_pii_entities() -> Vec<String> {
    crate::pii::ALL_ENTITY_METADATA
        .iter()
        .filter(|(id, ..)| *id != "URL" && *id != "DATE_TIME")
        .map(|(id, ..)| (*id).to_string())
        .collect()
}

fn native_service_action(engine: &str) -> Option<String> {
    let action = match engine.to_ascii_lowercase().as_str() {
        "vmlx" | "mlx" => "Start the vmlx/MLX server on the registered Mac host URL.",
        "inferencer" => "Start the Inferencer service on the registered Mac host URL.",
        "llamacpp" | "llama.cpp" => "Start llama-server on the registered host URL.",
        "sd.cpp" | "sd-cpp" => "Start sd.cpp on the registered host URL.",
        _ => return None,
    };
    Some(action.to_string())
}

pub async fn fetch_large_model_multimodal_async(capability_url: &str) -> Option<bool> {
    let url = capability_url.trim_end_matches('/');
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .connect_timeout(Duration::from_secs(3))
        .build()
        .ok()?;
    match client.get(url).send().await {
        Ok(resp) => {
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
                warn!(
                    "Multimodal capability endpoint returned HTTP {}: {}",
                    status,
                    body.trim()
                );
                None
            }
        }
        Err(e) => {
            warn!("Failed to fetch multimodal capability endpoint (main inference server not ready?): {}", e);
            None
        }
    }
}

const CIRCUIT_BREAKER_MAX_ENTRIES: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CircuitPhase {
    Closed,
    Open { opened_at: Instant },
    HalfOpen { probe_started_at: Instant },
}

#[derive(Debug, Clone)]
struct CircuitEntry {
    failures: Vec<Instant>,
    phase: CircuitPhase,
}

impl CircuitEntry {
    fn new() -> Self {
        Self {
            failures: Vec::new(),
            phase: CircuitPhase::Closed,
        }
    }
}

#[derive(Debug, Clone)]
struct CircuitBreaker {
    entries: Arc<tokio::sync::Mutex<LruCache<String, CircuitEntry>>>,
    threshold: u32,
    reset_duration: Duration,
}

impl CircuitBreaker {
    fn new(threshold: u32, reset_duration_secs: u64) -> Self {
        let cap = NonZeroUsize::new(CIRCUIT_BREAKER_MAX_ENTRIES).expect("non-zero capacity");
        Self {
            entries: Arc::new(tokio::sync::Mutex::new(LruCache::new(cap))),
            threshold: threshold.max(1),
            reset_duration: Duration::from_secs(reset_duration_secs),
        }
    }

    async fn record_failure(&self, url: &str) {
        let mut entries = self.entries.lock().await;
        let now = Instant::now();
        let entry = entries.get_or_insert_mut(url.to_string(), CircuitEntry::new);
        entry.failures.push(now);
        entry
            .failures
            .retain(|t| now.duration_since(*t) < self.reset_duration);
        match entry.phase {
            CircuitPhase::HalfOpen { .. } | CircuitPhase::Open { .. } => {
                entry.phase = CircuitPhase::Open { opened_at: now };
            }
            CircuitPhase::Closed => {
                if entry.failures.len() as u32 >= self.threshold {
                    entry.phase = CircuitPhase::Open { opened_at: now };
                }
            }
        }
        warn!(
            "Circuit breaker: {} failures for {} in last {}s (phase={:?})",
            entry.failures.len(),
            url,
            self.reset_duration.as_secs(),
            entry.phase
        );
    }

    async fn is_open(&self, url: &str) -> bool {
        let mut entries = self.entries.lock().await;
        let Some(entry) = entries.get_mut(url) else {
            return false;
        };
        let now = Instant::now();
        match entry.phase {
            CircuitPhase::Closed => false,
            CircuitPhase::Open { opened_at } => {
                if now.duration_since(opened_at) < self.reset_duration {
                    true
                } else {
                    entry.phase = CircuitPhase::HalfOpen {
                        probe_started_at: now,
                    };
                    info!("Circuit breaker half-open single probe for {}", url);
                    false
                }
            }
            CircuitPhase::HalfOpen { probe_started_at } => {
                if now.duration_since(probe_started_at) >= self.reset_duration {
                    entry.phase = CircuitPhase::HalfOpen {
                        probe_started_at: now,
                    };
                    false
                } else {
                    true
                }
            }
        }
    }

    async fn record_success(&self, url: &str) {
        let mut entries = self.entries.lock().await;
        if entries.pop(url).is_some() {
            info!("Circuit breaker reset for {}", url);
        }
    }
}

#[derive(Debug, Clone)]
struct LoadTracker {
    request_count: Arc<AtomicU64>,
    total_complexity: Arc<AtomicU64>,
}

impl Default for LoadTracker {
    fn default() -> Self {
        Self {
            request_count: Arc::new(AtomicU64::new(0)),
            total_complexity: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl LoadTracker {
    fn record(&self, complexity: f64) {
        self.request_count.fetch_add(1, Ordering::Relaxed);
        self.total_complexity
            .fetch_add((complexity * 100.0) as u64, Ordering::Relaxed);
    }
}

/// Maximum downloaded image size (20 MiB) to protect against OOM DoS.
const MAX_IMAGE_DOWNLOAD_BYTES: usize = 20 * 1024 * 1024;
/// Maximum HTTP redirect hops followed when downloading remote images.
const MAX_IMAGE_REDIRECTS: usize = 3;

/// Truncates `s` to at most `max_bytes` on a valid UTF-8 char boundary.
pub(crate) fn truncate_str(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub fn is_blocked_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let octets = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || v4.is_documentation()
                || octets[0] == 0
                // CGNAT 100.64.0.0/10
                || (octets[0] == 100 && (octets[1] & 0b1100_0000) == 64)
                // Benchmarking 198.18.0.0/15
                || (octets[0] == 198 && (octets[1] & 0xfe) == 18)
                // Reserved 240.0.0.0/4
                || octets[0] >= 240
        }
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_blocked_ip(std::net::IpAddr::V4(mapped));
            }
            let segs = v6.segments();
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                // ULA fc00::/7
                || (segs[0] & 0xfe00) == 0xfc00
                // Link-local fe80::/10
                || (segs[0] & 0xffc0) == 0xfe80
                // Deprecated site-local fec0::/10
                || (segs[0] & 0xffc0) == 0xfec0
        }
    }
}

async fn validate_external_image_url(
    raw: &str,
    allow_private: bool,
) -> Result<reqwest::Url, String> {
    let parsed = reqwest::Url::parse(raw).map_err(|e| format!("invalid url: {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!("disallowed url scheme {:?}", parsed.scheme()));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| "missing url host".to_string())?;
    let clean_host = host.trim_matches(|c| c == '[' || c == ']');
    if !allow_private {
        let lower_host = clean_host.to_ascii_lowercase();
        if lower_host == "localhost"
            || lower_host.ends_with(".localhost")
            || lower_host.ends_with(".local")
            || lower_host.ends_with(".internal")
        {
            return Err(format!("blocked private/internal hostname {clean_host}"));
        }
    }
    if let Ok(ip) = clean_host.parse::<std::net::IpAddr>() {
        if !allow_private && is_blocked_ip(ip) {
            return Err(format!("blocked non-public ip {ip}"));
        }
        return Ok(parsed);
    }
    let port = parsed.port_or_known_default().unwrap_or(80);
    let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((clean_host, port))
        .await
        .map_err(|e| format!("dns lookup failed for {clean_host}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("dns returned no addresses for {clean_host}"));
    }
    if !allow_private {
        for addr in &addrs {
            if is_blocked_ip(addr.ip()) {
                return Err(format!(
                    "resolved non-public ip {} for {clean_host}",
                    addr.ip()
                ));
            }
        }
    }
    Ok(parsed)
}

#[derive(Debug)]
pub struct GatewayState {
    pub config: AppConfig,
    pub http_client: Arc<reqwest::Client>,
    /// Long-running generation calls (image/video). Unlike `http_client`, this
    /// has no short idle-read cap: a CPU diffusion backend may produce no bytes
    /// for many minutes before returning the first byte.
    pub media_http_client: Arc<reqwest::Client>,
    image_http_client: Arc<reqwest::Client>,
    circuit_breaker: CircuitBreaker,
    load_tracker: LoadTracker,
    pub session_cache: Cache<String, String>,
    /// Vision pre-pass: the aux model's description of an image, keyed by the
    /// hash of the image payload. The conversation keeps the picture in its
    /// history, so without this every later turn would re-run the aux hop.
    vision_cache: Cache<String, String>,
    image_semaphore: Arc<Semaphore>,
    pub metrics: Arc<crate::cascade_features::MetricsRegistry>,
    pub db: Arc<Db>,
    pub start_time: Instant,
    /// Registry of extraction backends for `/v1/extraction`.
    pub extraction_backends: Arc<tokio::sync::RwLock<Vec<ExtractionBackendEntry>>>,
    /// Round-robin cursor for `/v1/extraction` backend selection.
    extraction_counter: AtomicU64,
    /// Dynamic upstream registry (role -> weighted node pool), managed via the
    /// admin API and probed by the background health checker.
    pub registry: Arc<tokio::sync::RwLock<crate::registry::UpstreamRegistry>>,
    /// Settings-page-controlled runtime values (persisted via Db).
    pub runtime: Arc<tokio::sync::RwLock<crate::types::RuntimeSettings>>,
    /// Usage metering sink (see `usage.rs`). Disabled until `main` installs a
    /// live recorder, so tests and library users pay nothing.
    pub usage: Arc<crate::usage::UsageRecorder>,
    /// Per-tenant fair-share concurrency gate for LLM generation routes.
    pub tenant_limiter: Arc<crate::tenant_limit::TenantLimiter>,
    /// In-memory session store for standalone MD5/admin-key console login.
    pub admin_sessions: Arc<crate::auth::AdminSessionStore>,
    /// Standalone cross-platform `llama.cpp` launcher and hardware detector.
    pub local_runtime: Arc<crate::local_runtime::LocalRuntimeManager>,
    pub services: Arc<crate::services::ServicesManager>,
    /// Kaggle/Colab notebook hosting, MCP/REST credentials and quota watcher.
    pub notebooks: Arc<crate::notebooks::NotebooksManager>,
    /// Short-lived cache for Hugging Face GGUF search and file metadata.
    pub hf_cache: Cache<String, serde_json::Value>,
    /// Sovereign governance manager for per-request policy resolution,
    /// cloak, ZDR, and autonomy posture.
    pub governance: Arc<crate::governance::GovernanceManager>,
}

fn match_marker(content: &str, marker: &str, mode: &str) -> bool {
    if mode == "prefix" {
        content
            .trim_start()
            .to_lowercase()
            .starts_with(&marker.to_lowercase())
    } else {
        content.to_lowercase().contains(&marker.to_lowercase())
    }
}

fn message_text_only(m: &ChatMessage) -> String {
    match &m.content {
        Some(MessageContent::Text(t)) => t.clone(),
        Some(MessageContent::Parts(parts)) => parts
            .iter()
            .filter_map(|p| match p {
                MessageContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        None => String::new(),
    }
}

fn extract_sampling_params(metadata: Option<&serde_json::Value>) -> (Option<f32>, Option<u32>) {
    let Some(sampling) = metadata.and_then(|m| m.get("_cascade_sampling")) else {
        return (None, None);
    };
    let top_p = sampling
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let top_k = sampling
        .get("top_k")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32);
    (top_p, top_k)
}

fn clamp_max_output_tokens(body_json: &mut serde_json::Value, max_output_tokens: Option<u32>) {
    let Some(limit) = max_output_tokens else {
        return;
    };
    let Some(obj) = body_json.as_object_mut() else {
        return;
    };
    for field in ["max_tokens", "max_completion_tokens"] {
        if let Some(val) = obj.get_mut(field) {
            if let Some(requested) = val.as_u64() {
                if requested > u64::from(limit) {
                    *val = serde_json::json!(limit);
                }
            }
        }
    }
}

fn clamp_request_max_output_tokens(
    payload: &mut ChatCompletionRequest,
    max_output_tokens: Option<u32>,
) {
    let Some(limit) = max_output_tokens else {
        return;
    };
    if let Some(requested) = payload.max_tokens {
        if requested > limit {
            info!(
                "MAX_TOKENS_CLAMP: requested={} limit={} (engine graph ceiling)",
                requested, limit
            );
            payload.max_tokens = Some(limit);
        }
    }
    if let Some(val) = payload.extra.get_mut("max_completion_tokens") {
        if let Some(requested) = val.as_u64() {
            if requested > u64::from(limit) {
                info!(
                    "MAX_TOKENS_CLAMP: max_completion_tokens={} limit={} (engine graph ceiling)",
                    requested, limit
                );
                *val = serde_json::json!(limit);
            }
        }
    }
}

fn prepare_openai_upstream_body(
    clean: &ChatCompletionRequest,
    top_p: Option<f32>,
    top_k: Option<u32>,
    max_output_tokens: Option<u32>,
) -> serde_json::Value {
    let mut v = serde_json::to_value(clean).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(obj) = v.as_object_mut() {
        if let Some(tp) = top_p {
            obj.insert("top_p".to_string(), serde_json::json!(tp));
        }
        if let Some(tk) = top_k {
            obj.insert("top_k".to_string(), serde_json::json!(tk));
        }
    }
    clamp_max_output_tokens(&mut v, max_output_tokens);
    v
}

fn anthropic_endpoint_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    if lower.ends_with("/messages") {
        trimmed.to_string()
    } else if lower.ends_with("/v1") {
        format!("{}/messages", trimmed)
    } else if lower.ends_with("/chat/completions") {
        let base = &trimmed[..trimmed.len() - "/chat/completions".len()];
        format!("{}/messages", base.trim_end_matches('/'))
    } else {
        format!("{}/v1/messages", trimmed)
    }
}

#[derive(Debug, Clone, Default)]
struct ProxyBackendOpts<'a> {
    monitor_fallback: bool,
    provider: Option<&'a str>,
}

impl GatewayState {
    pub fn new(
        config: AppConfig,
        metrics: Arc<crate::cascade_features::MetricsRegistry>,
        db: Arc<Db>,
    ) -> Self {
        let config_clone = config.clone();
        let _governance_mgr = crate::governance::GovernanceManager::new(db.clone(), &config_clone);
        let http_client = Arc::new(
            reqwest::Client::builder()
                // Keep-alive across requests: pool_max_idle_per_host(0)
                // disabled reuse and forced a new TCP+TLS handshake per call.
                .pool_max_idle_per_host(32)
                .pool_idle_timeout(Duration::from_secs(90))
                .connect_timeout(Duration::from_secs(5))
                // Total ceiling for batch calls; long SSE streams are bounded
                // by the idle read_timeout below rather than an absolute cap.
                .timeout(Duration::from_secs(1800))
                .read_timeout(Duration::from_secs(180))
                .build()
                .expect("Failed to build reqwest client"),
        );

        let image_http_client = Arc::new(
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(5))
                .timeout(Duration::from_secs(30))
                .read_timeout(Duration::from_secs(15))
                .build()
                .expect("Failed to build image reqwest client"),
        );

        let media_http_client = Arc::new(
            reqwest::Client::builder()
                .pool_max_idle_per_host(8)
                .pool_idle_timeout(Duration::from_secs(90))
                .connect_timeout(Duration::from_secs(5))
                // CPU image/video generation can run for many minutes before
                // the upstream writes a response; do not abort on idle reads.
                .timeout(Duration::from_secs(3600))
                .read_timeout(Duration::from_secs(3600))
                .build()
                .expect("Failed to build media reqwest client"),
        );

        Self {
            circuit_breaker: CircuitBreaker::new(config.cb_threshold, config.cb_reset_secs),
            load_tracker: LoadTracker::default(),
            session_cache: Cache::builder()
                .max_capacity(10_000)
                .time_to_live(Duration::from_secs(3600))
                .build(),
            vision_cache: Cache::builder()
                .max_capacity(64)
                .time_to_live(Duration::from_secs(3600))
                .build(),
            image_semaphore: Arc::new(Semaphore::new(config.max_concurrent_images)),
            extraction_backends: Arc::new(tokio::sync::RwLock::new(
                config.build_extraction_backends(),
            )),
            extraction_counter: AtomicU64::new(0),
            registry: Arc::new(tokio::sync::RwLock::new(
                crate::registry::UpstreamRegistry::default(),
            )),
            usage: crate::usage::UsageRecorder::disabled(),
            tenant_limiter: Arc::new(crate::tenant_limit::TenantLimiter::new(
                crate::tenant_limit::TenantLimitConfig::from_env(),
            )),
            admin_sessions: Arc::new(crate::auth::AdminSessionStore::new()),
            local_runtime: Arc::new(crate::local_runtime::LocalRuntimeManager::new()),
            services: Arc::new(crate::services::ServicesManager::new()),
            notebooks: Arc::new(crate::notebooks::NotebooksManager::new()),
            hf_cache: Cache::builder()
                .max_capacity(256)
                .time_to_live(Duration::from_secs(300))
                .build(),
            runtime: Arc::new(tokio::sync::RwLock::new(crate::types::RuntimeSettings {
                router_threshold: config.router_threshold,
                confidence_threshold: config.confidence_threshold,
                route_tools_to_large: config.route_tools_to_large,
                default_route: config.default_route.clone(),
                hybrid_auto: config.hybrid_auto,
                hybrid_aux_max_chars: config.hybrid_aux_max_chars,
                marker_mode: config.marker_mode.clone(),
                tts_url: config.tts_url.clone(),
                stt_url: config.stt_url.clone(),
                providers: Vec::new(),
            })),
            config: config_clone,
            governance: Arc::new(crate::governance::GovernanceManager::new(
                db.clone(),
                &config,
            )),
            http_client,
            media_http_client,
            image_http_client,
            metrics,
            db,
            start_time: Instant::now(),
        }
    }

    fn complexity_terms(lang: &str) -> (&'static [&'static str], &'static [&'static str]) {
        let keywords: &'static [&'static str] = match lang {
            "de" => &["analysiere", "schreibe", "experte", "logik", "komplex"],
            "fr" => &["analyser", "écrire", "expert", "logique", "complexe"],
            "es" => &["analizar", "escribir", "experto", "lógica", "complejo"],
            "it" => &["analizza", "scrivi", "esperto", "logica", "complesso"],
            "pl" => &["analizuj", "napisz", "ekspert", "logika", "skomplikowany"],
            "hu" => &["elemezd", "írj", "szakértő", "logika", "komplex"],
            _ => &[
                "analyze deeply",
                "write code",
                "expert",
                "reasoning",
                "logic",
                "complex",
            ],
        };
        let indicators: &'static [&'static str] = match lang {
            "de" => &[
                "analysiere tief",
                "schreibe code",
                "experte",
                "logik",
                "komplex",
                "schritt 1",
                "schritt 2",
                "erstens",
                "zweitens",
                "dritten",
                "architektur",
                "infrastruktur",
                "debuggen",
                "optimieren",
                "refaktorisieren",
                "theorem",
                "beweis",
                "berechnen",
                "gleichung",
                "ableitung",
            ],
            "fr" => &[
                "analyser en détail",
                "écrire du code",
                "expert",
                "logique",
                "complexe",
                "étape 1",
                "étape 2",
                "premièrement",
                "deuxièmement",
                "troisièmement",
                "architecture",
                "infrastructure",
                "déboguer",
                "optimiser",
                "refactoriser",
                "théorème",
                "preuve",
                "calculer",
                "équation",
                "dérivée",
            ],
            "es" => &[
                "analizar profundamente",
                "escribir código",
                "experto",
                "lógica",
                "complejo",
                "paso 1",
                "paso 2",
                "primero",
                "segundo",
                "tercero",
                "arquitectura",
                "infraestructura",
                "depurar",
                "optimizar",
                "refactorizar",
                "teorema",
                "prueba",
                "calcular",
                "ecuación",
                "derivada",
            ],
            "it" => &[
                "analizza approfonditamente",
                "scrivi codice",
                "esperto",
                "logica",
                "complesso",
                "passo 1",
                "passo 2",
                "prima",
                "seconda",
                "terza",
                "architettura",
                "infrastruttura",
                "debuggare",
                "ottimizzare",
                "refattorizzare",
                "teorema",
                "prova",
                "calcolare",
                "equazione",
                "derivata",
            ],
            "pl" => &[
                "analizuj głęboko",
                "napisz kod",
                "ekspert",
                "logika",
                "skomplikowany",
                "krok 1",
                "krok 2",
                "pierwszy",
                "drugi",
                "trzeci",
                "architektura",
                "infrastruktura",
                "debugować",
                "zoptymalizować",
                "refaktoryzować",
                "twierdzenie",
                "dowód",
                "obliczyć",
                "równanie",
                "pochodna",
            ],
            "hu" => &[
                "elemezd mélyen",
                "írj kódot",
                "szakértő",
                "logika",
                "komplex",
                "1. lépés",
                "2. lépés",
                "elsőként",
                "másodikként",
                "harmadik",
                "architektúra",
                "infrastruktúra",
                "hibakeresés",
                "optimalizálás",
                "refaktorálás",
                "tétel",
                "bizonyíték",
                "számít",
                "egyenlet",
                "derivál",
            ],
            _ => &[
                "analyze deeply",
                "write code",
                "expert",
                "reasoning",
                "logic",
                "complex",
                "step 1",
                "step 2",
                "first,",
                "second,",
                "third,",
                "architecture",
                "infrastructure",
                "debug",
                "optimize",
                "refactor",
                "theorem",
                "proof",
                "calculate",
                "compute",
                "equation",
                "derivative",
            ],
        };
        (keywords, indicators)
    }

    fn evaluate_complexity(&self, messages: &[ChatMessage]) -> f64 {
        let detected_lang = language::detect_language(messages);
        let mut total_chars = 0;
        let mut keyword_score = 0.0;
        let (keywords, complex_indicators) = Self::complexity_terms(detected_lang);

        for msg in messages {
            if let Some(ref content) = msg.content {
                match content {
                    MessageContent::Text(text) => {
                        total_chars += text.len();
                        let lower = text.to_lowercase();
                        for keyword in keywords {
                            if lower.contains(keyword) {
                                keyword_score += 0.2;
                            }
                        }
                        for indicator in complex_indicators {
                            if lower.contains(indicator) {
                                keyword_score += 0.15;
                            }
                        }
                        let code_block_count = text.matches("```").count() / 2;
                        keyword_score += code_block_count as f64 * 0.25;
                        let list_patterns = ["\n1.", "\n2.", "\n3.", "\n1)", "\na)", "\na."];
                        let list_count = list_patterns
                            .iter()
                            .map(|p| text.matches(p).count())
                            .sum::<usize>();
                        keyword_score += list_count as f64 * 0.1;
                    }
                    MessageContent::Parts(parts) => {
                        for part in parts {
                            match part {
                                MessageContentPart::Text { text } => {
                                    total_chars += text.len();
                                    let lower = text.to_lowercase();
                                    for keyword in keywords {
                                        if lower.contains(keyword) {
                                            keyword_score += 0.2;
                                        }
                                    }
                                    for indicator in complex_indicators {
                                        if lower.contains(indicator) {
                                            keyword_score += 0.15;
                                        }
                                    }
                                    let code_block_count = text.matches("```").count() / 2;
                                    keyword_score += code_block_count as f64 * 0.25;
                                    let list_patterns =
                                        ["\n1.", "\n2.", "\n3.", "\n1)", "\na)", "\na."];
                                    let list_count = list_patterns
                                        .iter()
                                        .map(|p| text.matches(p).count())
                                        .sum::<usize>();
                                    keyword_score += list_count as f64 * 0.1;
                                }
                                MessageContentPart::ImageUrl { .. } => {
                                    total_chars += 100;
                                }
                                MessageContentPart::InputAudio { .. } => {
                                    total_chars += 500;
                                }
                                MessageContentPart::File { .. } => {
                                    total_chars += 300;
                                }
                                MessageContentPart::Other(_) => {}
                            }
                        }
                    }
                }
            }
        }

        let char_score = (total_chars as f64 / 1000.0).min(1.0);
        let score = 0.5 * char_score + 0.5 * keyword_score.min(1.0);
        score.clamp(0.0, 1.0)
    }

    async fn pick_model(&self, has_image: bool, complexity: f64, tier: &str) -> (bool, String) {
        // NOTE: `has_image` is passed as "has image OR audio" by the caller —
        // the aux model takes both, the text-only main model neither.
        let rt = self.runtime.read().await;
        let router_threshold = rt.router_threshold;
        let large_url = self.config.large_text_url.clone();
        let small_url = self.config.small_mllm_url.clone();

        if tier == "premium" {
            info!("PREMIUM TIER: routing to large model");
            return (false, large_url);
        }

        if has_image && !self.config.large_model_multimodal {
            info!("MODEL SELECTION: image + text-only large -> auxiliary multimodal");
            return (true, small_url);
        }

        let use_small = complexity <= router_threshold;
        info!(
            "MODEL SELECTION: complexity {:.2} vs threshold {:.2} -> {}",
            complexity,
            router_threshold,
            if use_small { "small" } else { "large" }
        );
        if use_small {
            (true, small_url)
        } else {
            (false, large_url)
        }
    }

    // =========================================================================
    // MULTI-ENDPOINT ROUTING  (OCR / Document / Agent-Compression / Inference)
    // =========================================================================

    /// Extracts a backend route hint from request headers.
    fn header_route_hint(&self, headers: &HeaderMap) -> Option<String> {
        for name in [
            "x-cascade-route",
            "x-cascade-mode",
            "x-router-mode",
            "x-route-mode",
            "x-router",
        ] {
            if let Some(v) = headers.get(name) {
                if let Ok(s) = v.to_str() {
                    let s = s.trim().to_lowercase();
                    if !s.is_empty() {
                        return Some(s);
                    }
                }
            }
        }
        None
    }

    /// True when the request carries an explicit header asking for the auxiliary
    /// backend. Narrow: only the *header* channel counts (body hints keep their
    /// existing, image-gated behaviour).
    fn has_explicit_aux_header(&self, headers: &HeaderMap) -> bool {
        self.header_route_hint(headers)
            .map(|h| Self::hint_to_decision(&h) == RouteDecision::Auxiliary)
            .unwrap_or(false)
    }

    /// Extracts a backend route hint from the request body (metadata / top-level `route`).
    fn payload_route_hint(&self, payload: &ChatCompletionRequest) -> Option<String> {
        if let Some(r) = &payload.route_hint {
            let r = r.trim().to_lowercase();
            if !r.is_empty() {
                return Some(r);
            }
        }
        if let Some(meta) = &payload.metadata {
            if let Some(obj) = meta.as_object() {
                for key in ["route", "mode", "target", "routing"] {
                    if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                        let v = v.trim().to_lowercase();
                        if !v.is_empty() {
                            return Some(v);
                        }
                    }
                }
            }
        }
        None
    }

    /// Maps a hint string to a concrete route decision.
    ///
    /// Accepts both the short aliases and the canonical resource names the
    /// settings page documents as `x-cascade-route` values
    /// (`inference-server`, `auxiliary-server`, `auto-small`, `auto-large`,
    /// `session-affinity`). Without the canonical names, `auxiliary-server`
    /// silently fell through to `Inference` — the opposite of what the docs
    /// promise (regression caught wiring voice-chat-v2's realtime path).
    fn hint_to_decision(hint: &str) -> RouteDecision {
        match hint {
            "ocr" | "vision" | "document" | "doc" | "docparse" | "vlm" | "image" | "images" => {
                RouteDecision::Ocr
            }
            "aux" | "auxiliary" | "auxiliary-server" | "small" | "small-server" | "compression"
            | "compress" | "compaction" | "summary" | "summarize" | "subagent" | "agent" => {
                RouteDecision::Auxiliary
            }
            "auto" | "adaptive" | "complexity" | "legacy" | "auto-small" | "auto-large"
            | "session-affinity" => RouteDecision::Auto,
            "inference" | "inference-server" | "main" | "large" | "large-server" => {
                RouteDecision::Inference
            }
            // Unknown hints keep the historical behavior: treat as main.
            _ => RouteDecision::Inference,
        }
    }

    /// True when the conversation carries image content (Condition A signal).
    fn has_image(&self, payload: &ChatCompletionRequest) -> bool {
        payload.messages.iter().any(|m| match &m.content {
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .any(|p| matches!(p, MessageContentPart::ImageUrl { .. })),
            _ => false,
        })
    }

    /// True when the conversation carries audio content. The aux model
    /// (Gemma) can take audio; the text-only main model cannot — an audio
    /// payload forwarded to main is rejected by the engine.
    fn has_audio(&self, payload: &ChatCompletionRequest) -> bool {
        payload.messages.iter().any(|m| match &m.content {
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .any(|p| matches!(p, MessageContentPart::InputAudio { .. })),
            _ => false,
        })
    }

    /// True when the conversation contains uploaded file attachments / document artifacts.
    fn has_file_attachment(&self, payload: &ChatCompletionRequest) -> bool {
        payload.messages.iter().any(|m| match &m.content {
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .any(|p| matches!(p, MessageContentPart::File { .. })),
            _ => false,
        })
    }

    /// The instruction the vision pre-pass sends to the aux model.
    ///
    /// It is deliberately NEUTRAL: the description must describe the IMAGE,
    /// not answer the user's question — answering is the main model's job.
    /// A neutral instruction also makes the description cacheable per image:
    /// the same picture yields the same description in every later turn of
    /// the conversation.
    const VISION_PROMPT_EN: &'static str = "Describe the contents of the image objectively and precisely: setting, people, objects, visible text (signs, labels, logos), and framing. Respond concisely and without speculating.";
    const VISION_PROMPT_DE: &'static str = "Beschreibe den Inhalt des Bildes sachlich und praezise: Ort, Personen, Objekte, sichtbare Beschriftungen (Schilder, Schriftzuege, Logos) und Bildausschnitt. Antworte auf Deutsch und ohne zu spekulieren.";
    #[allow(dead_code)]
    const VISION_PROMPT: &'static str = Self::VISION_PROMPT_EN;

    /// A description that sounds like this was written without the picture:
    /// it must NEVER be cached or injected as "the content of the image" —
    /// the main model would repeat the refusal verbatim (measured 2026-11-12:
    /// a 84-char blind answer got injected and the turn said "Da mir das
    /// Bild nicht zur Verfügung gestellt wurde…").
    const VISION_REFUSAL_MARKERS: &'static [&'static str] = &[
        "ich kann das bild nicht",
        "kein bild",
        "nicht beschreiben",
        "no image",
        "cannot see",
        "cannot view",
        "cannot describe",
        "i can't",
        "i cannot",
    ];

    /// Rule appended to the system prompt when a vision pre-pass ran.
    ///
    /// Without it the main model reads the description as "a description
    /// somebody else gave me" and answers "I cannot analyse images" — or
    /// reaches for the image-GENERATION tool, because that is the tool whose
    /// roster entry mentions pictures (measured 2026-11-12: "was ist auf dem
    /// foto?" produced an `image_generate` call instead of an answer).
    const VISION_RULE_MARKER_EN: &'static str = "[Gateway Rule: Image Request]";
    const VISION_RULE_MARKER_DE: &'static str = "[Gateway-Regel: Bildanfrage]";

    const VISION_RULE_EN: &'static str = "[Gateway Rule: Image Request] The context contains the description of the attached image — the image has already been analyzed. Answer questions about the image directly from this description. Only call image_generate if the user explicitly wants to generate a NEW image; for questions about an existing image, use web search if needed.";
    const VISION_RULE_DE: &'static str = "[Gateway-Regel: Bildanfrage] Der Kontext enthaelt die Beschreibung des angehaengten Bildes — das Bild wurde bereits analysiert. Beantworte Fragen ueber das Bild direkt aus dieser Beschreibung. Rufe image_generate NUR auf, wenn der Nutzer ausdruecklich ein NEUES Bild erzeugen lassen will; fuer Fragen ueber ein vorhandenes Bild ist die Websuche (web_search) das passende Werkzeug.";

    fn vision_prompt_for_lang(lang: &str) -> &'static str {
        if lang == "de" {
            Self::VISION_PROMPT_DE
        } else {
            Self::VISION_PROMPT_EN
        }
    }

    fn format_image_description(description: &str, is_german: bool) -> String {
        if is_german {
            format!(
                "[Inhalt des Bildes, vom Vision-Modell beschrieben]\n{}",
                description
            )
        } else {
            format!(
                "[Image content, described by vision model]\n{}",
                description
            )
        }
    }

    /// Stable cache key for one image combined with the vision prompt.
    fn vision_cache_key(image_key: &str, prompt: &str) -> String {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut img_hasher = DefaultHasher::new();
        image_key.hash(&mut img_hasher);
        let mut prompt_hasher = DefaultHasher::new();
        prompt.hash(&mut prompt_hasher);
        format!(
            "{:016x}-{:016x}",
            img_hasher.finish(),
            prompt_hasher.finish()
        )
    }

    /// Build a focused single-image aux request with `vision_prompt` injected
    /// and image parts ordered first (Gemma convention).
    fn prepare_vision_aux_payload(
        base: &ChatCompletionRequest,
        image_url: &str,
        vision_prompt: &str,
    ) -> ChatCompletionRequest {
        let mut aux = base.clone();
        aux.tools = None;
        aux.tool_choice = None;
        aux.functions = None;
        aux.function_call = None;
        aux.stream = Some(false);
        aux.stream_options = None;
        aux.metadata = None;
        aux.route_hint = None;
        aux.max_tokens = Some(768);
        aux.extra.remove("max_completion_tokens");

        let mut chosen_msg = base
            .messages
            .iter()
            .rev()
            .find(|m| {
                matches!(
                    &m.content,
                    Some(MessageContent::Parts(parts))
                        if parts.iter().any(|p| matches!(p, MessageContentPart::ImageUrl { .. }))
                )
            })
            .cloned()
            .unwrap_or_else(|| ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Parts(Vec::new())),
                ..Default::default()
            });
        chosen_msg.role = "user".to_string();
        chosen_msg.tool_calls = None;
        chosen_msg.tool_call_id = None;
        if let Some(MessageContent::Parts(parts)) = &mut chosen_msg.content {
            let mut kept_image = parts
                .iter()
                .find(|p| matches!(p, MessageContentPart::ImageUrl { .. }))
                .cloned();
            if let Some(MessageContentPart::ImageUrl {
                image_url: ref mut target,
            }) = kept_image
            {
                target.url = image_url.to_string();
            }
            let img_part = kept_image.unwrap_or_else(|| MessageContentPart::ImageUrl {
                image_url: ImageUrlTarget {
                    url: image_url.to_string(),
                    ..Default::default()
                },
            });
            *parts = vec![
                img_part,
                MessageContentPart::Text {
                    text: vision_prompt.to_string(),
                },
            ];
        } else {
            chosen_msg.content = Some(MessageContent::Parts(vec![
                MessageContentPart::ImageUrl {
                    image_url: ImageUrlTarget {
                        url: image_url.to_string(),
                        ..Default::default()
                    },
                },
                MessageContentPart::Text {
                    text: vision_prompt.to_string(),
                },
            ]));
        }
        aux.messages = vec![chosen_msg];
        Self::reorder_image_parts_first(&mut aux);
        aux
    }

    /// Describe each image in the conversation with the aux model so the
    /// text-only main model can answer about every image accurately.
    ///
    /// The aux hop is deliberately NOT metered as a separate request: one
    /// client turn is one billable answer, and the main hop that follows is
    /// the one the client sees.
    async fn vision_prepass(
        &self,
        payload: &ChatCompletionRequest,
    ) -> Option<HashMap<String, String>> {
        let urls = self.extract_image_urls(&payload.messages);
        if urls.is_empty() {
            return None;
        }
        let lang = language::detect_language(&payload.messages);
        let vision_prompt = Self::vision_prompt_for_lang(lang);
        self.log_image_forms(payload, "prepass payload");

        let mut descriptions = HashMap::new();
        for raw_url in urls {
            if descriptions.contains_key(&raw_url) {
                continue;
            }
            let raw_key = Self::vision_cache_key(&raw_url, vision_prompt);
            if let Some(hit) = self.vision_cache.get(&raw_key).await {
                info!("VISION_PREPASS: cache hit ({})", truncate_str(&raw_key, 8));
                descriptions.insert(raw_url, hit);
                continue;
            }

            let effective_url = if raw_url.starts_with("data:") {
                raw_url.clone()
            } else {
                self.download_image_as_base64(&raw_url)
                    .await
                    .unwrap_or_else(|| raw_url.clone())
            };
            let content_key = Self::vision_cache_key(&effective_url, vision_prompt);
            if content_key != raw_key {
                if let Some(hit) = self.vision_cache.get(&content_key).await {
                    info!(
                        "VISION_PREPASS: content cache hit ({})",
                        truncate_str(&content_key, 8)
                    );
                    self.vision_cache.insert(raw_key, hit.clone()).await;
                    descriptions.insert(raw_url, hit);
                    continue;
                }
            }

            let mut aux = Self::prepare_vision_aux_payload(payload, &effective_url, vision_prompt);
            let (url, bearer, node) = self
                .resolve_upstream("auxiliary", &self.config.small_mllm_url)
                .await;
            if self.circuit_breaker.is_open(&url).await {
                warn!("VISION_PREPASS: aux circuit breaker open for {}", url);
                return None;
            }
            self.apply_node_model(&mut aux, &node).await;
            self.retarget_aux_model(&mut aux).await;

            let mut request = self.http_client.post(&url).json(&aux);
            if let Some(token) = bearer.as_deref() {
                request = request.bearer_auth(token);
            }
            let response = match request.send().await {
                Ok(r) => r,
                Err(e) => {
                    warn!("VISION_PREPASS: aux unreachable: {}", e);
                    self.circuit_breaker.record_failure(&url).await;
                    return None;
                }
            };
            if !response.status().is_success() {
                warn!("VISION_PREPASS: aux returned HTTP {}", response.status());
                if response.status().as_u16() >= 500 {
                    self.circuit_breaker.record_failure(&url).await;
                }
                return None;
            }
            let body: serde_json::Value = match response.json().await {
                Ok(v) => v,
                Err(e) => {
                    warn!("VISION_PREPASS: unparsable aux answer: {}", e);
                    return None;
                }
            };
            let text = body
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|c| c.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get("content"))
                .and_then(|c| c.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if text.is_empty() {
                warn!("VISION_PREPASS: aux returned an empty description");
                return None;
            }
            if Self::is_vision_refusal(&text) {
                warn!(
                    "VISION_PREPASS: aux answered BLIND ({} chars) — not cached, image never seen",
                    text.len()
                );
                tracing::debug!(
                    "VISION_PREPASS blind preview: {:?}",
                    truncate_str(&text, 120)
                );
                return None;
            }
            self.circuit_breaker.record_success(&url).await;
            self.vision_cache.insert(content_key, text.clone()).await;
            self.vision_cache.insert(raw_key, text.clone()).await;
            descriptions.insert(raw_url, text);
        }

        Some(descriptions)
    }

    /// Replace every image part with its own matching aux description.
    ///
    /// The main model is text-only: an image part makes OVMS reject the whole
    /// request ("This servable supports only text input"), so each media part
    /// becomes text before the turn is forwarded.
    fn replace_media_with_text(
        &self,
        payload: &mut ChatCompletionRequest,
        descriptions: &HashMap<String, String>,
        is_german: bool,
    ) {
        for message in payload.messages.iter_mut() {
            let Some(MessageContent::Parts(parts)) = &mut message.content else {
                continue;
            };
            for part in parts.iter_mut() {
                if let MessageContentPart::ImageUrl { image_url } = part {
                    if let Some(description) = descriptions.get(&image_url.url) {
                        *part = MessageContentPart::Text {
                            text: Self::format_image_description(description, is_german),
                        };
                    }
                }
            }
        }
    }

    /// Append the vision rule to the system prompt (or create one).
    ///
    /// The rule is idempotent: a request that already carries the marker is
    /// left alone, so a re-sent turn cannot stack copies of it.
    fn inject_vision_rule(&self, payload: &mut ChatCompletionRequest, is_german: bool) {
        let rule = if is_german {
            Self::VISION_RULE_DE
        } else {
            Self::VISION_RULE_EN
        };
        let has_marker = |t: &str| {
            t.contains(Self::VISION_RULE_MARKER_EN) || t.contains(Self::VISION_RULE_MARKER_DE)
        };
        for message in payload.messages.iter_mut() {
            if message.role != "system" {
                continue;
            }
            match &mut message.content {
                Some(MessageContent::Text(text)) => {
                    if has_marker(text) {
                        return;
                    }
                    text.push('\n');
                    text.push_str(rule);
                }
                Some(MessageContent::Parts(parts)) => {
                    for part in parts.iter_mut() {
                        if let MessageContentPart::Text { text } = part {
                            if has_marker(text) {
                                return;
                            }
                            text.push('\n');
                            text.push_str(rule);
                            return;
                        }
                    }
                }
                None => {}
            }
            return;
        }
        payload.messages.insert(
            0,
            ChatMessage {
                role: "system".to_string(),
                content: Some(MessageContent::Text(rule.to_string())),
                ..Default::default()
            },
        );
    }

    /// Condition A — document / OCR parsing payloads (PaddleOCR-VL).
    ///
    /// Only *document* traffic (uploaded files, explicit `document`/`ocr` flags,
    /// system-level OCR markers) is routed to the OCR backend. Plain image_url
    /// chats are general vision and fall through to the multimodal inference
    /// model (Qwythos-9B w/ mmproj), which can describe photos — PaddleOCR-VL
    /// is a document/OCR model, not a chat VLM.
    fn is_ocr_payload(&self, payload: &ChatCompletionRequest, marker_mode: &str) -> bool {
        if self.has_file_attachment(payload) {
            // Uploaded documents (PDF/scans) and image attachments go to the OCR server.
            info!("ROUTE_OCR: file attachment detected in payload");
            return true;
        }

        if let Some(meta) = &payload.metadata {
            if let Some(obj) = meta.as_object() {
                for key in ["document", "ocr", "parse_document", "parseDocument"] {
                    if let Some(v) = obj.get(key) {
                        if v.as_bool().unwrap_or(false) {
                            info!("ROUTE_OCR: explicit '{}' flag in metadata", key);
                            return true;
                        }
                        if let Some(s) = v.as_str() {
                            if !s.is_empty() && !s.eq_ignore_ascii_case("false") {
                                info!("ROUTE_OCR: explicit '{}' flag in metadata", key);
                                return true;
                            }
                        }
                    }
                }
            }
        }

        const DOC_MARKERS: &[&str] = &[
            "paddleocr",
            "paddleocr-vl",
            "[ocr]",
            "[document]",
            "<ocr>",
            "<document>",
            "parse document",
            "parse this document",
            "convert document",
            "convert this document",
            "document to markdown",
            "extract text from this document",
            "extract tables",
            "dokument parsen",
            "dokument in markdown",
        ];
        for m in &payload.messages {
            if m.role == "system" {
                let text = message_text_only(m);
                if !text.is_empty() {
                    let low = text.to_lowercase();
                    if DOC_MARKERS
                        .iter()
                        .any(|k| match_marker(&low, k, marker_mode))
                    {
                        info!("ROUTE_OCR: document parsing marker in system message");
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Condition B — agent context compression / summarization payloads.
    /// Only system-level messages carry Hermes compression hooks, so the detector
    /// is scoped to `role == "system"` to avoid hijacking ordinary user content.
    fn is_agent_compression_payload(
        &self,
        payload: &ChatCompletionRequest,
        marker_mode: &str,
    ) -> bool {
        const COMPRESS_MARKERS: &[&str] = &[
            "compression",
            "compress the following",
            "compress the conversation",
            "conversation summary",
            "conversation_summary",
            "summarize the conversation",
            "summarise the conversation",
            "condense the conversation",
            "compact the conversation",
            "context compaction",
            "context_compaction",
            "agent scratchpad",
            "sub-agent",
            "sub_agent",
            "subagent",
            "hermes compression",
        ];
        for m in &payload.messages {
            if m.role == "system" {
                let text = message_text_only(m);
                if !text.is_empty() {
                    let low = text.to_lowercase();
                    if COMPRESS_MARKERS
                        .iter()
                        .any(|k| match_marker(&low, k, marker_mode))
                    {
                        info!("ROUTE_AUXILIARY: compression marker in system message");
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Returns the routing decision for a request based on headers, metadata
    /// and payload structure — the three-condition multi-endpoint dispatcher.
    async fn inspect_route(
        &self,
        payload: &ChatCompletionRequest,
        headers: &HeaderMap,
    ) -> RouteDecision {
        // Explicit request headers (`x-cascade-route`, etc.) are per-request
        // overrides and win over the global `default_route` settings pin.
        if let Some(hint) = self.header_route_hint(headers) {
            let decision = Self::hint_to_decision(&hint);
            if decision == RouteDecision::Ocr {
                // Dynamic OCR route: honoured whenever an active `ocr` node is
                // registered; otherwise content detection decides.
                if self.has_active_role("ocr").await {
                    info!("ROUTE_HEADER_HINT: '{hint}' -> Ocr (active ocr node)");
                    return decision;
                }
                info!("ROUTE_HEADER_HINT: '{hint}' requested OCR — no active ocr node, continuing dispatch");
            } else {
                info!("ROUTE_HEADER_HINT: '{hint}' -> {:?}", decision);
                return decision;
            }
        }

        // Settings-page deterministic short-circuit (default_route).
        if let Some(dr) = self.runtime.read().await.default_route.clone() {
            let d = match dr.to_lowercase().as_str() {
                "inference" => Some(RouteDecision::Inference),
                "auxiliary" => Some(RouteDecision::Auxiliary),
                _ => None,
            };
            if let Some(d) = d {
                info!("ROUTE_DEFAULT: settings pin {:?} (payload ignored)", d);
                return d;
            }
        }

        // Metadata / top-level body hint.
        if let Some(hint) = self.payload_route_hint(payload) {
            let decision = Self::hint_to_decision(&hint);
            if decision == RouteDecision::Ocr && self.has_active_role("ocr").await {
                info!("ROUTE_BODY_HINT: '{hint}' -> ocr");
                return decision;
            }
            if decision == RouteDecision::Auxiliary && !self.has_image(payload) {
                info!("ROUTE_BODY_HINT: '{hint}' -> auxiliary");
                return decision;
            }
            if decision == RouteDecision::Auto {
                info!("ROUTE_BODY_HINT: '{hint}' -> auto (legacy)");
                return decision;
            }
            if decision == RouteDecision::Inference {
                info!("ROUTE_BODY_HINT: '{hint}' -> inference");
                return decision;
            }
        }

        let marker_mode = self.runtime.read().await.marker_mode.clone();
        // Condition B: agent context compression / sub-agent execution.
        if self.is_agent_compression_payload(payload, &marker_mode) {
            return RouteDecision::Auxiliary;
        }
        // CONDITION A (dynamic): document/OCR payloads go to the dedicated OCR
        // node — but only when one is actually registered and healthy. Without
        // a registry node the multimodal main/auxiliary backends handle scans
        // natively (Route A stays retired by default).
        if self.has_active_role("ocr").await && self.is_ocr_payload(payload, &marker_mode) {
            return RouteDecision::Ocr;
        }
        // Condition C: hybrid — when the effective default route is "auto",
        // the complexity router picks the backend: simple text goes to the
        // fast auxiliary model, everything else to the main model.
        // `X-Tier: premium` always skips the small model.
        let is_premium = headers
            .get("x-tier")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("premium"));
        if !is_premium && self.hybrid_enabled().await && self.hybrid_pick_aux(payload).await {
            return RouteDecision::Auxiliary;
        }
        // Condition C: default — main inference / RAG / reasoning.
        RouteDecision::Inference
    }

    /// True when the hybrid complexity router is allowed to override the
    /// hard "everything goes to main" default. Requires BOTH:
    ///   * `hybrid_auto` (env `CASCADE_HYBRID_AUTO` / settings checkbox), and
    ///   * a default route that is unset or "auto" — an explicit
    ///     `inference`/`auxiliary` pin from the settings page wins outright.
    async fn hybrid_enabled(&self) -> bool {
        let rt = self.runtime.read().await;
        if !rt.hybrid_auto {
            return false;
        }
        match rt.default_route.as_deref().map(|s| s.to_lowercase()) {
            None => true,
            Some(ref r) if r == "auto" || r.is_empty() => true,
            Some(_) => false,
        }
    }

    /// Complexity gate for the hybrid router: "is this a short, plain,
    /// text-only prompt that the small model can answer on its own?".
    ///
    /// Reuses `evaluate_complexity` (the same score `route_auto` /
    /// `pick_model` compare against `router_threshold`) but deliberately on the
    /// **last user message only** — the full transcript includes system prompts,
    /// tool schemas and chat history, which would push every real conversation
    /// over the threshold through the `total_chars` term alone.
    ///
    /// Everything that must reach the main model is rejected up front:
    /// images, audio, files, tools (declared or present in the history),
    /// reasoning/code markers, long prompts and multi-turn conversations.
    async fn hybrid_pick_aux(&self, payload: &ChatCompletionRequest) -> bool {
        let (threshold, max_chars) = {
            let rt = self.runtime.read().await;
            (rt.router_threshold, rt.hybrid_aux_max_chars)
        };

        // Images/audio/files are the multimodal/aux-VLM path, not the fast path.
        if self.has_image(payload) {
            return false;
        }
        if payload.messages.iter().any(|m| {
            m.role == "tool"
                || m.tool_calls.is_some()
                || matches!(&m.content, Some(MessageContent::Parts(parts)) if parts.iter().any(|p| !matches!(p, MessageContentPart::Text { .. })))
        }) {
            return false;
        }
        // A declared tool list is a hard "main" signal (see also ROUTE_TOOLS_TO_LARGE).
        if payload.tools.is_some() || payload.functions.is_some() {
            return false;
        }

        let Some(last_user) = payload.messages.iter().rev().find(|m| m.role == "user") else {
            return false;
        };
        let owned_text = message_text_only(last_user);
        let text = owned_text.trim();
        if text.is_empty() {
            return false;
        }
        // Length gate (`max_chars == 0` disables the length limit).
        if max_chars > 0 && text.chars().count() > max_chars {
            info!(
                "HYBRID: prompt of {} chars exceeds the simple-prompt budget ({}) -> main",
                text.chars().count(),
                max_chars
            );
            return false;
        }
        // Only the newest turn counts as "simple" — a follow-up question needs
        // the history and therefore the main model's context handling.
        let user_turns = payload.messages.iter().filter(|m| m.role == "user").count();
        if user_turns > 1 {
            return false;
        }

        // Reuse the existing scorer, but `evaluate_complexity` halves BOTH
        // components (`0.5*char + 0.5*keyword`), so on a single short message
        // the char term is near zero and the score can only approach the 0.5
        // default threshold by accumulating keywords — which makes a
        // threshold comparison useless exactly where the hybrid router
        // operates. "```python" scored 0.13 and "analyze deeply …" 0.19,
        // i.e. a code block and a reasoning prompt both read as simple.
        //
        // So compare the KEYWORD component on its own here (0 = no
        // complexity marker of any kind, whatever the message length) and keep
        // the combined score as a second, looser condition. The length budget
        // above already covers "long but plain".
        let complexity = self.evaluate_complexity(std::slice::from_ref(last_user));
        let keyword_score = self.keyword_score(std::slice::from_ref(last_user));
        let use_aux = complexity <= threshold && keyword_score <= HYBRID_MAX_KEYWORD_SCORE;
        info!(
            "HYBRID: last user message ({} chars): complexity={:.2} (threshold {:.2}), keywords={:.2} (limit {:.2}) -> {}",
            text.chars().count(),
            complexity,
            threshold,
            keyword_score,
            HYBRID_MAX_KEYWORD_SCORE,
            if use_aux { "auxiliary" } else { "main" }
        );
        use_aux
    }

    /// The keyword half of `evaluate_complexity`, on its own. Returned
    /// separately because the combined score mixes it with a length term that
    /// is ~0 for the single short prompt the hybrid router looks at.
    fn keyword_score(&self, messages: &[ChatMessage]) -> f64 {
        let detected_lang = language::detect_language(messages);
        let mut keyword_score = 0.0;
        let (keywords, complex_indicators) = Self::complexity_terms(detected_lang);

        for msg in messages {
            let Some(ref content) = msg.content else {
                continue;
            };
            let texts: Vec<&str> = match content {
                MessageContent::Text(text) => vec![text.as_str()],
                MessageContent::Parts(parts) => parts
                    .iter()
                    .filter_map(|p| match p {
                        MessageContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect(),
            };
            for text in texts {
                let lower = text.to_lowercase();
                for keyword in keywords {
                    if lower.contains(keyword) {
                        keyword_score += 0.2;
                    }
                }
                for indicator in complex_indicators {
                    if lower.contains(indicator) {
                        keyword_score += 0.15;
                    }
                }
                keyword_score += (text.matches("```").count() / 2) as f64 * 0.25;
                let list_patterns = ["\n1.", "\n2.", "\n3.", "\n1)", "\na)", "\na."];
                let list_count = list_patterns
                    .iter()
                    .map(|p| text.matches(p).count())
                    .sum::<usize>();
                keyword_score += list_count as f64 * 0.1;
            }
        }
        keyword_score
    }

    #[allow(clippy::too_many_arguments)]
    async fn proxy_to_backend(
        &self,
        payload: &ChatCompletionRequest,
        url: &str,
        bearer: Option<&str>,
        is_streaming: bool,
        usage_base: UsageEvent,
        header_latency_ms: &mut Option<u64>,
        opts: ProxyBackendOpts<'_>,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        let (top_p, top_k) = extract_sampling_params(payload.metadata.as_ref());
        // Strip router-internal fields so they are never forwarded to the backend.
        let mut clean = payload.clone();
        clean.metadata = None;
        clean.route_hint = None;

        let is_anthropic = opts
            .provider
            .is_some_and(|p| p.eq_ignore_ascii_case("anthropic"));

        // Usage metering (see `usage.rs`): every streamed request asks the
        // backend for the terminal usage chunk, whether or not the client did.
        // The SSE rewriter strips that chunk again for clients that did not
        // opt in. Non-streamed requests never carry stream_options upstream
        // (vLLM rejects it there).
        clean.stream_options = if is_streaming && !is_anthropic {
            Some(serde_json::json!({"include_usage": true}))
        } else {
            None
        };
        let client_wants_usage = payload.client_wants_stream_usage();

        let effective_url = if is_anthropic {
            anthropic_endpoint_url(url)
        } else {
            url.to_string()
        };

        let mut sent_at = Instant::now();
        let backend_response = if is_anthropic {
            clean.stream = Some(is_streaming);
            let ant_body = crate::anthropic::openai_to_anthropic_request(&clean, top_p, top_k);
            let mut req = self
                .http_client
                .post(&effective_url)
                .header("anthropic-version", "2023-06-01")
                .json(&ant_body);
            if let Some(token) = bearer.filter(|t| !t.trim().is_empty()) {
                req = req.header("x-api-key", token);
            }
            req.send().await.map_err(|e| {
                ProxyError::unreachable(
                    StatusCode::SERVICE_UNAVAILABLE,
                    url,
                    format!("backend unreachable: {}", e),
                )
            })?
        } else {
            let mut upstream_json =
                prepare_openai_upstream_body(&clean, top_p, top_k, self.config.max_output_tokens);
            let send_openai = |json_body: &serde_json::Value| {
                let mut req = self.http_client.post(&effective_url).json(json_body);
                if let Some(token) = bearer.filter(|t| !t.trim().is_empty()) {
                    req = req.bearer_auth(token);
                }
                req.send()
            };
            let resp = send_openai(&upstream_json).await.map_err(|e| {
                ProxyError::unreachable(
                    StatusCode::SERVICE_UNAVAILABLE,
                    url,
                    format!("backend unreachable: {}", e),
                )
            })?;
            if is_streaming
                && resp.status() == StatusCode::BAD_REQUEST
                && upstream_json.get("stream_options").is_some()
            {
                let err_body = resp.text().await.unwrap_or_default();
                let should_retry = payload.stream_options.is_none()
                    || err_body.to_ascii_lowercase().contains("stream_options");
                if should_retry {
                    warn!(
                        "Upstream {} rejected stream_options with 400; retrying once without stream_options",
                        effective_url
                    );
                    if let Some(obj) = upstream_json.as_object_mut() {
                        obj.remove("stream_options");
                    }
                    sent_at = Instant::now();
                    send_openai(&upstream_json).await.map_err(|e| {
                        ProxyError::unreachable(
                            StatusCode::SERVICE_UNAVAILABLE,
                            url,
                            format!("backend unreachable: {}", e),
                        )
                    })?
                } else {
                    warn!(
                        "Backend error HTTP 400 from {}: {}",
                        effective_url,
                        truncate_str(&err_body, 300)
                    );
                    return Err(ProxyError::new(
                        StatusCode::BAD_REQUEST.as_u16(),
                        url,
                        format!(
                            "backend returned HTTP 400: {}",
                            err_body.chars().take(300).collect::<String>()
                        ),
                    ));
                }
            } else {
                resp
            }
        };
        // Latency-to-first-byte (response headers), not full stream duration —
        // keeps the routing EMA comparable between streaming and batch calls.
        *header_latency_ms = Some(sent_at.elapsed().as_millis() as u64);

        let status = backend_response.status();
        if !status.is_success() {
            let err_body = backend_response.text().await.unwrap_or_default();
            warn!(
                "Backend error HTTP {} from {}: {}",
                status,
                effective_url,
                truncate_str(&err_body, 300)
            );
            let error_code =
                StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            return Err(ProxyError::new(
                error_code.as_u16(),
                url,
                format!(
                    "backend returned HTTP {}: {}",
                    status,
                    err_body.chars().take(300).collect::<String>()
                ),
            ));
        }

        let mut headers = HeaderMap::new();
        if is_streaming {
            headers.insert(
                "content-type",
                HeaderValue::from_static("text/event-stream"),
            );
            headers.insert("cache-control", HeaderValue::from_static("no-cache"));
            headers.insert("connection", HeaderValue::from_static("keep-alive"));
        } else {
            headers.insert("content-type", HeaderValue::from_static("application/json"));
        }
        // Unified model identity header on every proxied response.
        if let Ok(hv) = HeaderValue::from_str(&self.config.cascade_model_name) {
            headers.insert("x-model-name", hv);
        }

        fn process_sse_frame(
            frame_raw: &str,
            model_name: &str,
            usage: &mut ChatUsageTracker,
            lp_monitor: Option<&mut crate::intent_routing::LogprobMonitor>,
            monitor_fallback: bool,
            out: &mut Vec<u8>,
        ) {
            let mut text = frame_raw.replace("\r\n", "\n");
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return;
            }
            let data_payload = trimmed
                .strip_prefix("data:")
                .map(str::trim)
                .unwrap_or(trimmed);
            if data_payload == "[DONE]" {
                // OpenAI-strict clients need the terminator; pass it through.
                out.extend_from_slice(b"data: [DONE]\n\n");
                return;
            }
            if monitor_fallback {
                if let Some(monitor) = lp_monitor {
                    if crate::intent_routing::check_chunk_logprobs(&text, monitor) {
                        tracing::warn!(
                            "CASCADE_FALLBACK: auto-small stream logprobs dropped below confidence threshold"
                        );
                    }
                }
                if text.contains(crate::intent_routing::FALLBACK_TAG) {
                    tracing::warn!("CASCADE_FALLBACK: small-model marker detected — stripping from auto-small stream");
                    text = text.replace(crate::intent_routing::FALLBACK_TAG, "");
                }
            }
            let Some(kept) = usage.observe_frame(&text) else {
                return;
            };
            if let Some(normalized) = normalize_event_json(&kept, model_name) {
                out.extend_from_slice(normalized.as_bytes());
                out.extend_from_slice(b"\n\n");
            }
        }

        fn emit_complete_sse_events(
            buffer: &mut Vec<u8>,
            model_name: &str,
            usage: &mut ChatUsageTracker,
            mut lp_monitor: Option<&mut crate::intent_routing::LogprobMonitor>,
            monitor_fallback: bool,
            flush_eof: bool,
        ) -> Vec<u8> {
            tracing::trace!(
                target: "cascade_llm::state",
                "EMIT: buffer_len={} flush_eof={}",
                buffer.len(),
                flush_eof
            );
            let mut out = Vec::new();
            while let Some(frame_text) = crate::anthropic::pop_sse_frame(buffer) {
                process_sse_frame(
                    &frame_text,
                    model_name,
                    usage,
                    lp_monitor.as_deref_mut(),
                    monitor_fallback,
                    &mut out,
                );
            }
            while let Some(idx) = buffer.iter().position(|&b| b == b'\n') {
                let line = buffer[..idx].to_vec();
                buffer.drain(..=idx);
                let text = match std::str::from_utf8(&line) {
                    Ok(s) => s.trim(),
                    Err(_) => continue,
                };
                if text.is_empty() {
                    continue;
                }
                process_sse_frame(
                    text,
                    model_name,
                    usage,
                    lp_monitor.as_deref_mut(),
                    monitor_fallback,
                    &mut out,
                );
            }
            if flush_eof && !buffer.is_empty() {
                let leftover = String::from_utf8_lossy(buffer).to_string();
                buffer.clear();
                process_sse_frame(
                    leftover.trim(),
                    model_name,
                    usage,
                    lp_monitor,
                    monitor_fallback,
                    &mut out,
                );
            }
            out
        }

        let cascade_model_name = self.config.cascade_model_name.clone();
        if is_streaming {
            let confidence_threshold = self.runtime.read().await.confidence_threshold;
            let monitor_fallback = opts.monitor_fallback;
            let lp_monitor = crate::intent_routing::LogprobMonitor::with_confidence_threshold(
                confidence_threshold,
            );
            let usage = ChatUsageTracker::new(
                self.usage.clone(),
                usage_base.clone(),
                payload,
                sent_at,
                client_wants_usage,
            );
            let upstream_stream: std::pin::Pin<
                Box<
                    dyn futures_util::Stream<Item = Result<axum::body::Bytes, std::io::Error>>
                        + Send,
                >,
            > = if is_anthropic {
                Box::pin(crate::anthropic::stream_anthropic_to_openai(
                    backend_response.bytes_stream(),
                    cascade_model_name.clone(),
                ))
            } else {
                Box::pin(
                    backend_response
                        .bytes_stream()
                        .map(|r| r.map_err(std::io::Error::other)),
                )
            };

            struct SseRelayState<S> {
                inner: S,
                pending: Vec<u8>,
                model_name: String,
                usage: ChatUsageTracker,
                lp_monitor: crate::intent_routing::LogprobMonitor,
                monitor_fallback: bool,
                done: bool,
            }

            let relay_state = SseRelayState {
                inner: upstream_stream,
                pending: Vec::new(),
                model_name: cascade_model_name.clone(),
                usage,
                lp_monitor,
                monitor_fallback,
                done: false,
            };

            let stream = futures_util::stream::unfold(relay_state, |mut st| async move {
                loop {
                    if st.done {
                        return None;
                    }
                    match st.inner.next().await {
                        Some(Ok(chunk)) => {
                            st.pending.extend_from_slice(&chunk);
                            let ready = emit_complete_sse_events(
                                &mut st.pending,
                                &st.model_name,
                                &mut st.usage,
                                Some(&mut st.lp_monitor),
                                st.monitor_fallback,
                                false,
                            );
                            if !ready.is_empty() {
                                return Some((
                                    Ok::<_, std::io::Error>(axum::body::Bytes::from(ready)),
                                    st,
                                ));
                            }
                        }
                        Some(Err(e)) => {
                            st.done = true;
                            return Some((Err(e), st));
                        }
                        None => {
                            st.done = true;
                            let ready = emit_complete_sse_events(
                                &mut st.pending,
                                &st.model_name,
                                &mut st.usage,
                                Some(&mut st.lp_monitor),
                                st.monitor_fallback,
                                true,
                            );
                            if !ready.is_empty() {
                                return Some((
                                    Ok::<_, std::io::Error>(axum::body::Bytes::from(ready)),
                                    st,
                                ));
                            }
                            return None;
                        }
                    }
                }
            });
            let body = Body::from_stream(stream);
            return Ok((headers, body));
        }

        let raw_bytes = backend_response.bytes().await.map_err(|_| {
            ProxyError::unreachable(
                StatusCode::SERVICE_UNAVAILABLE,
                url,
                "failed to read backend response",
            )
        })?;

        let body_bytes = if is_anthropic {
            match serde_json::from_slice::<serde_json::Value>(&raw_bytes) {
                Ok(ant) => {
                    let oai =
                        crate::anthropic::anthropic_to_openai_response(&ant, &cascade_model_name);
                    axum::body::Bytes::from(
                        serde_json::to_vec(&oai).unwrap_or_else(|_| raw_bytes.to_vec()),
                    )
                }
                Err(_) => raw_bytes,
            }
        } else {
            raw_bytes
        };

        // Records once when this function returns (every branch below).
        let mut usage = ChatUsageTracker::new(
            self.usage.clone(),
            usage_base.clone(),
            payload,
            sent_at,
            client_wants_usage,
        );
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body_bytes) {
            usage.observe_value(&v);
        }

        if let Ok(mut event) = serde_json::from_slice::<serde_json::Value>(&body_bytes) {
            // Unified model identity: rewrite backend model id consistently
            // across plain and tool-call responses while keeping tool_calls,
            // function_call, and reasoning fields intact.
            if let Some(model) = event.get_mut("model") {
                if model.as_str() != Some(cascade_model_name.as_str()) {
                    *model = serde_json::Value::String(cascade_model_name.clone());
                }
            }
            let new_body = serde_json::to_vec(&event).unwrap_or(body_bytes.to_vec());
            return Ok((headers, Body::from(new_body)));
        }

        Ok((headers, Body::from(body_bytes)))
    }

    /// True when the aux's "description" is actually a refusal written
    /// without seeing any picture (or too short to be a real description).
    fn is_vision_refusal(text: &str) -> bool {
        let lower = text.to_lowercase();
        if text.len() < 100 && lower.split_whitespace().count() < 15 {
            return true;
        }
        Self::VISION_REFUSAL_MARKERS
            .iter()
            .any(|m| lower.contains(m))
    }

    /// Diagnose the image-part forms in a payload. The 13:49 incident made
    /// one thing certain: a turn can fail with the SAME picture that works
    /// two minutes later, and without knowing WHICH form the picture had
    /// (data URL vs. file URL vs. relative path) the failure is unreproducible.
    fn log_image_forms(&self, payload: &ChatCompletionRequest, label: &str) {
        for (idx, message) in payload.messages.iter().enumerate() {
            let Some(MessageContent::Parts(parts)) = &message.content else {
                continue;
            };
            for part in parts {
                if let MessageContentPart::ImageUrl { image_url } = part {
                    let url = &image_url.url;
                    let form = if url.starts_with("data:") {
                        format!("data-url ({} kB)", url.len() / 1024)
                    } else if url.starts_with('/') {
                        format!("relative path ({})", truncate_str(url, 60))
                    } else if url.starts_with("http") {
                        format!("absolute url ({})", truncate_str(url, 80))
                    } else {
                        format!("unknown ({})", truncate_str(url, 60))
                    };
                    tracing::debug!("VISION_FORMS[{}]: msg#{} -> {}", label, idx, form);
                }
            }
        }
    }

    async fn read_image_body_capped(
        resp: reqwest::Response,
        label: &str,
    ) -> Option<(String, Vec<u8>)> {
        let status = resp.status();
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        if !status.is_success() {
            warn!(
                "IMAGE_FETCH: {} -> HTTP {}",
                truncate_str(label, 80),
                status
            );
            return None;
        }
        if !content_type.starts_with("image/") {
            warn!(
                "IMAGE_FETCH: {} -> non-image content-type {:?}",
                truncate_str(label, 80),
                content_type
            );
            return None;
        }
        if let Some(len) = resp.content_length() {
            if len as usize > MAX_IMAGE_DOWNLOAD_BYTES {
                warn!(
                    "IMAGE_FETCH: {} -> content-length {} exceeds {} byte cap",
                    truncate_str(label, 80),
                    len,
                    MAX_IMAGE_DOWNLOAD_BYTES
                );
                return None;
            }
        }
        let mut buf = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(item) = stream.next().await {
            let chunk = match item {
                Ok(c) => c,
                Err(e) => {
                    warn!("IMAGE_FETCH: body read failed: {}", e);
                    return None;
                }
            };
            if buf.len().saturating_add(chunk.len()) > MAX_IMAGE_DOWNLOAD_BYTES {
                warn!(
                    "IMAGE_FETCH: {} -> response exceeded {} byte cap",
                    truncate_str(label, 80),
                    MAX_IMAGE_DOWNLOAD_BYTES
                );
                return None;
            }
            buf.extend_from_slice(&chunk);
        }
        Some((content_type, buf))
    }

    async fn fetch_validated_external_image(
        &self,
        url: &str,
        allow_private: bool,
    ) -> Result<Option<(String, Vec<u8>)>, String> {
        let mut current = validate_external_image_url(url, allow_private).await?;
        for hop in 0..=MAX_IMAGE_REDIRECTS {
            let _permit = self
                .image_semaphore
                .acquire()
                .await
                .map_err(|_| "semaphore closed".to_string())?;
            let resp = match self.image_http_client.get(current.clone()).send().await {
                Ok(r) => r,
                Err(e) => {
                    warn!(
                        "IMAGE_FETCH: {} -> {}",
                        truncate_str(current.as_str(), 80),
                        e
                    );
                    return Ok(None);
                }
            };
            if resp.status().is_redirection() {
                if hop == MAX_IMAGE_REDIRECTS {
                    warn!(
                        "IMAGE_FETCH: {} -> exceeded max redirects",
                        truncate_str(current.as_str(), 80)
                    );
                    return Ok(None);
                }
                let Some(loc) = resp.headers().get("location").and_then(|v| v.to_str().ok()) else {
                    return Ok(None);
                };
                let next_url = current
                    .join(loc)
                    .map_err(|e| format!("invalid redirect location: {e}"))?;
                current = validate_external_image_url(next_url.as_str(), allow_private).await?;
                continue;
            }
            return Ok(Self::read_image_body_capped(resp, current.as_str()).await);
        }
        Ok(None)
    }

    async fn fetch_file_base_image(&self, path: &str) -> Option<(String, Vec<u8>)> {
        let base = self.config.file_base_url.trim_end_matches('/');
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return None;
        }
        let target = format!("{}{}", base, path);
        let _permit = self.image_semaphore.acquire().await.ok()?;
        let resp = match self.image_http_client.get(&target).send().await {
            Ok(r) => r,
            Err(e) => {
                warn!("IMAGE_FETCH: {} -> {}", truncate_str(&target, 80), e);
                return None;
            }
        };
        Self::read_image_body_capped(resp, &target).await
    }

    pub(crate) async fn fetch_image_as_base64(
        &self,
        url: &str,
        allow_private: bool,
    ) -> Option<String> {
        if url.starts_with("data:") {
            return Some(url.to_string());
        }
        let encode = |(content_type, bytes): (String, Vec<u8>)| -> String {
            let encoded = BASE64_STANDARD.encode(&bytes);
            format!("data:{};base64,{}", content_type, encoded)
        };

        if url.starts_with('/') {
            // Standalone deployments must never fall back to `netai-librechat:3080`.
            if self.config.standalone {
                warn!(
                    "IMAGE_FETCH: relative image path {:?} blocked in standalone mode",
                    truncate_str(url, 80)
                );
                return None;
            }
            return self.fetch_file_base_image(url).await.map(encode);
        }

        match self
            .fetch_validated_external_image(url, allow_private)
            .await
        {
            Ok(Some(res)) => return Some(encode(res)),
            Ok(None) => {
                // Validated external URL failed (e.g. forward_auth on public
                // LibreChat domain): try internal file_base_url once when not standalone.
                if !self.config.standalone {
                    if let Ok(parsed) = reqwest::Url::parse(url) {
                        let path = match parsed.query() {
                            Some(q) => format!("{}?{}", parsed.path(), q),
                            None => parsed.path().to_string(),
                        };
                        if path.starts_with('/') {
                            return self.fetch_file_base_image(&path).await.map(encode);
                        }
                    }
                }
            }
            Err(reason) => {
                // SSRF validation rejected the URL (disallowed scheme, private/link-local
                // IP, etc.): refuse immediately and NEVER fall back to file_base_url.
                warn!(
                    "IMAGE_FETCH_BLOCKED: {} -> {}",
                    truncate_str(url, 80),
                    reason
                );
            }
        }
        None
    }

    async fn download_image_as_base64(&self, url: &str) -> Option<String> {
        let allow_private = std::env::var("CASCADE_ALLOW_PRIVATE_IMAGE_URLS")
            .is_ok_and(|v| v.eq_ignore_ascii_case("true"));
        self.fetch_image_as_base64(url, allow_private).await
    }

    async fn inline_all_images(&self, payload: &mut ChatCompletionRequest) {
        for msg in payload.messages.iter_mut() {
            if let Some(MessageContent::Parts(parts)) = msg.content.as_mut() {
                let urls_to_download: Vec<_> = parts
                    .iter()
                    .filter_map(|p| {
                        if let MessageContentPart::ImageUrl { image_url } = p {
                            if !image_url.url.starts_with("data:") {
                                Some(image_url.url.clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    })
                    .collect();

                let download_futures = urls_to_download
                    .into_iter()
                    .map(|url| async move { self.download_image_as_base64(&url).await });
                let downloaded_urls = futures_util::future::join_all(download_futures).await;

                let mut url_idx = 0;
                for part in parts.iter_mut() {
                    if let MessageContentPart::ImageUrl { image_url } = part {
                        if !image_url.url.starts_with("data:") && url_idx < downloaded_urls.len() {
                            if let Some(base64_data) = &downloaded_urls[url_idx] {
                                image_url.url = base64_data.clone();
                            }
                            url_idx += 1;
                        }
                    }
                }
            }
        }
    }

    /// Reorder image-bearing message parts so all `image_url` parts come
    /// before any other (text/...) parts, preserving relative order within
    /// the image group and within the remaining group. Gemma multimodal
    /// convention: image content before text. Only used on the direct
    /// auxiliary route; does not resize/re-encode data URLs or drop metadata.
    pub(crate) fn reorder_image_parts_first(payload: &mut ChatCompletionRequest) {
        for msg in payload.messages.iter_mut() {
            if let Some(MessageContent::Parts(parts)) = &mut msg.content {
                let mut images = Vec::new();
                let mut rest = Vec::new();
                for part in parts.drain(..) {
                    if matches!(part, MessageContentPart::ImageUrl { .. }) {
                        images.push(part);
                    } else {
                        rest.push(part);
                    }
                }
                images.extend(rest);
                *parts = images;
            }
        }
    }

    fn extract_image_urls(&self, messages: &[ChatMessage]) -> Vec<String> {
        let mut urls = Vec::new();
        for msg in messages {
            if let Some(MessageContent::Parts(parts)) = msg.content.as_ref() {
                for part in parts {
                    if let MessageContentPart::ImageUrl { image_url } = part {
                        urls.push(image_url.url.clone());
                    }
                }
            }
        }
        urls
    }

    pub async fn build_guard_eval_context(&self) -> crate::guardrails::EvalContext {
        build_guard_eval_context(self).await
    }

    pub async fn has_tier2_ner_configured(&self) -> bool {
        if self
            .config
            .pii_ner_url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty())
        {
            return true;
        }
        self.registry.read().await.pick("pii_ner").is_some()
    }

    pub async fn detect_tier2_ner(&self, text: &str) -> Result<Vec<crate::pii::PiiSpan>, String> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let (base_url, bearer) = {
            let reg = self.registry.read().await;
            match reg.pick("pii_ner") {
                Some(node) => (node.endpoint_url.clone(), node.bearer_token.clone()),
                None => match self
                    .config
                    .pii_ner_url
                    .as_deref()
                    .filter(|u| !u.trim().is_empty())
                {
                    Some(u) => (u.to_string(), self.config.pii_ner_api_key.clone()),
                    None => return Ok(Vec::new()),
                },
            }
        };
        let trimmed = base_url.trim().trim_end_matches('/');
        let url = if trimmed.ends_with("/detect") {
            trimmed.to_string()
        } else {
            format!("{trimmed}/detect")
        };
        let mut req = self
            .http_client
            .post(&url)
            .timeout(Duration::from_millis(1500))
            .json(&serde_json::json!({"text": text, "language": "de"}));
        if let Some(token) = bearer.as_deref().filter(|t| !t.is_empty()) {
            req = req.bearer_auth(token);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("pii_ner request failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("pii_ner returned {}", resp.status()));
        }
        let value: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| format!("pii_ner invalid JSON: {e}"))?;
        let entities = value
            .get("entities")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        // Python/Presidio returns character offsets; Rust spans use UTF-8
        // byte offsets. Precompute char-index -> byte-index mapping.
        let char_to_byte: Vec<usize> = text
            .char_indices()
            .map(|(byte_idx, _)| byte_idx)
            .chain(std::iter::once(text.len()))
            .collect();
        let mut spans = Vec::new();
        for ent in &entities {
            let entity_type = ent
                .get("entity_type")
                .or_else(|| ent.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if entity_type.is_empty() {
                continue;
            }
            let raw_start = ent.get("start").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let raw_end = ent.get("end").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if raw_end <= raw_start {
                continue;
            }
            let ent_text = ent.get("text").and_then(|v| v.as_str());
            let (start, end) = if ent_text.is_some_and(|t| text.get(raw_start..raw_end) == Some(t))
            {
                (raw_start, raw_end)
            } else {
                let Some(&byte_start) = char_to_byte.get(raw_start) else {
                    continue;
                };
                let Some(&byte_end) = char_to_byte.get(raw_end) else {
                    continue;
                };
                (byte_start, byte_end)
            };
            if end <= start
                || end > text.len()
                || !text.is_char_boundary(start)
                || !text.is_char_boundary(end)
            {
                continue;
            }
            if let Some(t) = ent_text {
                if text.get(start..end) != Some(t) {
                    continue;
                }
            }
            let score = ent
                .get("score")
                .or_else(|| ent.get("confidence"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.85);
            let span_text = ent_text
                .map(str::to_string)
                .unwrap_or_else(|| text[start..end].to_string());
            spans.push(crate::pii::PiiSpan {
                entity_type,
                start,
                end,
                score,
                text: span_text,
                source: crate::pii::SpanSource::Tier2Ner,
            });
        }
        Ok(spans)
    }

    // --------------------------------------------------------------------------
    // Main entry point: three-condition routing dispatch
    // --------------------------------------------------------------------------

    pub async fn route_request_with_fallback(
        &self,
        mut payload: ChatCompletionRequest,
        is_streaming: bool,
        tier: &str,
        headers: &HeaderMap,
        _origin: &str,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        clamp_request_max_output_tokens(&mut payload, self.config.max_output_tokens);

        // ---- Governance resolution ----
        let request_id = new_governance_request_id();
        let resolved = self
            .governance
            .resolve_for_request(headers, self.config.proxy_secret.as_deref());
        let gov_settings = self.governance.get_settings();

        // Fast passthrough: no guardrail, no cloak, no ZDR and no declared
        // residency region -> dispatch below stays completely untouched.
        let fast_passthrough = resolved.guardrail.is_none()
            && !resolved.effective_cloak
            && !resolved.cloak_override_refused
            && !gov_settings.zdr_enabled
            && gov_settings.declared_region.is_none();

        // Parse guardrail policy config once for both input and output stages.
        let policy_cfg: crate::guardrails::GuardrailPolicyConfig = if fast_passthrough {
            crate::guardrails::GuardrailPolicyConfig::default()
        } else {
            resolved
                .guardrail
                .as_ref()
                .map(|row| serde_json::from_str(&row.config_json).unwrap_or_default())
                .unwrap_or_default()
        };
        let output_guard_active = policy_cfg.rules.iter().any(|r| {
            r.enabled
                && matches!(
                    r.stage,
                    crate::guardrails::RuleStage::Output | crate::guardrails::RuleStage::Both
                )
        });
        let mut cloak_ctx: Option<crate::cloaking::CloakContext> = None;
        let mut cloaked_count: usize = 0;

        if !fast_passthrough {
            // ---- Input-stage Guardrails ----
            if let Some(policy_row) = &resolved.guardrail {
                // Extract guardrail data early to avoid lifetime issues with spawn.
                let policy_id = policy_row.id.clone();
                let policy_name = policy_row.name.clone();
                let observe_mode = resolved.observe_mode;
                let allowlist = &crate::pii::DEFAULT_ALLOWLIST;
                let eval_ctx = self.build_guard_eval_context().await;
                let guardrail_decision = crate::guardrails::evaluate_chat_request(
                    &policy_cfg,
                    &mut payload,
                    allowlist,
                    observe_mode,
                    &eval_ctx,
                )
                .await;
                // Record metrics and persist matches asynchronously.
                self.metrics
                    .record_guardrail_decision(match guardrail_decision.action {
                        crate::guardrails::RuleAction::Block => "block",
                        crate::guardrails::RuleAction::Mask => "mask",
                        crate::guardrails::RuleAction::Flag => "flag",
                    });
                for m in &guardrail_decision.matches {
                    if m.rule_type == "pii" {
                        if let Some(entity_type) = &m.entity_type {
                            self.metrics.record_pii_detection(entity_type);
                        }
                    } else if m.rule_type == "secret" {
                        self.metrics.record_pii_detection("SECRET");
                    }
                }
                tokio::spawn({
                    let db = self.db.clone();
                    let policy_id_owned = policy_id;
                    let request_id_owned = request_id.clone();
                    let log_raw = policy_row.log_raw_content;
                    let matches = guardrail_decision.matches.clone();
                    async move {
                        crate::guardrails::record_matches_to_db(
                            &db,
                            log_raw,
                            Some(&request_id_owned),
                            Some(&policy_id_owned),
                            &matches,
                        )
                        .await;
                    }
                });
                // Fail-closed: if blocked, return immediately with governance error.
                if guardrail_decision.blocked {
                    let guard_meta = serde_json::json!({
                        "guardrail": policy_name,
                        "rule_id": guardrail_decision.triggered_rule_id,
                        "categories": guardrail_decision.triggered_categories,
                    });
                    return Err(crate::types::ProxyError::governance(
                        400,
                        "guardrail_blocked",
                        guardrail_decision
                            .block_reason
                            .clone()
                            .unwrap_or_else(|| "blocked by guardrail".to_string()),
                        Some(guard_meta),
                    ));
                }
            }

            // ---- Input-stage Data Cloaking ----
            if resolved.effective_cloak {
                let (session_key, _) = crate::cloaking::session_key_from_headers(headers);
                let detector_cfg = pii_detector_config_from_db(&self.db);
                let coverage = resolved.cloak_coverage;
                let mut tier2_arg: Option<Result<Tier2SpanGroups, String>> = None;
                if matches!(
                    coverage,
                    crate::governance::CloakCoverage::Recommended
                        | crate::governance::CloakCoverage::Strict
                ) && self.has_tier2_ner_configured().await
                {
                    let mut groups: Tier2SpanGroups = Vec::new();
                    let mut tier2_error: Option<String> = None;
                    'tier2_loop: for (idx, message) in payload.messages.iter().enumerate() {
                        let role = message.role.as_str();
                        if coverage != crate::governance::CloakCoverage::Strict
                            && (role == "system" || role == "developer")
                        {
                            continue;
                        }
                        let texts: Vec<String> = match &message.content {
                            Some(crate::types::MessageContent::Text(t)) => vec![t.clone()],
                            Some(crate::types::MessageContent::Parts(parts)) => parts
                                .iter()
                                .filter_map(|part| match part {
                                    crate::types::MessageContentPart::Text { text } => {
                                        Some(text.clone())
                                    }
                                    _ => None,
                                })
                                .collect(),
                            _ => Vec::new(),
                        };
                        let mut spans_for_msg: Vec<crate::pii::PiiSpan> = Vec::new();
                        for text in &texts {
                            if text.is_empty() {
                                continue;
                            }
                            match tokio::time::timeout(
                                Duration::from_millis(1500),
                                self.detect_tier2_ner(text),
                            )
                            .await
                            {
                                Ok(Ok(spans)) => spans_for_msg.extend(spans),
                                Ok(Err(e)) => {
                                    if coverage == crate::governance::CloakCoverage::Strict {
                                        tier2_error = Some(e);
                                        break 'tier2_loop;
                                    }
                                    warn!("governance: Tier-2 NER failed (Recommended, continuing Tier-1 only): {e}");
                                }
                                Err(_) => {
                                    let msg =
                                        "pii_ner detection timed out after 1500ms".to_string();
                                    if coverage == crate::governance::CloakCoverage::Strict {
                                        tier2_error = Some(msg);
                                        break 'tier2_loop;
                                    }
                                    warn!("governance: Tier-2 NER timed out (Recommended, continuing Tier-1 only)");
                                }
                            }
                        }
                        groups.push((idx, spans_for_msg));
                    }
                    tier2_arg = Some(match tier2_error {
                        Some(e) => Err(e),
                        None => Ok(groups),
                    });
                }
                match self.governance.cloak_vault.cloak_chat_request(
                    &mut payload,
                    &session_key,
                    coverage,
                    &detector_cfg,
                    tier2_arg,
                ) {
                    Ok(res) => {
                        cloaked_count = res.cloaked_count;
                        cloak_ctx = Some(res.context);
                    }
                    Err(e) => {
                        return Err(crate::types::ProxyError::governance(
                            e.status_code().as_u16(),
                            e.error_code(),
                            e.to_string(),
                            None,
                        ));
                    }
                }
            }
        } // !fast_passthrough

        let mut decision = self.inspect_route(&payload, headers).await;
        // Explicit aux header OR explicit `default_route = "auxiliary"` pin
        // (when not overridden by a header) must not be silently hijacked back
        // to `Inference` by intent or tool heuristics.
        let explicit_aux = self.has_explicit_aux_header(headers);
        let default_is_aux = self
            .runtime
            .read()
            .await
            .default_route
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case("auxiliary"))
            && self.header_route_hint(headers).is_none();
        let pin_aux = explicit_aux || default_is_aux;

        let intent = intent_routing::inspect_intent(&payload);
        if !pin_aux
            && intent.direct_to_large
            && matches!(decision, RouteDecision::Auxiliary | RouteDecision::Auto)
        {
            info!(
                "INTENT_ROUTING: intent={} → forcing Inference (was {:?})",
                intent.intent.label(),
                decision,
            );
            decision = RouteDecision::Inference;
        }
        // Settings: tools-bearing requests go to the large model (deterministic).
        let has_tools = payload.tools.is_some() || payload.functions.is_some();
        if !pin_aux
            && has_tools
            && self.runtime.read().await.route_tools_to_large
            && decision == RouteDecision::Auxiliary
        {
            info!("ROUTE_TOOLS_TO_LARGE: aux hint overridden -> Inference");
            decision = RouteDecision::Inference;
        }
        info!(
            "ROUTE_OUTCOME: decision={:?}, model={}, messages={}, tier={}, streaming={}",
            decision,
            payload.model,
            payload.messages.len(),
            tier,
            is_streaming
        );

        let dispatch = match decision {
            RouteDecision::Ocr => self.route_ocr(&payload, is_streaming, headers).await,
            RouteDecision::Auxiliary => self.route_auxiliary(&payload, is_streaming, headers).await,
            RouteDecision::Inference => self.route_inference(&payload, is_streaming, headers).await,
            RouteDecision::Auto => self.route_auto(payload, is_streaming, tier, headers).await,
        };
        let (mut resp_headers, resp_body) = dispatch?;
        if fast_passthrough {
            return Ok((resp_headers, resp_body));
        }

        let mut sec_headers =
            crate::governance::SecurityResponseHeaders::from_policy(&resolved, request_id.clone());
        if resolved.effective_cloak {
            sec_headers.cloaked_entities = cloaked_count as u32;
        }
        sec_headers.zdr_active = resolved.zdr_required || gov_settings.zdr_enabled;
        if sec_headers.residency_region.is_none() {
            sec_headers.residency_region = gov_settings.declared_region.clone();
        }
        let guardrail_name = resolved.guardrail.as_ref().map(|g| g.name.clone());
        let observe_mode = resolved.observe_mode;

        if is_streaming {
            sec_headers.apply_to_headers(&mut resp_headers);
            let wrapped = guard_and_restore_sse_stream(
                resp_body,
                cloak_ctx,
                policy_cfg,
                output_guard_active,
                observe_mode,
            );
            return Ok((resp_headers, wrapped));
        }

        // ---- Output stage (non-streaming) ----
        let bytes = resp_body
            .collect()
            .await
            .map(|c| c.to_bytes())
            .map_err(|e| {
                ProxyError::new(
                    502u16,
                    "cascade-governance",
                    format!("failed to read upstream body: {e}"),
                )
            })?;
        let mut restored: usize = 0;
        let mut out_bytes = bytes.to_vec();
        if let Ok(mut json_val) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            if output_guard_active {
                let eval_ctx = self.build_guard_eval_context().await;
                let allowlist = &crate::pii::DEFAULT_ALLOWLIST;
                // Collect targets: (kind, tool_index, text)
                let mut targets: Vec<(String, usize, String)> = Vec::new();
                if let Some(choice) = json_val
                    .get("choices")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(msg) = choice.get("message") {
                        match msg.get("content") {
                            Some(serde_json::Value::String(s)) => {
                                targets.push(("content".to_string(), 0, s.clone()));
                            }
                            Some(serde_json::Value::Array(parts)) => {
                                let joined: Vec<String> = parts
                                    .iter()
                                    .filter_map(|p| {
                                        p.get("text").and_then(|t| t.as_str()).map(str::to_string)
                                    })
                                    .collect();
                                if !joined.is_empty() {
                                    targets.push(("content".to_string(), 0, joined.join("\n")));
                                }
                            }
                            _ => {}
                        }
                        if let Some(calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                            for (i, call) in calls.iter().enumerate() {
                                if let Some(args) = call
                                    .get("function")
                                    .and_then(|f| f.get("arguments"))
                                    .and_then(|a| a.as_str())
                                {
                                    if !args.is_empty() {
                                        targets.push((
                                            "tool_arguments".to_string(),
                                            i,
                                            args.to_string(),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                for (kind, idx, text) in &targets {
                    if text.is_empty() {
                        continue;
                    }
                    let decision = crate::guardrails::evaluate_output_text(
                        &policy_cfg,
                        text,
                        allowlist,
                        observe_mode,
                        &eval_ctx,
                    )
                    .await;
                    self.metrics
                        .record_guardrail_decision(match decision.action {
                            crate::guardrails::RuleAction::Block => "block",
                            crate::guardrails::RuleAction::Mask => "mask",
                            crate::guardrails::RuleAction::Flag => "flag",
                        });
                    for m in &decision.matches {
                        if m.rule_type == "pii" {
                            if let Some(entity_type) = &m.entity_type {
                                self.metrics.record_pii_detection(entity_type);
                            }
                        } else if m.rule_type == "secret" {
                            self.metrics.record_pii_detection("SECRET");
                        }
                    }
                    if let Some(policy_row) = &resolved.guardrail {
                        let db = self.db.clone();
                        let pid = policy_row.id.clone();
                        let log_raw = policy_row.log_raw_content;
                        let rid = request_id.clone();
                        let matches = decision.matches.clone();
                        tokio::spawn(async move {
                            crate::guardrails::record_matches_to_db(
                                &db,
                                log_raw,
                                Some(&rid),
                                Some(&pid),
                                &matches,
                            )
                            .await;
                        });
                    }
                    if decision.blocked {
                        let guard_meta = serde_json::json!({
                            "guardrail": guardrail_name,
                            "rule_id": decision.triggered_rule_id,
                            "categories": decision.triggered_categories,
                            "stage": "output",
                        });
                        return Err(crate::types::ProxyError::governance(
                            400,
                            "guardrail_blocked",
                            decision
                                .block_reason
                                .clone()
                                .unwrap_or_else(|| "blocked by output guardrail".to_string()),
                            Some(guard_meta),
                        ));
                    }
                    if let Some(masked) = &decision.masked_text {
                        if let Some(choice) = json_val
                            .get_mut("choices")
                            .and_then(|v| v.as_array_mut())
                            .and_then(|a| a.first_mut())
                        {
                            if let Some(msg) = choice.get_mut("message") {
                                if kind == "content" {
                                    if let Some(c) = msg.get_mut("content") {
                                        if c.is_string() {
                                            *c = serde_json::Value::String(masked.clone());
                                        }
                                    }
                                } else if let Some(calls) =
                                    msg.get_mut("tool_calls").and_then(|v| v.as_array_mut())
                                {
                                    if let Some(call) = calls.get_mut(*idx) {
                                        if let Some(args) = call
                                            .get_mut("function")
                                            .and_then(|f| f.get_mut("arguments"))
                                        {
                                            *args = serde_json::Value::String(masked.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(ctx) = &cloak_ctx {
                restored = ctx.restore_json_value(&mut json_val);
            }
            out_bytes = serde_json::to_vec(&json_val).unwrap_or_else(|_| bytes.to_vec());
        }
        if restored > 0 || cloak_ctx.is_some() {
            sec_headers.restored_entities = Some(restored as u32);
        }
        sec_headers.apply_to_headers(&mut resp_headers);
        if restored > 0 {
            if let Ok(v) = HeaderValue::from_str(&restored.to_string()) {
                resp_headers.insert("x-cascade-restored", v);
            }
        }
        Ok((resp_headers, Body::from(out_bytes)))
    }

    #[allow(dead_code)]
    async fn private_proxy(
        &self,
        payload: &ChatCompletionRequest,
        url: &str,
        backend: RouteBackend,
        is_streaming: bool,
        headers: &HeaderMap,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        self.private_proxy_with_bearer(payload, url, None, backend, is_streaming, headers, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn private_proxy_with_bearer(
        &self,
        payload: &ChatCompletionRequest,
        url: &str,
        bearer: Option<&str>,
        backend: RouteBackend,
        is_streaming: bool,
        headers: &HeaderMap,
        node_id: Option<&str>,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        self.private_proxy_with_opts(
            payload,
            url,
            bearer,
            backend,
            is_streaming,
            headers,
            node_id,
            false,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn private_proxy_with_opts(
        &self,
        payload: &ChatCompletionRequest,
        url: &str,
        bearer: Option<&str>,
        backend: RouteBackend,
        is_streaming: bool,
        headers: &HeaderMap,
        node_id: Option<&str>,
        monitor_fallback: bool,
        metric_override: Option<&str>,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        let backend_name = match backend {
            RouteBackend::OcrServer => "ocr-server",
            RouteBackend::AuxiliaryServer => "auxiliary-server",
            RouteBackend::InferenceServer => "inference-server",
        };
        let metric_name = match backend {
            RouteBackend::OcrServer => "ocr",
            RouteBackend::AuxiliaryServer => "auxiliary",
            RouteBackend::InferenceServer => "inference",
        };

        let (provider, action) = if let Some(id) = node_id {
            let reg = self.registry.read().await;
            let node = reg.get(id);
            (
                node.and_then(|n| n.provider.clone()),
                node.and_then(|n| n.engine.as_deref().and_then(native_service_action)),
            )
        } else {
            (None, None)
        };

        if self.circuit_breaker.is_open(url).await {
            warn!(
                "Circuit breaker OPEN for {}, refusing {}",
                url, backend_name
            );
            self.metrics.record_fallback("backend_unavailable");
            return Err(ProxyError::unreachable(
                StatusCode::SERVICE_UNAVAILABLE,
                backend_name,
                format!(
                    "{} circuit breaker open (too many recent failures)",
                    backend_name
                ),
            )
            .with_service_action(action));
        }

        let effective_metric = metric_override.unwrap_or(metric_name);
        let usage_base = UsageEvent::from_headers(headers, "chat", effective_metric);
        let mut header_latency = None;
        match self
            .proxy_to_backend(
                payload,
                url,
                bearer,
                is_streaming,
                usage_base,
                &mut header_latency,
                ProxyBackendOpts {
                    monitor_fallback,
                    provider: provider.as_deref(),
                },
            )
            .await
        {
            Ok(mut parts) => {
                if let Ok(v) = HeaderValue::from_str(backend_name) {
                    parts.0.insert("x-cascade-route", v);
                }
                if let Some(id) = node_id {
                    if let Ok(v) = HeaderValue::from_str(id) {
                        parts.0.insert("x-cascade-node", v);
                    }
                    if let Some(ms) = header_latency {
                        self.registry.write().await.record_request_latency(id, ms);
                    }
                }
                self.circuit_breaker.record_success(url).await;
                self.metrics.record_request(effective_metric);
                info!("PROXY_OK: backend={}, url={}", backend_name, url);
                Ok(parts)
            }
            Err(e) => {
                if e.skip_retry || e.code.is_some() {
                    self.metrics.record_request(effective_metric);
                    return Err(e);
                }
                // Only transport failures and 5xx indicate a sick backend; a
                // 4xx is a client error and must not open the breaker.
                if e.unreachable || e.status >= 500 {
                    self.circuit_breaker.record_failure(url).await;
                    self.metrics.record_fallback("backend_unavailable");
                }
                if e.unreachable {
                    Err(ProxyError::unreachable(
                        StatusCode::SERVICE_UNAVAILABLE,
                        backend_name,
                        format!("{} server unavailable: {}", backend_name, e.context),
                    )
                    .with_service_action(action))
                } else {
                    Err(ProxyError::new(
                        e.status,
                        backend_name,
                        format!("{} returned: {}", backend_name, e.context),
                    ))
                }
            }
        }
    }

    /// Routes across all active + healthy registry nodes for `role` (skipping
    /// circuit-open nodes and failing over across peers on transport / 5xx
    /// errors). Falls back to `default_url` when no healthy non-open registry
    /// node is available.
    #[allow(clippy::too_many_arguments)]
    async fn proxy_role_with_failover(
        &self,
        role: &str,
        payload: &ChatCompletionRequest,
        backend: RouteBackend,
        default_url: &str,
        is_streaming: bool,
        headers: &HeaderMap,
        retarget_aux: bool,
        monitor_fallback: bool,
        metric_override: Option<&str>,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        let candidates = self.registry.read().await.pick_candidates(role);
        let mut last_err: Option<ProxyError> = None;
        let mut tried_any_node = false;

        for node in candidates {
            if self.circuit_breaker.is_open(&node.endpoint_url).await {
                warn!(
                    "UPSTREAM_SKIP: role={} node={} ({}) circuit breaker open",
                    role, node.id, node.endpoint_url
                );
                continue;
            }
            tried_any_node = true;
            let mut node_payload = payload.clone();
            let node_id_opt = Some(node.id.clone());
            self.apply_node_model(&mut node_payload, &node_id_opt).await;
            if retarget_aux {
                self.retarget_aux_model(&mut node_payload).await;
            }
            match self
                .private_proxy_with_opts(
                    &node_payload,
                    &node.endpoint_url,
                    node.bearer_token.as_deref(),
                    backend,
                    is_streaming,
                    headers,
                    Some(&node.id),
                    monitor_fallback,
                    metric_override,
                )
                .await
            {
                Ok(res) => return Ok(res),
                Err(e) if e.skip_retry => return Err(e),
                Err(e) if e.unreachable || e.status >= 500 => {
                    warn!(
                        "FAILOVER: role={} node={} failed ({}), trying next peer",
                        role, node.id, e.context
                    );
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
        }

        if let Some(err) = last_err {
            if tried_any_node {
                return Err(err);
            }
        }

        if role == "auxiliary" && !tried_any_node {
            let main_candidates = self.registry.read().await.pick_candidates("main");
            for node in main_candidates {
                if self.circuit_breaker.is_open(&node.endpoint_url).await {
                    continue;
                }
                let mut node_payload = payload.clone();
                let node_id_opt = Some(node.id.clone());
                self.apply_node_model(&mut node_payload, &node_id_opt).await;
                if let Ok(res) = self
                    .private_proxy_with_opts(
                        &node_payload,
                        &node.endpoint_url,
                        node.bearer_token.as_deref(),
                        backend,
                        is_streaming,
                        headers,
                        Some(&node.id),
                        monitor_fallback,
                        metric_override,
                    )
                    .await
                {
                    info!("UPSTREAM_FALLBACK: auxiliary -> main node {}", node.id);
                    return Ok(res);
                }
            }
        }

        let mut static_payload = payload.clone();
        if retarget_aux {
            self.retarget_aux_model(&mut static_payload).await;
        }
        self.private_proxy_with_opts(
            &static_payload,
            default_url,
            self.config.llama_api_key.as_deref(),
            backend,
            is_streaming,
            headers,
            None,
            monitor_fallback,
            metric_override,
        )
        .await
    }

    /// Resolve the effective upstream for a role, skipping circuit-open nodes.
    /// Returns (url, bearer, node_id).
    async fn resolve_upstream(
        &self,
        role: &str,
        default_url: &str,
    ) -> (String, Option<String>, Option<String>) {
        let candidates = self.registry.read().await.pick_candidates(role);
        for node in candidates {
            if !self.circuit_breaker.is_open(&node.endpoint_url).await {
                info!(
                    "UPSTREAM_NODE: {} -> {} ({})",
                    role, node.endpoint_url, node.id
                );
                return (
                    node.endpoint_url.clone(),
                    node.bearer_token.clone(),
                    Some(node.id),
                );
            }
        }

        // Auxiliary (compression) traffic falls back to the main pool when no
        // dedicated auxiliary node is available, so a single installed main
        // model can serve every role.
        if role == "auxiliary" {
            let (has_aux_node, main_candidates) = {
                let registry = self.registry.read().await;
                (
                    registry.nodes().iter().any(|n| n.role == "auxiliary"),
                    registry.pick_candidates("main"),
                )
            };
            if default_url.trim().is_empty() || (self.config.standalone && !has_aux_node) {
                for node in main_candidates {
                    if !self.circuit_breaker.is_open(&node.endpoint_url).await {
                        info!(
                            "UPSTREAM_FALLBACK: auxiliary -> main {} ({})",
                            node.endpoint_url, node.id
                        );
                        return (
                            node.endpoint_url.clone(),
                            node.bearer_token.clone(),
                            Some(node.id),
                        );
                    }
                }
                let static_main = self.config.large_text_url.trim();
                let standalone_empty = self.config.standalone && static_main.is_empty();
                if !static_main.is_empty() && !standalone_empty {
                    info!(
                        "UPSTREAM_FALLBACK: auxiliary -> static main {}",
                        static_main
                    );
                    return (
                        self.config.large_text_url.clone(),
                        self.config.llama_api_key.clone(),
                        None,
                    );
                }
            }
        }

        (
            default_url.to_string(),
            self.config.llama_api_key.clone(),
            None,
        )
    }

    /// Bearer, node id, role, and health/active status for an endpoint URL
    /// (used by the session-affinity path).
    async fn resolve_target(
        &self,
        url: &str,
    ) -> (Option<String>, Option<String>, Option<String>, bool) {
        {
            let registry = self.registry.read().await;
            for node in registry.nodes() {
                if node.endpoint_url == url {
                    return (
                        node.bearer_token.clone(),
                        Some(node.id.clone()),
                        Some(node.role.clone()),
                        node.active && node.healthy,
                    );
                }
            }
        }
        if url == self.config.large_text_url || url == self.config.large_mllm_url {
            return (
                self.config.llama_api_key.clone(),
                None,
                Some("main".to_string()),
                true,
            );
        }
        if url == self.config.small_mllm_url {
            return (
                self.config.llama_api_key.clone(),
                None,
                Some("auxiliary".to_string()),
                true,
            );
        }
        (None, None, None, false)
    }

    /// Picks a node from the registry without falling back to static config.
    /// Used by media/RAG handlers that need to know whether a node exists.
    pub async fn pick_node(&self, role: &str) -> Option<crate::registry::UpstreamNode> {
        self.registry.read().await.pick(role)
    }

    /// True when at least one active + healthy node is registered for the role.
    pub async fn has_active_role(&self, role: &str) -> bool {
        self.registry.read().await.has_active(role)
    }

    /// Hosted APIs (Pollinations etc.) don't know client model ids — when the
    /// target node declares a `model`, force it onto the outgoing payload.
    async fn apply_node_model(
        &self,
        payload: &mut ChatCompletionRequest,
        node_id: &Option<String>,
    ) {
        let Some(id) = node_id else { return };
        let model = self
            .registry
            .read()
            .await
            .get(id)
            .and_then(|n| n.model.clone());
        if let Some(m) = model {
            if !m.is_empty() && payload.model != m {
                info!("NODE_MODEL_OVERRIDE: {} -> {}", payload.model, m);
                payload.model = m;
            }
        }
    }

    /// The hybrid router picked the auxiliary role on its own, so the outgoing
    /// `model` must follow — otherwise the "auxiliary" request is just another
    /// main-model call (under OVMS both models live behind one URL and are
    /// selected purely by name, so a forwarded `netai-hybrid` would silently
    /// ignore the whole decision).
    async fn retarget_aux_model(&self, payload: &mut ChatCompletionRequest) {
        let main = self.config.main_model_name.trim();
        let aux = self.config.small_model_name.trim();
        if main.is_empty() || aux.is_empty() || aux == main || payload.model != main {
            return;
        }
        info!(
            "AUX_MODEL_RETARGET: {} -> {} (aux route)",
            payload.model, aux
        );
        payload.model = aux.to_string();
    }

    /// Condition A — dedicated vision / document parsing (OCR) endpoint.
    async fn route_ocr(
        &self,
        payload: &ChatCompletionRequest,
        is_streaming: bool,
        headers: &HeaderMap,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        let mut payload = payload.clone();
        self.inline_all_images(&mut payload).await;
        info!("ROUTE_A: OCR ({} messages)", payload.messages.len());
        let _ = self.extract_image_urls(&payload.messages);
        self.proxy_role_with_failover(
            "ocr",
            &payload,
            RouteBackend::OcrServer,
            &self.config.ocr_server_url,
            is_streaming,
            headers,
            false,
            false,
            None,
        )
        .await
    }

    /// Condition B — agent context compression / fast text (auxiliary) endpoint.
    async fn route_auxiliary(
        &self,
        payload: &ChatCompletionRequest,
        is_streaming: bool,
        headers: &HeaderMap,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        let mut payload = payload.clone();
        // Gemma multimodal convention: image parts before text parts.
        Self::reorder_image_parts_first(&mut payload);
        // If a remote image slipped in, inline it before forwarding.
        self.inline_all_images(&mut payload).await;
        info!(
            "ROUTE_B: Auxiliary(compression) ({} messages)",
            payload.messages.len()
        );
        self.proxy_role_with_failover(
            "auxiliary",
            &payload,
            RouteBackend::AuxiliaryServer,
            &self.config.small_mllm_url,
            is_streaming,
            headers,
            true,
            false,
            None,
        )
        .await
    }

    /// Condition C — default chat & reasoning (main inference) endpoint.
    async fn route_inference(
        &self,
        payload: &ChatCompletionRequest,
        is_streaming: bool,
        headers: &HeaderMap,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        let mut payload = payload.clone();
        if (self.has_image(&payload) || self.has_audio(&payload))
            && !self.config.large_model_multimodal
        {
            let wants_tools = payload.tools.is_some() || payload.functions.is_some();
            if wants_tools && self.config.vision_prepass {
                let is_german = language::detect_language(&payload.messages) == "de";
                if let Some(descriptions) = self.vision_prepass(&payload).await {
                    let total_chars: usize = descriptions.values().map(|d| d.len()).sum();
                    self.replace_media_with_text(&mut payload, &descriptions, is_german);
                    self.inject_vision_rule(&mut payload, is_german);
                    info!(
                        "ROUTE_C: vision pre-pass -> main model ({} image(s), {} chars of description)",
                        descriptions.len(),
                        total_chars
                    );
                } else {
                    info!(
                        "ROUTE_C: image/audio detected but large model is text-only -> auxiliary multimodal backend"
                    );
                    return self.route_auxiliary(&payload, is_streaming, headers).await;
                }
            } else {
                info!(
                    "ROUTE_C: image/audio detected but large model is text-only -> auxiliary multimodal backend"
                );
                return self.route_auxiliary(&payload, is_streaming, headers).await;
            }
        }

        // Inline any remote image URLs before forwarding to a multimodal main model.
        self.inline_all_images(&mut payload).await;
        let lang = language::detect_language(&payload.messages);
        payload = language::inject_language_prompt(lang, payload);
        info!(
            "ROUTE_C: Inference(default) ({} messages, lang={})",
            payload.messages.len(),
            lang
        );
        self.proxy_role_with_failover(
            "main",
            &payload,
            RouteBackend::InferenceServer,
            &self.config.large_text_url,
            is_streaming,
            headers,
            false,
            false,
            None,
        )
        .await
    }

    // --------------------------------------------------------------------------
    // Legacy complexity/session routing, reachable via explicit "auto" mode.
    // --------------------------------------------------------------------------

    async fn route_auto(
        &self,
        mut payload: ChatCompletionRequest,
        is_streaming: bool,
        tier: &str,
        headers: &HeaderMap,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        // image OR audio: the aux model takes both, the text-only main neither
        let has_image = self.has_image(&payload) || self.has_audio(&payload);
        if has_image {
            self.inline_all_images(&mut payload).await;
        }
        let has_tools = payload.tools.is_some() || payload.functions.is_some();
        let complexity_score = self.evaluate_complexity(&payload.messages);
        let language = language::detect_language(&payload.messages);
        let is_premium = tier.trim().eq_ignore_ascii_case("premium");

        let history_has_tools = payload
            .messages
            .iter()
            .any(|m| m.role == "tool" || m.tool_calls.is_some());

        let session_key = headers
            .get("x-conversation-id")
            .or_else(|| headers.get("x-librechat-conversation-id"))
            .and_then(|v| v.to_str().ok().map(|s| s.to_string()));

        // Derive fallback conversation key from `user` + the OPENING user
        // prompt (not the full multi-turn transcript) so multi-turn chats keep
        // a stable session affinity key across turns.
        let session_key = session_key.or_else(|| {
            payload.user.as_ref().map(|u| {
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};
                let anchor = payload
                    .messages
                    .iter()
                    .find(|m| m.role == "user")
                    .or_else(|| payload.messages.iter().find(|m| m.role != "system"))
                    .map(message_text_only)
                    .unwrap_or_default();
                let mut hasher = DefaultHasher::new();
                anchor.hash(&mut hasher);
                format!("user:{}:conv_{}", u, hasher.finish())
            })
        });

        let cached_route = if is_premium {
            None
        } else if let Some(ref key) = session_key {
            self.session_cache.get(key).await
        } else {
            None
        };

        let rt_threshold = self.runtime.read().await.router_threshold;
        info!(
            "[AUTO_REQ_START] has_image={}, has_tools={}, history_has_tools={}, session={:?}, cached={:?}, tier={}",
            has_image, has_tools, history_has_tools, session_key, cached_route, tier
        );
        info!(
            "AUTO: complexity={:.2}, threshold={:.2}",
            complexity_score, rt_threshold
        );

        let mut injected_payload = language::inject_language_prompt(language, payload);
        injected_payload.metadata = None;
        injected_payload.route_hint = None;

        self.load_tracker.record(complexity_score);

        let route_tools_to_large = self.runtime.read().await.route_tools_to_large;
        let force_tools_large = history_has_tools || (has_tools && route_tools_to_large);

        // Tool-carrying / tool-declaring conversations use the dynamic `main`
        // registry pool first (falling back to static `large_text_url`), never
        // bypassing dynamic nodes for static URLs.
        if force_tools_large && (!has_image || self.config.large_model_multimodal) {
            info!("AUTO_TOOLS: routing to dynamic main pool");
            let mut result = self
                .proxy_role_with_failover(
                    "main",
                    &injected_payload,
                    RouteBackend::InferenceServer,
                    &self.config.large_text_url,
                    is_streaming,
                    headers,
                    false,
                    false,
                    None,
                )
                .await;
            if let Ok(parts) = result.as_mut() {
                if let Ok(v) = HeaderValue::from_str("auto-large") {
                    parts.0.insert("x-cascade-route", v);
                }
            }
            if result.is_ok() {
                if let Some(ref key) = session_key {
                    let (resolved_url, _, _) = self
                        .resolve_upstream("main", &self.config.large_text_url)
                        .await;
                    self.session_cache.insert(key.clone(), resolved_url).await;
                }
            }
            return result;
        }

        if let Some(target) = cached_route {
            let (bearer, node, role, alive) = self.resolve_target(&target).await;
            let cb_open = self.circuit_breaker.is_open(&target).await;
            let invalid_vision_target = has_image
                && !self.config.large_model_multimodal
                && role.as_deref() != Some("auxiliary");
            if !alive || cb_open || invalid_vision_target {
                warn!(
                    "SESSION AFFINITY INVALIDATED: target={} alive={} cb_open={}",
                    target, alive, cb_open
                );
                if let Some(ref key) = session_key {
                    self.session_cache.remove(key).await;
                }
            } else {
                info!(
                    "SESSION AFFINITY ROUTE: target={} (role={:?})",
                    target, role
                );
                let backend = if role.as_deref() == Some("auxiliary") {
                    RouteBackend::AuxiliaryServer
                } else {
                    RouteBackend::InferenceServer
                };
                let mut payload = injected_payload.clone();
                self.apply_node_model(&mut payload, &node).await;
                if backend == RouteBackend::AuxiliaryServer {
                    self.retarget_aux_model(&mut payload).await;
                }
                let mut result = self
                    .private_proxy_with_opts(
                        &payload,
                        &target,
                        bearer.as_deref(),
                        backend,
                        is_streaming,
                        headers,
                        node.as_deref(),
                        false,
                        Some("session_affinity"),
                    )
                    .await;
                if let Ok(parts) = result.as_mut() {
                    if let Ok(v) = HeaderValue::from_str("session-affinity") {
                        parts.0.insert("x-cascade-route", v);
                    }
                }
                return result;
            }
        }

        let (use_small, static_target) = self.pick_model(has_image, complexity_score, tier).await;

        if !use_small {
            let (resolved_url, _, _) = self.resolve_upstream("main", &static_target).await;
            let mut result = self
                .proxy_role_with_failover(
                    "main",
                    &injected_payload,
                    RouteBackend::InferenceServer,
                    &static_target,
                    is_streaming,
                    headers,
                    false,
                    false,
                    None,
                )
                .await;
            if let Ok(parts) = result.as_mut() {
                if let Ok(v) = HeaderValue::from_str("auto-large") {
                    parts.0.insert("x-cascade-route", v);
                }
            }
            if result.is_ok() && !is_premium {
                if let Some(ref key) = session_key {
                    self.session_cache.insert(key.clone(), resolved_url).await;
                }
            }
            return result;
        }

        let (target_url, target_bearer, target_node) =
            self.resolve_upstream("auxiliary", &static_target).await;
        info!("AUTO SMALL_MODEL_PATH: target_url={}", target_url);
        let mut small_payload = injected_payload.clone();
        self.apply_node_model(&mut small_payload, &target_node)
            .await;
        self.retarget_aux_model(&mut small_payload).await;
        if small_payload.max_tokens.is_none()
            && !small_payload.extra.contains_key("max_completion_tokens")
        {
            small_payload.max_tokens = Some(4096);
        }
        // Small model gets the cascade fallback instruction: emit
        // <CASCADE_FALLBACK> when out of its depth.
        language::append_fallback_instruction(&mut small_payload);

        if is_streaming {
            let mut result = self
                .proxy_role_with_failover(
                    "auxiliary",
                    &small_payload,
                    RouteBackend::AuxiliaryServer,
                    &static_target,
                    true,
                    headers,
                    true,
                    true,
                    None,
                )
                .await;
            if let Ok(parts) = result.as_mut() {
                if let Ok(v) = HeaderValue::from_str("auto-small") {
                    parts.0.insert("x-cascade-route", v);
                }
            }
            if result.is_ok() {
                if let Some(ref key) = session_key {
                    self.session_cache
                        .insert(key.clone(), target_url.clone())
                        .await;
                }
            }
            return result;
        }

        // Helper for rerouting to `main` (with failover across `main` pool).
        let reroute_large = |reason: &'static str| {
            let injected_payload = injected_payload.clone();
            let session_key = session_key.clone();
            async move {
                self.metrics.record_fallback(reason);
                let (large_url, _, _) = self
                    .resolve_upstream("main", &self.config.large_text_url)
                    .await;
                let mut result = self
                    .proxy_role_with_failover(
                        "main",
                        &injected_payload,
                        RouteBackend::InferenceServer,
                        &self.config.large_text_url,
                        false,
                        headers,
                        false,
                        false,
                        None,
                    )
                    .await;
                if let Ok(parts) = result.as_mut() {
                    if let Ok(v) = HeaderValue::from_str("auto-large") {
                        parts.0.insert("x-cascade-route", v);
                    }
                }
                if result.is_ok() {
                    if let Some(ref key) = session_key {
                        self.session_cache.insert(key.clone(), large_url).await;
                    }
                }
                result
            }
        };

        if self.circuit_breaker.is_open(&target_url).await {
            warn!(
                "AUTO_SMALL: circuit breaker open for {}, rerouting to large",
                target_url
            );
            return reroute_large("backend_unavailable").await;
        }

        let target_provider = if let Some(ref id) = target_node {
            self.registry
                .read()
                .await
                .get(id)
                .and_then(|n| n.provider.clone())
        } else {
            None
        };
        let is_anthropic = target_provider
            .as_deref()
            .is_some_and(|p| p.eq_ignore_ascii_case("anthropic"));

        if !is_anthropic {
            small_payload.logprobs = Some(true);
            small_payload.top_logprobs = Some(0);
        }
        if let Some(max_tokens) = injected_payload.max_tokens {
            small_payload.max_tokens = Some(max_tokens);
        }

        let sent_at = Instant::now();
        let small_request = if is_anthropic {
            let eff_url = anthropic_endpoint_url(&target_url);
            let ant_body =
                crate::anthropic::openai_to_anthropic_request(&small_payload, None, None);
            let mut req = self
                .http_client
                .post(&eff_url)
                .header("anthropic-version", "2023-06-01")
                .json(&ant_body);
            if let Some(token) = target_bearer.as_deref().filter(|t| !t.trim().is_empty()) {
                req = req.header("x-api-key", token);
            }
            req
        } else {
            let mut small_json =
                serde_json::to_value(&small_payload).unwrap_or_else(|_| serde_json::json!({}));
            clamp_max_output_tokens(&mut small_json, self.config.max_output_tokens);
            let mut req = self.http_client.post(&target_url).json(&small_json);
            if let Some(token) = target_bearer.as_deref().filter(|t| !t.trim().is_empty()) {
                req = req.bearer_auth(token);
            }
            req
        };

        let backend_response = match small_request.send().await {
            Ok(r) => r,
            Err(e) => {
                warn!(
                    "AUTO_SMALL: {} unreachable ({}), rerouting to large",
                    target_url, e
                );
                self.circuit_breaker.record_failure(&target_url).await;
                return reroute_large("primary_failed").await;
            }
        };
        let header_latency_ms = sent_at.elapsed().as_millis() as u64;
        let status = backend_response.status();
        let raw_bytes = match backend_response.bytes().await {
            Ok(b) => b,
            Err(e) => {
                warn!(
                    "AUTO_SMALL: failed reading body from {} ({}), rerouting to large",
                    target_url, e
                );
                self.circuit_breaker.record_failure(&target_url).await;
                return reroute_large("primary_failed").await;
            }
        };

        if !status.is_success() {
            info!(
                "Small model returned HTTP {}, rerouting original request to large model",
                status
            );
            if status.as_u16() >= 500 {
                self.circuit_breaker.record_failure(&target_url).await;
            }
            return reroute_large("primary_failed").await;
        }

        self.circuit_breaker.record_success(&target_url).await;
        if let Some(ref id) = target_node {
            self.registry
                .write()
                .await
                .record_request_latency(id, header_latency_ms);
        }

        let cascade_model_name = self.config.cascade_model_name.clone();
        let body_bytes = if is_anthropic {
            match serde_json::from_slice::<serde_json::Value>(&raw_bytes) {
                Ok(ant) => {
                    let oai =
                        crate::anthropic::anthropic_to_openai_response(&ant, &cascade_model_name);
                    axum::body::Bytes::from(
                        serde_json::to_vec(&oai).unwrap_or_else(|_| raw_bytes.to_vec()),
                    )
                }
                Err(_) => raw_bytes,
            }
        } else {
            raw_bytes
        };

        // The small model may have declared the task beyond its capability
        // (<CASCADE_FALLBACK> tag from get_small_model_system_prompt) — in
        // that case reroute the ORIGINAL request to the large model.
        let body_text = std::str::from_utf8(&body_bytes).unwrap_or_default();
        if body_text.contains(crate::intent_routing::FALLBACK_TAG) {
            info!("SMALL MODEL fallback tag detected, rerouting original request to large model");
            return reroute_large("quality_low").await;
        }

        let confidence = self.extract_confidence(&body_bytes);
        let keep_small = match confidence {
            Some(c) if c >= self.runtime.read().await.confidence_threshold => {
                info!("SMALL MODEL CONFIDENCE: {:.4} >= threshold, keeping", c);
                true
            }
            Some(c) => {
                info!(
                    "SMALL MODEL CONFIDENCE: {:.4} < threshold, rerouting to large",
                    c
                );
                false
            }
            None => {
                info!("No logprobs in small model response, keeping response");
                true
            }
        };

        if keep_small {
            if let Some(ref key) = session_key {
                self.session_cache
                    .insert(key.clone(), target_url.clone())
                    .await;
            }
            // Meter usage, record node latency, and rewrite model id cleanly.
            let usage_base = UsageEvent::from_headers(headers, "chat", "small");
            let mut usage = ChatUsageTracker::new(
                self.usage.clone(),
                usage_base,
                &small_payload,
                sent_at,
                small_payload.client_wants_stream_usage(),
            );
            let out_bytes =
                if let Ok(mut v) = serde_json::from_slice::<serde_json::Value>(&body_bytes) {
                    usage.observe_value(&v);
                    if let Some(m) = v.get_mut("model") {
                        if m.as_str() != Some(cascade_model_name.as_str()) {
                            *m = serde_json::Value::String(cascade_model_name.clone());
                        }
                    }
                    axum::body::Bytes::from(
                        serde_json::to_vec(&v).unwrap_or_else(|_| body_bytes.to_vec()),
                    )
                } else {
                    body_bytes
                };

            let mut hdrs = HeaderMap::new();
            hdrs.insert("content-type", HeaderValue::from_static("application/json"));
            hdrs.insert("x-cascade-route", HeaderValue::from_static("auto-small"));
            if let Ok(hv) = HeaderValue::from_str(&cascade_model_name) {
                hdrs.insert("x-model-name", hv);
            }
            if let Some(ref id) = target_node {
                if let Ok(hv) = HeaderValue::from_str(id) {
                    hdrs.insert("x-cascade-node", hv);
                }
            }
            if let Some(c) = confidence {
                let val = format!("{:.4}", c);
                if let Ok(hv) = HeaderValue::from_str(&val) {
                    hdrs.insert("x-confidence", hv);
                }
            }
            self.metrics.record_request("small");
            return Ok((hdrs, Body::from(out_bytes)));
        }

        info!("Rerouting original request to large text model");
        reroute_large("quality_low").await
    }

    fn extract_confidence(&self, body: &[u8]) -> Option<f64> {
        let value: serde_json::Value = serde_json::from_slice(body).ok()?;
        let choices = value.get("choices")?.as_array()?;
        let logprobs = choices.first()?.get("logprobs")?;
        let content = logprobs.get("content")?.as_array()?;
        if content.is_empty() {
            return None;
        }
        let sum: f64 = content
            .iter()
            .filter_map(|t| t.get("logprob")?.as_f64())
            .sum();
        let mean = sum / content.len() as f64;
        Some(mean.exp())
    }

    // =========================================================================
    // EXTRACTION ENDPOINT  (POST /v1/extraction)
    // =========================================================================

    /// Selects the best available extraction backend: lowest enabled priority
    /// whose circuit breaker is closed, sorted by `max_cost_per_hour` when
    /// tied.
    pub(crate) async fn select_extraction_backend(&self) -> Option<ExtractionBackendEntry> {
        let enabled: Vec<ExtractionBackendEntry> = {
            let backends = self.extraction_backends.read().await;
            backends
                .iter()
                .filter(|b| b.enabled && b.healthy)
                .cloned()
                .collect()
        };

        // Drop circuit-open backends before selection.
        let mut candidates: Vec<ExtractionBackendEntry> = Vec::with_capacity(enabled.len());
        for backend in enabled {
            if self.circuit_breaker.is_open(&backend.url).await {
                info!(
                    "EXTRACT_SKIP: backend '{}' (priority {}) circuit breaker open",
                    backend.id, backend.priority
                );
                continue;
            }
            candidates.push(backend);
        }

        if candidates.is_empty() {
            warn!("EXTRACT: no healthy extraction backend available");
            return None;
        }

        match self.config.extraction_strategy {
            ExtractionStrategy::Priority => {
                candidates.sort_by_key(|b| b.priority);
                candidates.into_iter().next()
            }
            ExtractionStrategy::RoundRobin => {
                // Deterministic pool order so the cursor maps to a stable node.
                candidates.sort_by(|a, b| a.id.cmp(&b.id));
                let expanded: Vec<&ExtractionBackendEntry> = candidates
                    .iter()
                    .flat_map(|b| std::iter::repeat_n(b, b.weight.max(1) as usize))
                    .collect();
                let idx = self.extraction_counter.fetch_add(1, Ordering::Relaxed);
                let picked = expanded[(idx as usize) % expanded.len()].clone();
                info!(
                    "EXTRACT_RR: cycle={} picked='{}' (priority {})",
                    idx, picked.id, picked.priority
                );
                Some(picked)
            }
        }
    }

    /// Registers or updates an extraction backend.
    pub async fn register_extraction_backend(&self, entry: ExtractionBackendEntry) {
        let mut backends = self.extraction_backends.write().await;
        if let Some(existing) = backends.iter_mut().find(|b| b.id == entry.id) {
            *existing = entry.clone();
            info!(
                "EXTRACT_REGISTER: updated backend '{}' (priority {})",
                entry.id, entry.priority
            );
        } else {
            info!(
                "EXTRACT_REGISTER: added backend '{}' (priority {})",
                entry.id, entry.priority
            );
            backends.push(entry);
        }
    }

    /// Removes an extraction backend by id.
    pub async fn remove_extraction_backend(&self, id: &str) -> bool {
        let mut backends = self.extraction_backends.write().await;
        let len_before = backends.len();
        backends.retain(|b| b.id != id);
        let removed = backends.len() < len_before;
        if removed {
            info!("EXTRACT_REGISTER: removed backend '{}'", id);
        }
        removed
    }

    /// Routes an extraction request to the best available backend with
    /// failover across healthy registry/config backends.
    pub async fn route_extraction(
        &self,
        payload: ChatCompletionRequest,
        is_streaming: bool,
        request_headers: &HeaderMap,
    ) -> Result<(HeaderMap, Body), ProxyError> {
        struct ExtractCandidate {
            id: String,
            url: String,
            cb_key: String,
            api_key: Option<String>,
            model: Option<String>,
            is_registry_node: bool,
        }

        let mut candidates: Vec<ExtractCandidate> = Vec::new();
        for node in self.registry.read().await.pick_candidates("extraction") {
            if self.circuit_breaker.is_open(&node.endpoint_url).await {
                continue;
            }
            candidates.push(ExtractCandidate {
                id: node.id,
                cb_key: node.endpoint_url.clone(),
                url: node.endpoint_url,
                api_key: node.bearer_token,
                model: node.model,
                is_registry_node: true,
            });
        }

        if let Some(first_backend) = self.select_extraction_backend().await {
            let first_id = first_backend.id.clone();
            candidates.push(ExtractCandidate {
                id: first_backend.id.clone(),
                url: first_backend.completions_url(),
                cb_key: first_backend.url.clone(),
                api_key: first_backend.api_key.clone(),
                model: first_backend.model.clone(),
                is_registry_node: false,
            });
            // Append remaining healthy, non-open extraction backends as failover peers.
            let others: Vec<ExtractionBackendEntry> = {
                let backends = self.extraction_backends.read().await;
                let mut rest: Vec<_> = backends
                    .iter()
                    .filter(|b| b.enabled && b.healthy && b.id != first_id)
                    .cloned()
                    .collect();
                rest.sort_by_key(|b| b.priority);
                rest
            };
            for b in others {
                if !self.circuit_breaker.is_open(&b.url).await {
                    candidates.push(ExtractCandidate {
                        id: b.id.clone(),
                        url: b.completions_url(),
                        cb_key: b.url.clone(),
                        api_key: b.api_key.clone(),
                        model: b.model.clone(),
                        is_registry_node: false,
                    });
                }
            }
        }

        if candidates.is_empty() {
            return Err(ProxyError::unreachable(
                StatusCode::SERVICE_UNAVAILABLE,
                "extraction",
                "no healthy extraction backend available",
            ));
        }

        let (top_p, top_k) = extract_sampling_params(payload.metadata.as_ref());
        let mut base_clean = payload.clone();
        base_clean.metadata = None;
        base_clean.route_hint = None;
        clamp_request_max_output_tokens(&mut base_clean, self.config.max_output_tokens);
        base_clean.stream_options = if is_streaming {
            Some(serde_json::json!({"include_usage": true}))
        } else {
            None
        };
        let client_wants_usage = payload.client_wants_stream_usage();
        let usage_base = UsageEvent::from_headers(request_headers, "chat", "extraction");

        let mut last_err: Option<ProxyError> = None;
        for cand in candidates {
            let mut clean = base_clean.clone();
            if let Some(model) = cand.model.as_deref().filter(|m| !m.is_empty()) {
                clean.model = model.to_string();
            }
            let mut body_json =
                prepare_openai_upstream_body(&clean, top_p, top_k, self.config.max_output_tokens);
            let send_extract = |json_body: &serde_json::Value| {
                let mut req_builder = self.http_client.post(&cand.url).json(json_body);
                if let Some(api_key) = cand.api_key.as_deref().filter(|k| !k.is_empty()) {
                    req_builder =
                        req_builder.header("Authorization", format!("Bearer {}", api_key));
                }
                req_builder.send()
            };
            info!("EXTRACT_ROUTE: target='{}' url={}", cand.id, cand.url);
            let mut sent_at = Instant::now();
            let mut backend_response = match send_extract(&body_json).await {
                Ok(resp) => resp,
                Err(e) => {
                    self.circuit_breaker.record_failure(&cand.cb_key).await;
                    last_err = Some(ProxyError::unreachable(
                        StatusCode::SERVICE_UNAVAILABLE,
                        &cand.id,
                        format!("extraction backend unreachable: {}", e),
                    ));
                    continue;
                }
            };

            if is_streaming
                && backend_response.status() == StatusCode::BAD_REQUEST
                && body_json.get("stream_options").is_some()
            {
                let err_body = backend_response.text().await.unwrap_or_default();
                let should_retry = payload.stream_options.is_none()
                    || err_body.to_ascii_lowercase().contains("stream_options");
                if should_retry {
                    warn!(
                        "Extraction upstream '{}' rejected stream_options with 400; retrying once without stream_options",
                        cand.id
                    );
                    if let Some(obj) = body_json.as_object_mut() {
                        obj.remove("stream_options");
                    }
                    sent_at = Instant::now();
                    backend_response = match send_extract(&body_json).await {
                        Ok(resp) => resp,
                        Err(e) => {
                            self.circuit_breaker.record_failure(&cand.cb_key).await;
                            last_err = Some(ProxyError::unreachable(
                                StatusCode::SERVICE_UNAVAILABLE,
                                &cand.id,
                                format!("extraction backend unreachable: {}", e),
                            ));
                            continue;
                        }
                    };
                } else {
                    return Err(ProxyError::new(
                        StatusCode::BAD_REQUEST.as_u16(),
                        &cand.id,
                        format!(
                            "extraction backend returned HTTP 400: {}",
                            err_body.chars().take(300).collect::<String>()
                        ),
                    ));
                }
            }

            let header_latency_ms = sent_at.elapsed().as_millis() as u64;
            let status = backend_response.status();
            if !status.is_success() {
                if status.as_u16() >= 500 {
                    self.circuit_breaker.record_failure(&cand.cb_key).await;
                }
                let err_body = backend_response.text().await.unwrap_or_default();
                let error_code =
                    StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
                let err = ProxyError::new(
                    error_code.as_u16(),
                    &cand.id,
                    format!(
                        "extraction backend returned HTTP {}: {}",
                        status,
                        err_body.chars().take(300).collect::<String>()
                    ),
                );
                if status.as_u16() >= 500 {
                    last_err = Some(err);
                    continue;
                }
                return Err(err);
            }

            self.circuit_breaker.record_success(&cand.cb_key).await;
            if cand.is_registry_node {
                self.registry
                    .write()
                    .await
                    .record_request_latency(&cand.id, header_latency_ms);
            }
            self.metrics.record_request("extraction");

            let mut headers = HeaderMap::new();
            if is_streaming {
                headers.insert(
                    "content-type",
                    HeaderValue::from_static("text/event-stream"),
                );
                headers.insert("cache-control", HeaderValue::from_static("no-cache"));
                headers.insert("connection", HeaderValue::from_static("keep-alive"));
            } else {
                headers.insert("content-type", HeaderValue::from_static("application/json"));
            }

            if is_streaming {
                struct ExtractStreamState<S> {
                    inner: S,
                    pending: Vec<u8>,
                    usage: ChatUsageTracker,
                    done: bool,
                }
                let state = ExtractStreamState {
                    inner: backend_response.bytes_stream(),
                    pending: Vec::new(),
                    usage: ChatUsageTracker::new(
                        self.usage.clone(),
                        usage_base,
                        &clean,
                        sent_at,
                        client_wants_usage,
                    ),
                    done: false,
                };
                fn flush_extract_frames(
                    pending: &mut Vec<u8>,
                    usage: &mut ChatUsageTracker,
                    flush_eof: bool,
                ) -> Vec<u8> {
                    let mut out = Vec::new();
                    while let Some(frame_text) = crate::anthropic::pop_sse_frame(pending) {
                        let norm = frame_text.replace("\r\n", "\n");
                        let trimmed = norm.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if let Some(kept) = usage.observe_frame(trimmed) {
                            out.extend_from_slice(kept.as_bytes());
                            out.extend_from_slice(b"\n\n");
                        }
                    }
                    if flush_eof && !pending.is_empty() {
                        let leftover = String::from_utf8_lossy(pending).replace("\r\n", "\n");
                        pending.clear();
                        let trimmed = leftover.trim();
                        if !trimmed.is_empty() {
                            if let Some(kept) = usage.observe_frame(trimmed) {
                                out.extend_from_slice(kept.as_bytes());
                                out.extend_from_slice(b"\n\n");
                            }
                        }
                    }
                    out
                }
                let stream = futures_util::stream::unfold(state, |mut st| async move {
                    loop {
                        if st.done {
                            return None;
                        }
                        match st.inner.next().await {
                            Some(Ok(chunk)) => {
                                st.pending.extend_from_slice(&chunk);
                                let out =
                                    flush_extract_frames(&mut st.pending, &mut st.usage, false);
                                if !out.is_empty() {
                                    return Some((
                                        Ok::<_, std::io::Error>(axum::body::Bytes::from(out)),
                                        st,
                                    ));
                                }
                            }
                            Some(Err(e)) => {
                                st.done = true;
                                return Some((Err(std::io::Error::other(e)), st));
                            }
                            None => {
                                st.done = true;
                                let out =
                                    flush_extract_frames(&mut st.pending, &mut st.usage, true);
                                if !out.is_empty() {
                                    return Some((
                                        Ok::<_, std::io::Error>(axum::body::Bytes::from(out)),
                                        st,
                                    ));
                                }
                                return None;
                            }
                        }
                    }
                });
                return Ok((headers, Body::from_stream(stream)));
            }

            let body_bytes = backend_response.bytes().await.map_err(|_| {
                ProxyError::unreachable(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &cand.id,
                    "failed to read extraction response",
                )
            })?;

            let mut usage = ChatUsageTracker::new(
                self.usage.clone(),
                usage_base,
                &clean,
                sent_at,
                client_wants_usage,
            );
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body_bytes) {
                usage.observe_value(&v);
            }

            return Ok((headers, Body::from(body_bytes)));
        }

        Err(last_err.unwrap_or_else(|| {
            ProxyError::unreachable(
                StatusCode::SERVICE_UNAVAILABLE,
                "extraction",
                "all extraction backends failed",
            )
        }))
    }

    // =========================================================================
    // RAG WORKER ROUTING  (POST /v1/rag/extract)
    // =========================================================================

    /// Forwards a LightRAG graph-extraction job to an active `rag_worker`
    /// node. The body is passed through untouched (extraction payloads are
    /// worker-specific); responses are streamed back. Returns `None`-style
    /// 503 upstream when no node is registered so callers/UI can react.
    pub async fn route_rag_extract(
        &self,
        content_type: Option<&str>,
        body: axum::body::Bytes,
    ) -> Result<(HeaderMap, Body, String), ProxyError> {
        let node = self.pick_node("rag_worker").await.ok_or_else(|| {
            ProxyError::unreachable(
                StatusCode::SERVICE_UNAVAILABLE,
                "rag_worker",
                "no active rag_worker node registered (provision one via PUT /web/api/upstreams/rag_worker)",
            )
        })?;

        if self.circuit_breaker.is_open(&node.endpoint_url).await {
            self.metrics.record_fallback("backend_unavailable");
            return Err(ProxyError::unreachable(
                StatusCode::SERVICE_UNAVAILABLE,
                "rag_worker",
                format!("rag_worker '{}' circuit breaker open", node.id),
            ));
        }

        let mut request = self.http_client.post(&node.endpoint_url).body(body);
        if let Some(token) = &node.bearer_token {
            request = request.bearer_auth(token);
        }
        let ct = content_type.unwrap_or("application/json");
        request = request.header("content-type", ct);

        let sent_at = Instant::now();
        let backend_response = match request.send().await {
            Ok(resp) => resp,
            Err(e) => {
                self.circuit_breaker
                    .record_failure(&node.endpoint_url)
                    .await;
                return Err(ProxyError::unreachable(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "rag_worker",
                    format!("rag_worker unreachable: {}", e),
                ));
            }
        };
        let header_latency_ms = sent_at.elapsed().as_millis() as u64;

        let status = backend_response.status();
        if !status.is_success() {
            if status.as_u16() >= 500 {
                self.circuit_breaker
                    .record_failure(&node.endpoint_url)
                    .await;
            }
            let err_body = backend_response.text().await.unwrap_or_default();
            return Err(ProxyError::new(
                StatusCode::from_u16(status.as_u16())
                    .unwrap_or(StatusCode::BAD_GATEWAY)
                    .as_u16(),
                "rag_worker",
                format!(
                    "rag_worker returned HTTP {}: {}",
                    status,
                    err_body.chars().take(300).collect::<String>()
                ),
            ));
        }

        self.circuit_breaker
            .record_success(&node.endpoint_url)
            .await;
        self.registry
            .write()
            .await
            .record_request_latency(&node.id, header_latency_ms);
        self.metrics.record_request("rag_worker");

        let mut headers = HeaderMap::new();
        headers.insert(
            "content-type",
            HeaderValue::from_str(
                backend_response
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("application/json"),
            )
            .unwrap_or(HeaderValue::from_static("application/json")),
        );
        if let Ok(v) = HeaderValue::from_str(&node.id) {
            headers.insert("x-cascade-node", v);
        }
        headers.insert("x-cascade-route", HeaderValue::from_static("rag-worker"));

        let stream = backend_response
            .bytes_stream()
            .map(|item| item.map_err(std::io::Error::other));
        Ok((headers, Body::from_stream(stream), node.id))
    }
}

/// Normalize a single SSE chunk forwarded to the client:
/// - rewrite the backend model id to the unified `cascade_model_name`
/// - preserve `reasoning_content`/`reasoning` deltas separately (never merge into `content`)
///
/// Returns `None` for non-chunk frames (keepalives, `[DONE]`).
fn normalize_event_json(raw: &str, model_name: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return None;
    }
    let trimmed = trimmed.strip_prefix("data: ").unwrap_or(trimmed);
    let trimmed = trimmed.strip_prefix("data:").unwrap_or(trimmed).trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return None;
    }

    let Ok(mut event) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        // Not a JSON chat chunk. OpenAI-compatible clients JSON.parse every
        // `data:` event, so forwarding raw non-JSON (llama.cpp SSE keep-alive
        // comments like a bare `:`) made LibreChat agents fatal:
        // "Unexpected token ':' is not valid JSON". Drop instead of wrapping.
        return None;
    };

    // Unified model identity: rewrite backend model id in every chunk.
    if let Some(model) = event.get_mut("model") {
        if model.as_str() != Some(model_name) {
            *model = serde_json::Value::String(model_name.to_string());
        }
    }

    // Delta lives under choices[0].delta in the OpenAI SSE shape.
    let Some(delta) = event
        .get_mut("choices")
        .and_then(|c| c.as_array_mut())
        .and_then(|c| c.get_mut(0))
        .and_then(|c| c.get_mut("delta"))
    else {
        return Some(format!(
            "data: {}",
            serde_json::to_string(&event).unwrap_or_default()
        ));
    };

    // Keep the NORMALIZE trace log minimal: log shapes, never reasoning
    // content (chain-of-thought must not land in gateway logs).
    if delta.get("reasoning_content").is_some() || delta.get("reasoning").is_some() {
        tracing::trace!(target: "cascade_llm::state", "NORMALIZE chunk with reasoning delta (passthrough)");
    }

    // ★ The role default MUST run BEFORE the tool_calls early-return below.
    //
    // Measured 2026-11-12: OVMS' aux graph opens a tool-call turn with the
    // tool_call chunk ITSELF — there is no separate `delta.role` frame — so
    // the early return kept the chunk role-less. LibreChat opens the
    // assistant message from the role; a role-less tool call is dropped
    // silently and the agent turn ends EMPTY (gotcha 47). The main model
    // (LFM2.5) does send an opening role chunk, which is why only the aux
    // route lost its tool calls.
    if delta.get("role").is_none() {
        delta["role"] = serde_json::Value::String("assistant".to_string());
    }

    if delta.get("tool_calls").is_some() || delta.get("function_call").is_some() {
        return Some(format!(
            "data: {}",
            serde_json::to_string(&event).unwrap_or_default()
        ));
    }
    // Reasoning/thinking is deliberately NOT merged into `content`.  The small
    // and large backends surface chain-of-thought via `reasoning_content`
    // (llama.cpp Qwen/Gemma-style); OpenAI-compatible clients like Hermes
    // render only `content` and optionally expose reasoning separately
    // (show_reasoning).  Merging here leaks the whole CoT into the visible
    // answer (regression 2026-09-10: Hermes "Opencode ssh" session).
    Some(format!(
        "data: {}",
        serde_json::to_string(&event).unwrap_or_default()
    ))
}

/// Usage event skeleton for a non-chat call proxied by a handler (embeddings,
/// rerank, audio, image). The caller fills the kind-specific counters.
pub(crate) fn passthrough_usage(
    headers: &HeaderMap,
    kind: &str,
    route: &str,
    status: u16,
    started: Instant,
) -> UsageEvent {
    let mut ev = UsageEvent::from_headers(headers, kind, route);
    ev.status = status;
    ev.latency_ms = started.elapsed().as_millis() as u64;
    ev
}

/// Estimated characters per token for the usage fallback when the upstream
/// returned no usage block (matches the `chars/4` rule used across the stack).
const USAGE_CHARS_PER_TOKEN: u64 = 4;

/// Characters of prompt text in a chat request: message text parts, tool-call
/// payloads and the tool/function schemas. Used only for the estimate fallback.
fn prompt_char_len(payload: &ChatCompletionRequest) -> u64 {
    let mut n: u64 = 0;
    for m in &payload.messages {
        n += match &m.content {
            Some(MessageContent::Text(t)) => t.chars().count() as u64,
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .map(|p| match p {
                    MessageContentPart::Text { text } => text.chars().count() as u64,
                    _ => 0,
                })
                .sum(),
            None => 0,
        };
        if let Some(tc) = &m.tool_calls {
            n += tc.to_string().chars().count() as u64;
        }
    }
    for schema in [&payload.tools, &payload.functions].into_iter().flatten() {
        n += schema.to_string().chars().count() as u64;
    }
    n
}

/// Usage metering for one chat call (streamed or not). Captures the upstream's
/// usage block when present, otherwise counts completion text for an estimate.
/// Records exactly one `UsageEvent` when dropped, which for a stream is when
/// the stream finishes or the client disconnects.
pub(crate) struct ChatUsageTracker {
    recorder: Arc<crate::usage::UsageRecorder>,
    event: UsageEvent,
    started: Instant,
    client_wants_usage: bool,
    prompt_chars: u64,
    usage_prompt: Option<u64>,
    usage_completion: Option<u64>,
    completion_chars: u64,
    served_model: Option<String>,
}

impl ChatUsageTracker {
    fn new(
        recorder: Arc<crate::usage::UsageRecorder>,
        mut event: UsageEvent,
        payload: &ChatCompletionRequest,
        started: Instant,
        client_wants_usage: bool,
    ) -> Self {
        event.model = payload.model.clone();
        Self {
            recorder,
            event,
            started,
            client_wants_usage,
            prompt_chars: prompt_char_len(payload),
            usage_prompt: None,
            usage_completion: None,
            completion_chars: 0,
            served_model: None,
        }
    }

    /// Inspect one parsed chunk or full response body.
    fn observe_value(&mut self, v: &serde_json::Value) {
        if self.served_model.is_none() {
            if let Some(m) = v.get("model").and_then(|m| m.as_str()) {
                self.served_model = Some(m.to_string());
            }
        }
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            if let Some(p) = u.get("prompt_tokens").and_then(|x| x.as_u64()) {
                self.usage_prompt = Some(p);
            }
            if let Some(c) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                self.usage_completion = Some(c);
            }
        }
        // Choice-less frames (the usage-only chunk) simply contribute nothing here.
        let Some(choices) = v.get("choices").and_then(|c| c.as_array()) else {
            return;
        };
        for choice in choices {
            let Some(msg) = choice.get("delta").or_else(|| choice.get("message")) else {
                continue;
            };
            for key in ["content", "reasoning_content", "reasoning"] {
                if let Some(s) = msg.get(key).and_then(|s| s.as_str()) {
                    self.completion_chars += s.chars().count() as u64;
                }
            }
            for key in ["tool_calls", "function_call"] {
                if let Some(tc) = msg.get(key).filter(|t| !t.is_null()) {
                    self.completion_chars += tc.to_string().chars().count() as u64;
                }
            }
        }
    }

    /// Inspect one SSE `data:` frame before it is normalized. Returns the text
    /// to keep, or `None` to drop the frame. Frames this cannot parse pass
    /// through unchanged (the normalizer drops non-JSON frames itself).
    ///
    /// Usage-only frames (`"choices": []` plus a `usage` block) are dropped for
    /// clients that did not ask for `stream_options.include_usage`, so they see
    /// the same stream as before. A frame that carries both content and usage
    /// keeps its content and loses only the `usage` key.
    fn observe_frame(&mut self, raw: &str) -> Option<String> {
        let body = raw.trim();
        let body = body.strip_prefix("data:").unwrap_or(body).trim();
        if body.is_empty() || body == "[DONE]" {
            return Some(raw.to_string());
        }
        let Ok(mut v) = serde_json::from_str::<serde_json::Value>(body) else {
            return Some(raw.to_string());
        };
        self.observe_value(&v);
        let usage_present = v.get("usage").is_some_and(|u| !u.is_null());
        if !usage_present || self.client_wants_usage {
            return Some(raw.to_string());
        }
        let choice_less = v
            .get("choices")
            .and_then(|c| c.as_array())
            .is_none_or(|a| a.is_empty());
        if choice_less {
            return None;
        }
        if let Some(obj) = v.as_object_mut() {
            obj.remove("usage");
        }
        Some(format!("data: {}", v))
    }
}

impl Drop for ChatUsageTracker {
    fn drop(&mut self) {
        let (prompt_tokens, prompt_est) = match self.usage_prompt {
            Some(p) => (p, false),
            None => (self.prompt_chars / USAGE_CHARS_PER_TOKEN, true),
        };
        let (completion_tokens, completion_est) = match self.usage_completion {
            Some(c) => (c, false),
            None => (self.completion_chars / USAGE_CHARS_PER_TOKEN, true),
        };
        let mut ev = self.event.clone();
        if let Some(m) = self.served_model.take() {
            ev.model = m;
        }
        ev.prompt_tokens = prompt_tokens;
        ev.completion_tokens = completion_tokens;
        ev.estimated = prompt_est || completion_est;
        ev.status = 200;
        ev.latency_ms = self.started.elapsed().as_millis() as u64;
        self.recorder.record(ev);
    }
}

#[cfg(test)]
mod normalize_tests {
    use super::normalize_event_json;

    #[test]
    fn rewrites_model_and_preserves_reasoning_content() {
        let chunk = r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"reasoning_content":"\nThe"}}],"created":1788978989,"id":"chatcmpl-x","model":"/models/gguf.backend.gguf","object":"chat.completion.chunk"}"#;
        let out = normalize_event_json(chunk, "cascade-hybrid-v1").unwrap();
        assert!(
            out.contains("\"model\":\"cascade-hybrid-v1\""),
            "model rewritten: {out}"
        );
        assert!(
            out.contains("reasoning_content"),
            "reasoning must stay separate (NOT merged into content): {out}"
        );
        assert!(
            !out.contains("\"content\":\"\\nThe\""),
            "CoT must not leak into content: {out}"
        );
    }

    #[test]
    fn preserves_other_reasoning_field_names() {
        let chunk = r#"data: {"choices":[{"delta":{"reasoning":"<thinking>plan</thinking>"}}],"id":"chatcmpl-x","model":"/models/raw.gguf","object":"chat.completion.chunk"}"#;
        let out = normalize_event_json(chunk, "cascade-hybrid-v1").unwrap();
        assert!(out.contains("\"reasoning\":\"<thinking>"));
        assert!(!out.contains("\"content\":\"<thinking>"));
    }

    #[test]
    fn rewrites_model_on_plain_content_chunk() {
        let chunk = r#"data: {"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}],"created":1,"id":"chatcmpl-x","model":"/models/raw.gguf","object":"chat.completion.chunk"}"#;
        let out = normalize_event_json(chunk, "cascade-hybrid-v1").unwrap();
        assert!(out.contains("\"model\":\"cascade-hybrid-v1\""));
        assert!(!out.contains("/models/raw.gguf"));
    }

    #[test]
    fn rewrites_model_on_tool_call_chunk() {
        let chunk = r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"x\":1}"}}]},"finish_reason":null,"index":0}],"id":"chatcmpl-x","model":"/models/raw.gguf","object":"chat.completion.chunk"}"#;
        let out = normalize_event_json(chunk, "cascade-hybrid-v1").unwrap();
        assert!(out.contains("\"model\":\"cascade-hybrid-v1\""));
        assert!(out.contains("tool_calls"));
    }

    /// ★ Regression (2026-11-12): OVMS' aux graph opens a tool-call turn
    /// with the tool_call chunk ITSELF — no separate `delta.role` frame.
    /// LibreChat opens the assistant message from the role, so a role-less
    /// tool call was dropped silently and the agent turn ended EMPTY.
    /// The role default must therefore run BEFORE the tool_calls early
    /// return.
    #[test]
    fn adds_role_to_a_tool_call_chunk_that_opens_the_turn() {
        let chunk = r#"data: {"choices":[{"delta":{"tool_calls":[{"id":"abc","type":"function","index":0,"function":{"name":"web_search_mcp_web-search"}}]},"finish_reason":null,"index":0}],"id":"chatcmpl-x","model":"/models/raw.gguf","object":"chat.completion.chunk"}"#;
        let out = normalize_event_json(chunk, "cascade-hybrid-v1").unwrap();
        assert!(
            out.contains("\"role\":\"assistant\""),
            "a tool call that opens the turn must declare the role: {out}"
        );
        assert!(out.contains("web_search_mcp_web-search"));
    }

    #[test]
    fn keeps_an_explicit_role_on_a_tool_call_chunk() {
        let chunk = r#"data: {"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"function":{"name":"x"}}]},"finish_reason":null,"index":0}],"id":"chatcmpl-x","model":"/models/raw.gguf","object":"chat.completion.chunk"}"#;
        let out = normalize_event_json(chunk, "cascade-hybrid-v1").unwrap();
        assert_eq!(out.matches("\"role\":\"assistant\"").count(), 1, "{out}");
    }

    #[test]
    fn drops_non_json_frames() {
        assert!(normalize_event_json("data: not json at all", "cascade-hybrid-v1").is_none());
        assert!(normalize_event_json(":", "cascade-hybrid-v1").is_none());
        assert!(normalize_event_json(": keepalive", "cascade-hybrid-v1").is_none());
        assert!(normalize_event_json("data: :", "cascade-hybrid-v1").is_none());
    }

    #[test]
    fn drops_done_frame() {
        assert!(normalize_event_json("data: [DONE]", "cascade-hybrid-v1").is_none());
        assert!(normalize_event_json("", "cascade-hybrid-v1").is_none());
    }

    #[test]
    fn preserves_reasoning_model_rewrite_when_no_reasoning_key() {
        // Backend /v1/completions chunks (non-chat) have no delta at all —
        // model rewrite must still be applied and serialized.
        let chunk = r#"data: {"choices":[{"text":"Hello","finish_reason":"length","index":0}],"model":"/models/base.bin","object":"text_completion","id":"cmpl"}"#;
        let out = normalize_event_json(chunk, "cascade-hybrid-v1").unwrap();
        assert!(out.contains("\"model\":\"cascade-hybrid-v1\""));
        assert!(out.contains("\"text\":\"Hello\""));
    }
}

#[cfg(test)]
mod vision_refusal_tests {
    use super::GatewayState;

    // A blind aux answer ("kein Bild zur Verfügung gestellt", 84 chars in the
    // incident) must be detected, never cached, never injected as the image
    // description — the main model would repeat the refusal verbatim.
    #[test]
    fn blind_answers_are_refusals() {
        assert!(GatewayState::is_vision_refusal(
            "Ich kann das Bild nicht beschreiben, da mir kein Bild zur Verfügung gestellt wurde."
        ));
        assert!(GatewayState::is_vision_refusal("Kein Bild."));
        assert!(GatewayState::is_vision_refusal(
            "I cannot describe the image."
        ));
        assert!(GatewayState::is_vision_refusal("Kein Bild",));
    }

    #[test]
    fn real_descriptions_pass() {
        let desc = "Das Bild zeigt eine Statue der Freiheitsgöttin auf einem Sockel vor einer Wasserfläche. \
                    Im Hintergrund sind Hügel und ein hellblauer Himmel zu sehen, im Vordergrund eine Uferpromenade.";
        assert!(!GatewayState::is_vision_refusal(desc));
        assert!(!GatewayState::is_vision_refusal(
            "Der See ist der Wörthersee; das Bild zeigt das Schiffsanlegepodest mit der Aufschrift KLAGENFURT-SEE."
        ));
    }
}

#[cfg(test)]
mod route_hint_tests {
    use super::{GatewayState, RouteDecision};

    // GatewayState::hint_to_decision is the single mapping used by both header and
    // body route hints. The canonical values documented in the settings page
    // and docs/routing-settings.md must resolve to their real backends.
    #[test]
    fn canonical_resource_names_map_to_expected_decisions() {
        use RouteDecision::*;
        for (hint, want) in [
            ("inference-server", Inference),
            ("main", Inference),
            ("large", Inference),
            ("auxiliary-server", Auxiliary),
            ("small", Auxiliary),
            ("auxiliary", Auxiliary),
            ("compression", Auxiliary),
            ("auto-small", Auto),
            ("auto-large", Auto),
            ("session-affinity", Auto),
            ("auto", Auto),
            ("ocr", Ocr),
            ("vision", Ocr),
            ("rag-worker", Inference),
        ] {
            assert_eq!(
                GatewayState::hint_to_decision(hint),
                want,
                "hint {hint:?} mapped incorrectly"
            );
        }
    }

    #[test]
    fn is_case_sensitive_after_lowercasing_callers() {
        // header_route_hint lowercases before calling; document that contract.
        assert_eq!(
            GatewayState::hint_to_decision("auxiliary-server"),
            RouteDecision::Auxiliary
        );
    }
}

#[cfg(test)]
mod extraction_routing_tests {
    use super::*;
    use crate::cascade_features::MetricsRegistry;
    use crate::db::Db;

    fn backend(id: &str, priority: u32, weight: u32) -> ExtractionBackendEntry {
        ExtractionBackendEntry {
            id: id.to_string(),
            backend_type: ExtractionBackendType::Local,
            name: id.to_string(),
            url: format!("http://{id}.test:8080"),
            model: None,
            api_key: None,
            enabled: true,
            priority,
            weight,
            max_cost_per_hour: None,
            last_validated: None,
            healthy: true,
        }
    }

    fn state_with(strategy: ExtractionStrategy) -> GatewayState {
        let mut cfg = AppConfig::from_env();
        cfg.extraction_strategy = strategy;
        GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        )
    }

    async fn picks(state: &GatewayState, n: usize) -> Vec<String> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(state.select_extraction_backend().await.unwrap().id);
        }
        out
    }

    #[test]
    fn strategy_parses_aliases() {
        assert_eq!(
            ExtractionStrategy::parse("round_robin"),
            Some(ExtractionStrategy::RoundRobin)
        );
        assert_eq!(
            ExtractionStrategy::parse("priority"),
            Some(ExtractionStrategy::Priority)
        );
        assert_eq!(ExtractionStrategy::parse("bogus"), None);
        assert_eq!(ExtractionStrategy::default(), ExtractionStrategy::Priority);
    }

    #[tokio::test]
    async fn priority_mode_always_prefers_lower_priority() {
        let state = state_with(ExtractionStrategy::Priority);
        state
            .register_extraction_backend(backend("gpu", 10, 1))
            .await;
        state
            .register_extraction_backend(backend("local", 99, 1))
            .await;
        assert_eq!(picks(&state, 4).await, vec!["gpu", "gpu", "gpu", "gpu"]);
    }

    #[tokio::test]
    async fn round_robin_alternates_local_and_gpu() {
        let state = state_with(ExtractionStrategy::RoundRobin);
        state
            .register_extraction_backend(backend("gpu", 10, 1))
            .await;
        state
            .register_extraction_backend(backend("local", 99, 1))
            .await;
        assert_eq!(picks(&state, 4).await, vec!["gpu", "local", "gpu", "local"]);
    }

    #[tokio::test]
    async fn round_robin_honours_weight() {
        let state = state_with(ExtractionStrategy::RoundRobin);
        state
            .register_extraction_backend(backend("gpu", 10, 2))
            .await;
        state
            .register_extraction_backend(backend("local", 99, 1))
            .await;
        let got = picks(&state, 6).await;
        assert_eq!(got.iter().filter(|p| *p == "gpu").count(), 4);
        assert_eq!(got.iter().filter(|p| *p == "local").count(), 2);
    }

    #[tokio::test]
    async fn round_robin_skips_unhealthy_backend() {
        let state = state_with(ExtractionStrategy::RoundRobin);
        state
            .register_extraction_backend(backend("gpu", 10, 1))
            .await;
        let mut local = backend("local", 99, 1);
        local.healthy = false;
        state.register_extraction_backend(local).await;
        assert_eq!(picks(&state, 3).await, vec!["gpu", "gpu", "gpu"]);
    }
}

#[cfg(test)]
mod usage_stream_tests {
    use super::{normalize_event_json, ChatUsageTracker};
    use crate::types::ChatCompletionRequest;
    use crate::usage::{UsageEvent, UsageRecorder};
    use serde_json::json;
    use std::time::Instant;

    fn payload(stream_options: Option<serde_json::Value>) -> ChatCompletionRequest {
        let mut v = json!({
            "model": "client-model",
            "messages": [{"role": "user", "content": "abcdefgh"}],
            "stream": true,
        });
        if let Some(o) = stream_options {
            v["stream_options"] = o;
        }
        serde_json::from_value(v).unwrap()
    }

    fn tracker(
        wants: bool,
    ) -> (
        ChatUsageTracker,
        tokio::sync::mpsc::UnboundedReceiver<UsageEvent>,
    ) {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let t = ChatUsageTracker::new(
            UsageRecorder::with_sender(tx),
            UsageEvent::default(),
            &payload(None),
            Instant::now(),
            wants,
        );
        (t, rx)
    }

    const CONTENT: &str = r#"data: {"id":"c1","model":"/models/backend.gguf","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}"#;
    const USAGE_ONLY: &str = r#"data: {"id":"c1","model":"/models/backend.gguf","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}"#;

    #[test]
    fn usage_only_frame_is_dropped_for_client_that_did_not_opt_in() {
        let (mut t, _rx) = tracker(false);
        assert!(t.observe_frame(CONTENT).is_some());
        assert!(t.observe_frame(USAGE_ONLY).is_none());
        assert_eq!(t.usage_prompt, Some(12));
        assert_eq!(t.usage_completion, Some(5));
    }

    #[test]
    fn usage_only_frame_is_passed_through_for_client_that_opted_in() {
        let (mut t, _rx) = tracker(true);
        let kept = t
            .observe_frame(USAGE_ONLY)
            .expect("opted-in client keeps usage frame");
        assert_eq!(kept, USAGE_ONLY);
        let normalized = normalize_event_json(&kept, "cascade-hybrid-v1").unwrap();
        assert!(normalized.contains("\"model\":\"cascade-hybrid-v1\""));
        assert!(normalized.contains("\"prompt_tokens\":12"));
        assert!(normalized.contains("\"choices\":[]"));
    }

    #[test]
    fn usage_on_a_content_frame_is_stripped_but_content_kept() {
        let frame = r#"data: {"model":"m","choices":[{"index":0,"delta":{"content":"end"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#;
        let (mut t, _rx) = tracker(false);
        let kept = t.observe_frame(frame).expect("content frame must survive");
        assert!(
            !kept.contains("usage"),
            "usage removed for old clients: {kept}"
        );
        assert!(kept.contains("\"content\":\"end\""));
        assert_eq!(t.usage_completion, Some(1));
    }

    #[test]
    fn choiceless_frame_without_usage_is_not_dropped() {
        let (mut t, _rx) = tracker(false);
        let frame = r#"data: {"id":"c1","choices":[]}"#;
        assert_eq!(t.observe_frame(frame).as_deref(), Some(frame));
    }

    #[test]
    fn malformed_and_done_frames_pass_through_unchanged() {
        let (mut t, _rx) = tracker(false);
        assert_eq!(
            t.observe_frame("data: not json at all").as_deref(),
            Some("data: not json at all")
        );
        assert_eq!(
            t.observe_frame(": keepalive").as_deref(),
            Some(": keepalive")
        );
        assert_eq!(
            t.observe_frame("data: [DONE]").as_deref(),
            Some("data: [DONE]")
        );
    }

    #[test]
    fn recorded_event_uses_upstream_usage_when_present() {
        let (t, mut rx) = tracker(false);
        let mut t = t;
        t.observe_frame(CONTENT);
        t.observe_frame(USAGE_ONLY);
        drop(t);
        let ev = rx.try_recv().expect("one usage event on drop");
        assert_eq!(ev.prompt_tokens, 12);
        assert_eq!(ev.completion_tokens, 5);
        assert!(!ev.estimated);
        assert_eq!(ev.model, "/models/backend.gguf");
        assert_eq!(ev.status, 200);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn recorded_event_estimates_when_upstream_sent_no_usage() {
        let (t, mut rx) = tracker(false);
        let mut t = t;
        // "abcdefgh" = 8 prompt chars -> 2 tokens; "Hi" + "there" = 7 chars -> 1 token.
        t.observe_frame(CONTENT);
        t.observe_frame(
            r#"data: {"model":"m","choices":[{"index":0,"delta":{"content":"there"}}]}"#,
        );
        drop(t);
        let ev = rx.try_recv().unwrap();
        assert!(ev.estimated);
        assert_eq!(ev.prompt_tokens, 2);
        assert_eq!(ev.completion_tokens, 1);
        // First served model seen wins (the first frame names the backend).
        assert_eq!(ev.model, "/models/backend.gguf");
    }

    #[test]
    fn non_stream_body_is_metered_from_its_usage_block() {
        let (mut t, mut rx) = tracker(false);
        t.observe_value(&json!({
            "model": "m",
            "choices": [{"message": {"role": "assistant", "content": "hello"}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2}
        }));
        drop(t);
        let ev = rx.try_recv().unwrap();
        assert_eq!(
            (ev.prompt_tokens, ev.completion_tokens, ev.estimated),
            (7, 2, false)
        );
    }

    #[test]
    fn prompt_estimate_counts_text_parts_and_tools() {
        let p: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "abcd"}, {"type": "image_url", "image_url": {"url": "x"}}]}],
            "tools": [{"type": "function"}]
        }))
        .unwrap();
        assert!(super::prompt_char_len(&p) >= 4);
    }
}

#[cfg(test)]
mod extraction_usage_tests {
    use super::*;
    use crate::cascade_features::MetricsRegistry;
    use crate::db::Db;
    use crate::types::{ExtractionBackendEntry, ExtractionBackendType};
    use crate::usage::{UsageEvent, UsageRecorder};
    use axum::http::HeaderValue;
    use axum::response::IntoResponse;
    use axum::routing::post;
    use axum::Json;
    use serde_json::json;
    use std::sync::Mutex;

    const STREAM_BODY: &str = "data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n\
data: {\"id\":\"c1\",\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7,\"total_tokens\":18}}\n\n\
data: [DONE]\n\n";

    /// Mock OpenAI-compatible backend. Records the `stream_options` it received.
    async fn spawn_backend(seen: Arc<Mutex<Vec<Option<serde_json::Value>>>>) -> String {
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let seen = seen.clone();
                async move {
                    seen.lock().unwrap().push(body.get("stream_options").cloned());
                    if body.get("stream").and_then(|s| s.as_bool()).unwrap_or(false) {
                        ([("content-type", "text/event-stream")], STREAM_BODY.to_string()).into_response()
                    } else {
                        Json(json!({
                            "id": "c2", "model": "m", "object": "chat.completion",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
                        }))
                        .into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    async fn state_with_backend(
        url: String,
    ) -> (
        GatewayState,
        tokio::sync::mpsc::UnboundedReceiver<UsageEvent>,
    ) {
        let mut cfg = AppConfig::from_env();
        cfg.extraction_strategy = ExtractionStrategy::Priority;
        let mut state = GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        state.usage = UsageRecorder::with_sender(tx);
        state
            .register_extraction_backend(ExtractionBackendEntry {
                id: "mock-extract".to_string(),
                backend_type: ExtractionBackendType::Local,
                name: "mock".to_string(),
                url,
                model: None,
                api_key: None,
                enabled: true,
                priority: 1,
                weight: 1,
                max_cost_per_hour: None,
                last_validated: None,
                healthy: true,
            })
            .await;
        (state, rx)
    }

    fn billing_headers() -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert("x-billing-user-id", HeaderValue::from_static("user-42"));
        h.insert("x-billing-tenant", HeaderValue::from_static("tenant-a"));
        h.insert(
            "x-billing-source",
            HeaderValue::from_static("knowledge-engine"),
        );
        h
    }

    fn request(stream: bool) -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "extract-model",
            "messages": [{"role": "user", "content": "extract entities"}],
            "stream": stream,
        }))
        .unwrap()
    }

    fn assert_attribution(ev: &UsageEvent) {
        assert_eq!(ev.kind, "chat");
        assert_eq!(ev.route, "extraction");
        assert_eq!(ev.user_id.as_deref(), Some("user-42"));
        assert_eq!(ev.tenant_id.as_deref(), Some("tenant-a"));
        assert_eq!(ev.source.as_deref(), Some("knowledge-engine"));
        assert_eq!(ev.prompt_tokens, 11);
        assert_eq!(ev.completion_tokens, 7);
        assert!(!ev.estimated);
        assert_eq!(ev.status, 200);
    }

    #[tokio::test]
    async fn non_stream_extraction_emits_exactly_one_usage_event() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (state, mut rx) = state_with_backend(spawn_backend(seen.clone()).await).await;

        let (_hdrs, body) = state
            .route_extraction(request(false), false, &billing_headers())
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        assert!(!bytes.is_empty());

        let ev = rx.recv().await.expect("one usage event");
        assert_attribution(&ev);
        assert!(rx.try_recv().is_err(), "exactly one event");
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[None],
            "no stream_options on non-stream"
        );
    }

    #[tokio::test]
    async fn stream_extraction_forces_usage_and_emits_exactly_one_event() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (state, mut rx) = state_with_backend(spawn_backend(seen.clone()).await).await;

        let (_hdrs, body) = state
            .route_extraction(request(true), true, &billing_headers())
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let out = String::from_utf8(bytes.to_vec()).unwrap();

        // Client did not opt in: the usage-only chunk is stripped, content and DONE kept.
        assert!(out.contains("\"content\":\"Hi\""), "{out}");
        assert!(out.contains("[DONE]"), "{out}");
        assert!(
            !out.contains("prompt_tokens"),
            "usage chunk must be stripped: {out}"
        );

        let ev = rx.recv().await.expect("one usage event");
        assert_attribution(&ev);
        assert!(rx.try_recv().is_err(), "exactly one event");
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[Some(json!({"include_usage": true}))],
            "stream must force include_usage upstream"
        );
    }
}

#[cfg(test)]
mod explicit_aux_header_tests {
    use super::*;
    use crate::cascade_features::MetricsRegistry;
    use crate::db::Db;
    use axum::http::HeaderMap;
    use axum::http::HeaderValue;
    use serde_json::json;

    fn state_with_default_route(dr: Option<&str>) -> GatewayState {
        let mut cfg = AppConfig::from_env();
        cfg.default_route = dr.map(|s| s.to_string());
        cfg.route_tools_to_large = true;
        cfg.large_model_multimodal = false;
        GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        )
    }

    fn payload_with_image_and_tools() -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "netai-hybrid",
            "messages": [
                {"role": "system", "content": "You are an expert architect and security reviewer. ".repeat(6)},
                {"role": "user", "content": [
                    {"type": "text", "text": "what is in this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}
            ],
            "tools": [{"type": "function", "function": {"name": "web_search", "parameters": {"type":"object"}}}]
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn explicit_aux_header_wins_default_route_and_image() {
        let state = state_with_default_route(Some("inference"));
        let payload = payload_with_image_and_tools();
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-cascade-route",
            HeaderValue::from_static("auxiliary-server"),
        );
        let decision = state.inspect_route(&payload, &headers).await;
        assert_eq!(decision, RouteDecision::Auxiliary);
    }

    #[tokio::test]
    async fn without_aux_header_default_route_stands() {
        let state = state_with_default_route(Some("inference"));
        let payload = payload_with_image_and_tools();
        let headers = HeaderMap::new();
        let decision = state.inspect_route(&payload, &headers).await;
        // With image+tools but no explicit aux header, default inference pin wins.
        assert_eq!(decision, RouteDecision::Inference);
    }
}

#[cfg(test)]
mod aux_image_ordering_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn image_parts_move_before_text_preserving_relative_order() {
        let mut payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "first text"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG1"}},
                    {"type": "text", "text": "second text"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG2"}},
                    {"type": "text", "text": "third text"}
                ]}
            ]
        }))
        .unwrap();

        GatewayState::reorder_image_parts_first(&mut payload);

        let parts = match &payload.messages[0].content {
            Some(MessageContent::Parts(p)) => p,
            _ => panic!("expected parts"),
        };
        assert_eq!(parts.len(), 5);
        // images first, relative order preserved
        match &parts[0] {
            MessageContentPart::ImageUrl { image_url } => {
                assert_eq!(image_url.url, "data:image/png;base64,IMG1")
            }
            _ => panic!("expected image first"),
        }
        match &parts[1] {
            MessageContentPart::ImageUrl { image_url } => {
                assert_eq!(image_url.url, "data:image/png;base64,IMG2")
            }
            _ => panic!("expected image second"),
        }
        match &parts[2] {
            MessageContentPart::Text { text } => assert_eq!(text, "first text"),
            _ => panic!("expected text third"),
        }
        match &parts[3] {
            MessageContentPart::Text { text } => assert_eq!(text, "second text"),
            _ => panic!("expected text fourth"),
        }
        match &parts[4] {
            MessageContentPart::Text { text } => assert_eq!(text, "third text"),
            _ => panic!("expected text fifth"),
        }
    }

    #[test]
    fn reorder_is_idempotent_and_ignores_text_only_messages() {
        let mut payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "sys text"},
                {"role": "user", "content": [
                    {"type": "text", "text": "t"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,X"}}
                ]}
            ]
        }))
        .unwrap();

        GatewayState::reorder_image_parts_first(&mut payload);
        GatewayState::reorder_image_parts_first(&mut payload);

        // system message stays text
        assert!(matches!(
            &payload.messages[0].content,
            Some(MessageContent::Text(_))
        ));
        let parts = match &payload.messages[1].content {
            Some(MessageContent::Parts(p)) => p,
            _ => panic!("expected parts"),
        };
        assert!(matches!(&parts[0], MessageContentPart::ImageUrl { .. }));
        assert!(matches!(&parts[1], MessageContentPart::Text { .. }));
    }
}

#[cfg(test)]
mod p0_p1_remediation_tests {
    use super::*;
    use crate::cascade_features::MetricsRegistry;
    use crate::db::Db;
    use crate::registry::RegisterUpstreamRequest;
    use axum::{
        http::HeaderMap,
        response::{IntoResponse, Response},
        routing::{get, post},
        Json, Router,
    };
    use http_body_util::BodyExt;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn test_state() -> GatewayState {
        let mut cfg = AppConfig::from_env();
        cfg.standalone = true;
        cfg.cb_threshold = 2;
        cfg.cb_reset_secs = 60;
        GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        )
    }

    #[test]
    fn truncate_str_never_panics_on_multibyte_utf8() {
        let s = "Überschrift — äöüß 🚀🔥";
        for max in 0..=s.len() + 2 {
            let cut = truncate_str(s, max);
            assert!(cut.len() <= max);
            assert!(std::str::from_utf8(cut.as_bytes()).is_ok());
        }
    }

    #[tokio::test]
    async fn ssrf_blocks_private_metadata_and_standalone_relative_urls() {
        let state = test_state();
        // Loopback, metadata IP, RFC1918, IPv6 ULA/loopback, IPv4-mapped IPv6, file://
        for url in [
            "http://127.0.0.1:8080/a.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/secret.png",
            "http://192.168.1.1/secret.png",
            "http://[::1]:8080/a.png",
            "http://[::ffff:169.254.169.254]/a.png",
            "http://localhost/a.png",
            "file:///etc/passwd",
            "/api/files/secret.png", // blocked in standalone
        ] {
            assert!(
                state.fetch_image_as_base64(url, false).await.is_none(),
                "expected SSRF block for {url}"
            );
        }

        // Redirect from allowed mock server to blocked metadata IP must be rejected.
        let app = Router::new()
            .route(
                "/redir",
                get(|| async {
                    Response::builder()
                        .status(302)
                        .header("location", "http://169.254.169.254/latest/meta-data/")
                        .body(Body::empty())
                        .unwrap()
                }),
            )
            .route(
                "/ok.png",
                get(|| async {
                    Response::builder()
                        .status(200)
                        .header("content-type", "image/png")
                        .body(Body::from(vec![1u8, 2, 3]))
                        .unwrap()
                }),
            )
            .route(
                "/huge.png",
                get(|| async {
                    Response::builder()
                        .status(200)
                        .header("content-type", "image/png")
                        .body(Body::from(vec![0u8; MAX_IMAGE_DOWNLOAD_BYTES + 1024]))
                        .unwrap()
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let base = format!("http://{addr}");

        // Even with allow_private=true, redirect to metadata IP 169.254.169.254 fails
        // unless allow_private allows private; with allow_private=false, 127.0.0.1 is blocked.
        assert!(state
            .fetch_image_as_base64(&format!("{base}/ok.png"), false)
            .await
            .is_none());
        // With allow_private=true (test/trusted mode), valid small image succeeds...
        let ok = state
            .fetch_image_as_base64(&format!("{base}/ok.png"), true)
            .await
            .unwrap();
        assert!(ok.starts_with("data:image/png;base64,"));
        // ...while >20 MiB image is rejected cleanly by the stream cap.
        assert!(state
            .fetch_image_as_base64(&format!("{base}/huge.png"), true)
            .await
            .is_none());
    }

    #[tokio::test]
    async fn hybrid_max_chars_zero_disables_limit_and_x_tier_premium_skips_aux() {
        let state = test_state();
        {
            let mut rt = state.runtime.write().await;
            rt.hybrid_auto = true;
            rt.default_route = Some("auto".to_string());
            rt.hybrid_aux_max_chars = 0; // 0 must disable the length limit!
        }
        let long_plain: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "netai-hybrid",
            "messages": [{"role": "user", "content": "Hello ".repeat(200)}]
        }))
        .unwrap();
        let h_std = HeaderMap::new();
        assert_eq!(
            state.inspect_route(&long_plain, &h_std).await,
            RouteDecision::Auxiliary
        );

        let mut h_prem = HeaderMap::new();
        h_prem.insert("x-tier", HeaderValue::from_static("premium"));
        assert_eq!(
            state.inspect_route(&long_plain, &h_prem).await,
            RouteDecision::Inference
        );
    }

    #[tokio::test]
    async fn default_route_auxiliary_not_overridden_by_intent_or_tools() {
        let mut cfg = AppConfig::from_env();
        cfg.default_route = Some("auxiliary".to_string());
        cfg.route_tools_to_large = true;
        let state = GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        let payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "netai-hybrid",
            "messages": [{"role": "user", "content": "Create an implementation plan roadmap"}],
            "tools": [{"type": "function", "function": {"name": "t", "parameters": {}}}]
        }))
        .unwrap();

        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "1", "model": "aux",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        state.registry.write().await.upsert(
            "auxiliary",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("http://{addr}/v1/chat/completions")),
                ..Default::default()
            },
        );
        let (hdrs, _) = state
            .route_request_with_fallback(payload, false, "standard", &HeaderMap::new(), "test")
            .await
            .unwrap();
        assert_eq!(hdrs["x-cascade-route"], "auxiliary-server");
    }

    #[tokio::test]
    async fn auxiliary_falls_back_to_main_node_when_no_aux_node_registered() {
        let state = test_state();
        let main = state
            .registry
            .write()
            .await
            .upsert(
                "main",
                RegisterUpstreamRequest {
                    id: Some("main-only".into()),
                    endpoint_url: Some("http://127.0.0.1:9999/v1/chat/completions".into()),
                    ..Default::default()
                },
            )
            .node;

        let (url, bearer, node) = state.resolve_upstream("auxiliary", "").await;
        assert_eq!(url, main.endpoint_url);
        assert_eq!(node.as_deref(), Some(main.id.as_str()));
        assert_eq!(bearer, main.bearer_token);
    }

    #[tokio::test]
    async fn body_route_ocr_hint_honored_when_ocr_node_active() {
        let state = test_state();
        state.registry.write().await.upsert(
            "ocr",
            RegisterUpstreamRequest {
                endpoint_url: Some("http://127.0.0.1:9999/v1/chat/completions".into()),
                ..Default::default()
            },
        );
        let payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "route": "ocr",
            "messages": [{"role": "user", "content": "parse"}]
        }))
        .unwrap();
        assert_eq!(
            state.inspect_route(&payload, &HeaderMap::new()).await,
            RouteDecision::Ocr
        );
    }

    #[tokio::test]
    async fn main_stream_never_strips_cascade_fallback_and_handles_crlf_eof() {
        let state = test_state();
        let sse = "data: {\"id\":\"1\",\"model\":\"raw\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"literal <CASCADE_FALLBACK> text\"},\"logprobs\":{\"content\":[{\"token\":\"a\",\"logprob\":-5.0},{\"token\":\"b\",\"logprob\":-5.0},{\"token\":\"c\",\"logprob\":-5.0}]}}]}\r\n\r\ndata: {\"id\":\"1\",\"model\":\"raw\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\r\n\r\ndata: [DONE]";
        let app =
            Router::new().route(
                "/v1/chat/completions",
                post(move || async move {
                    ([("content-type", "text/event-stream")], sse).into_response()
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        state.registry.write().await.upsert(
            "main",
            RegisterUpstreamRequest {
                endpoint_url: Some(format!("http://{addr}/v1/chat/completions")),
                ..Default::default()
            },
        );
        let payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let (_hdrs, body) = state
            .route_request_with_fallback(payload, true, "standard", &HeaderMap::new(), "test")
            .await
            .unwrap();
        let bytes = body.collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            text.contains("<CASCADE_FALLBACK>"),
            "main must not strip literal tag: {text}"
        );
        assert!(
            text.contains("\"finish_reason\":\"stop\""),
            "adjacent frame must survive: {text}"
        );
        assert!(
            text.contains("data: [DONE]"),
            "EOF [DONE] must flush: {text}"
        );
    }

    #[tokio::test]
    async fn multi_node_failover_and_anthropic_provider_execution() {
        let state = test_state();
        let dead_hits = Arc::new(AtomicUsize::new(0));
        let dead_hits_c = dead_hits.clone();
        let dead_app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let c = dead_hits_c.clone();
                async move {
                    c.fetch_add(1, AtomicOrdering::SeqCst);
                    StatusCode::INTERNAL_SERVER_ERROR
                }
            }),
        );
        let l_dead = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_dead = l_dead.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l_dead, dead_app).await.unwrap() });

        let ant_app = Router::new().route(
            "/v1/messages",
            post(
                |headers: HeaderMap, Json(body): Json<serde_json::Value>| async move {
                    assert_eq!(
                        headers.get("x-api-key").and_then(|v| v.to_str().ok()),
                        Some("ant-key")
                    );
                    assert_eq!(
                        headers
                            .get("anthropic-version")
                            .and_then(|v| v.to_str().ok()),
                        Some("2023-06-01")
                    );
                    assert!(headers.get("authorization").is_none());
                    assert_eq!(body["system"], "sys");
                    Json(json!({
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "hello from claude"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 5, "output_tokens": 3}
                    }))
                },
            ),
        );
        let l_ant = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_ant = l_ant.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l_ant, ant_app).await.unwrap() });

        {
            let mut reg = state.registry.write().await;
            reg.upsert(
                "main",
                RegisterUpstreamRequest {
                    id: Some("a-dead".into()),
                    endpoint_url: Some(format!("http://{addr_dead}/v1/chat/completions")),
                    ..Default::default()
                },
            );
            reg.upsert(
                "main",
                RegisterUpstreamRequest {
                    id: Some("b-ant".into()),
                    endpoint_url: Some(format!("http://{addr_ant}/v1/messages")),
                    provider: Some("anthropic".into()),
                    bearer_token: Some("ant-key".into()),
                    model: Some("claude-3-5-sonnet".into()),
                    ..Default::default()
                },
            );
        }

        let payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "cascade-hybrid-v1",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"}
            ]
        }))
        .unwrap();
        let (hdrs, body) = state
            .route_request_with_fallback(payload, false, "standard", &HeaderMap::new(), "test")
            .await
            .unwrap();
        assert_eq!(hdrs["x-cascade-node"], "b-ant");
        let bytes = body.collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "hello from claude");
        assert!(dead_hits.load(AtomicOrdering::SeqCst) <= 1);
    }

    #[tokio::test]
    async fn extraction_cb_key_matches_and_ignores_4xx_and_passes_model() {
        let mut cfg = AppConfig::from_env();
        cfg.cb_threshold = 2;
        let state = GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        let seen_models = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_c = seen_models.clone();
        let status_code = Arc::new(AtomicUsize::new(400));
        let sc = status_code.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let seen = seen_c.clone();
                let sc = sc.clone();
                async move {
                    if let Some(m) = body.get("model").and_then(|v| v.as_str()) {
                        seen.lock().unwrap().push(m.to_string());
                    }
                    let code = sc.load(AtomicOrdering::SeqCst) as u16;
                    if code == 200 {
                        Json(json!({
                            "id": "1", "model": "m",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
                        })).into_response()
                    } else {
                        StatusCode::from_u16(code).unwrap().into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url = format!("http://{addr}");

        state
            .register_extraction_backend(ExtractionBackendEntry {
                id: "b1".into(),
                backend_type: ExtractionBackendType::CloudLlm,
                name: "b1".into(),
                url: url.clone(),
                model: Some("cloud-extract-model".into()),
                api_key: None,
                enabled: true,
                priority: 1,
                weight: 1,
                max_cost_per_hour: None,
                last_validated: None,
                healthy: true,
            })
            .await;

        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "client-default",
            "messages": [{"role": "user", "content": "extract"}]
        }))
        .unwrap();

        // 2x 400 errors must NOT trip circuit breaker.
        assert!(state
            .route_extraction(req.clone(), false, &HeaderMap::new())
            .await
            .is_err());
        assert!(state
            .route_extraction(req.clone(), false, &HeaderMap::new())
            .await
            .is_err());
        assert!(!state.circuit_breaker.is_open(&url).await);

        // 2x 500 errors MUST trip circuit breaker using identical base-URL key.
        status_code.store(500, AtomicOrdering::SeqCst);
        assert!(state
            .route_extraction(req.clone(), false, &HeaderMap::new())
            .await
            .is_err());
        assert!(state
            .route_extraction(req.clone(), false, &HeaderMap::new())
            .await
            .is_err());
        assert!(state.circuit_breaker.is_open(&url).await);
        assert!(state.select_extraction_backend().await.is_none());

        // Verify backend.model was forwarded upstream.
        assert!(seen_models
            .lock()
            .unwrap()
            .iter()
            .all(|m| m == "cloud-extract-model"));
    }

    #[tokio::test]
    async fn route_auto_non_stream_small_meters_usage_retargets_and_falls_back_on_transport_error()
    {
        let mut cfg = AppConfig::from_env();
        cfg.main_model_name = "netai-hybrid".into();
        cfg.small_model_name = "netai-aux".into();
        cfg.cascade_model_name = "cascade-hybrid-v1".into();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut state = GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        state.usage = crate::usage::UsageRecorder::with_sender(tx);

        let seen_aux_model = Arc::new(std::sync::Mutex::new(String::new()));
        let sam = seen_aux_model.clone();
        let aux_app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let sam = sam.clone();
                async move {
                    *sam.lock().unwrap() = body["model"].as_str().unwrap_or("").to_string();
                    Json(json!({
                        "id": "s1", "model": "raw-small",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2}
                    }))
                }
            }),
        );
        let l_aux = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_aux = l_aux.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l_aux, aux_app).await.unwrap() });
        state.registry.write().await.upsert(
            "auxiliary",
            RegisterUpstreamRequest {
                id: Some("aux-1".into()),
                endpoint_url: Some(format!("http://{addr_aux}/v1/chat/completions")),
                ..Default::default()
            },
        );

        let payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "netai-hybrid",
            "user": "u1",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let (hdrs, body) = state
            .route_auto(payload.clone(), false, "standard", &HeaderMap::new())
            .await
            .unwrap();
        assert_eq!(hdrs["x-cascade-route"], "auto-small");
        assert_eq!(hdrs["x-cascade-node"], "aux-1");
        assert_eq!(seen_aux_model.lock().unwrap().as_str(), "netai-aux");
        let bytes = body.collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["model"], "cascade-hybrid-v1");
        let ev = rx.recv().await.unwrap();
        assert_eq!(ev.route, "small");
        assert_eq!(ev.prompt_tokens, 5);

        // Now make auxiliary unreachable and register a working main node:
        // auto-small transport failure must fall back to main instead of 502!
        state.registry.write().await.remove_role("auxiliary");
        state.session_cache.invalidate_all();
        let main_app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                Json(json!({
                    "id": "m1", "model": "raw-main",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from large"}, "finish_reason": "stop"}]
                }))
            }),
        );
        let l_main = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_main = l_main.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l_main, main_app).await.unwrap() });
        state.registry.write().await.upsert(
            "main",
            RegisterUpstreamRequest {
                id: Some("main-1".into()),
                endpoint_url: Some(format!("http://{addr_main}/v1/chat/completions")),
                ..Default::default()
            },
        );
        // Point static small_mllm_url at an unused local port for instant ECONNREFUSED.
        let unused = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_port = unused.local_addr().unwrap().port();
        drop(unused);
        let mut cfg2 = state.config.clone();
        cfg2.small_mllm_url = format!("http://127.0.0.1:{dead_port}/v1/chat/completions");
        let state2 = GatewayState::new(
            cfg2,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        state2.registry.write().await.upsert(
            "main",
            RegisterUpstreamRequest {
                id: Some("main-1".into()),
                endpoint_url: Some(format!("http://{addr_main}/v1/chat/completions")),
                ..Default::default()
            },
        );
        let (hdrs2, body2) = state2
            .route_auto(payload, false, "standard", &HeaderMap::new())
            .await
            .unwrap();
        assert_eq!(hdrs2["x-cascade-route"], "auto-large");
        let b2 = body2.collect().await.unwrap().to_bytes();
        let v2: serde_json::Value = serde_json::from_slice(&b2).unwrap();
        assert_eq!(v2["choices"][0]["message"]["content"], "from large");
    }
}

pub async fn build_guard_eval_context(
    state: &crate::state::GatewayState,
) -> crate::guardrails::EvalContext {
    let reg = state.registry.read().await;
    // Prefer an active "auxiliary" node, then "main".
    let node = reg.pick("auxiliary").or_else(|| reg.pick("main"));
    let (endpoint_url, bearer_token) = match node {
        Some(n) => (n.endpoint_url.clone(), n.bearer_token.clone()),
        None => {
            // Fallback: small MLLM URL + llama API key, or large text URL + llama API key.
            let url = if !state.config.small_mllm_url.is_empty() {
                &state.config.small_mllm_url
            } else {
                &state.config.large_text_url
            };
            let token = state.config.llama_api_key.clone();
            (url.to_string(), token)
        }
    };
    crate::guardrails::EvalContext {
        judge_url: Some(endpoint_url),
        judge_bearer: bearer_token,
        judge_model: None,
        master_key: Some((*state.governance.master_key).clone()),
        allow_private_webhooks: false,
        client: reqwest::Client::default(),
    }
}

struct SseGuardState {
    inner: std::pin::Pin<
        Box<dyn futures_util::Stream<Item = Result<axum::body::Bytes, axum::Error>> + Send>,
    >,
    buffer: Vec<u8>,
    pending: VecDeque<Result<axum::body::Bytes, axum::Error>>,
    cloak_ctx: Option<crate::cloaking::CloakContext>,
    content_restorer: Option<crate::cloaking::StreamCloakRestorer>,
    reasoning_restorer: Option<crate::cloaking::StreamCloakRestorer>,
    args_restorers: HashMap<usize, crate::cloaking::StreamCloakRestorer>,
    policy_cfg: crate::guardrails::GuardrailPolicyConfig,
    output_active: bool,
    observe: bool,
    output_accum: String,
    blocked: bool,
    done_sent: bool,
    input_eof: bool,
    last_template: Option<serde_json::Value>,
}

fn sse_bytes(text: String) -> Result<axum::body::Bytes, axum::Error> {
    Ok(axum::body::Bytes::from(text))
}

fn sse_flush_frames(st: &mut SseGuardState) -> Vec<Result<axum::body::Bytes, axum::Error>> {
    let mut out = Vec::new();
    let template = st.last_template.clone();
    let make_frame = |delta: serde_json::Value, template: &Option<serde_json::Value>| {
        let mut frame = template.clone().unwrap_or_else(
            || serde_json::json!({"choices": [{"index": 0, "delta": {}, "finish_reason": null}]}),
        );
        if let Some(choice) = frame
            .get_mut("choices")
            .and_then(|v| v.as_array_mut())
            .and_then(|a| a.first_mut())
        {
            if let Some(obj) = choice.as_object_mut() {
                obj.insert("delta".to_string(), delta);
                obj.insert("finish_reason".to_string(), serde_json::Value::Null);
            }
        }
        sse_bytes(format!("data: {frame}\n\n"))
    };
    let content_flush = st
        .content_restorer
        .as_mut()
        .map(|r| r.flush())
        .unwrap_or_default();
    if !content_flush.is_empty() {
        out.push(make_frame(
            serde_json::json!({"role": "assistant", "content": content_flush}),
            &template,
        ));
    }
    let reasoning_flush = st
        .reasoning_restorer
        .as_mut()
        .map(|r| r.flush())
        .unwrap_or_default();
    if !reasoning_flush.is_empty() {
        out.push(make_frame(
            serde_json::json!({"role": "assistant", "reasoning_content": reasoning_flush}),
            &template,
        ));
    }
    let mut arg_keys: Vec<usize> = st.args_restorers.keys().cloned().collect();
    arg_keys.sort_unstable();
    for idx in arg_keys {
        let flushed = st
            .args_restorers
            .get_mut(&idx)
            .map(|r| r.flush())
            .unwrap_or_default();
        if !flushed.is_empty() {
            out.push(make_frame(
                serde_json::json!({"role": "assistant", "tool_calls": [{"index": idx, "type": "function", "function": {"arguments": flushed}}]}),
                &template,
            ));
        }
    }
    out
}

fn sse_blocked_frames() -> Vec<Result<axum::body::Bytes, axum::Error>> {
    let blocked = serde_json::json!({
        "choices": [{
            "index": 0,
            "delta": {"content": "\n[Response blocked by output guardrail]"},
            "finish_reason": "content_filter"
        }]
    });
    vec![
        sse_bytes(format!("data: {blocked}\n\n")),
        sse_bytes("data: [DONE]\n\n".to_string()),
    ]
}

fn sse_process_frame(st: &mut SseGuardState, frame: &str) {
    if st.done_sent || st.blocked {
        return;
    }
    let trimmed = frame.trim();
    if trimmed.is_empty() {
        return;
    }
    let payload = trimmed
        .strip_prefix("data:")
        .map(str::trim)
        .unwrap_or(trimmed);
    if payload == "[DONE]" {
        let flushed = sse_flush_frames(st);
        st.pending.extend(flushed);
        st.pending
            .push_back(sse_bytes("data: [DONE]\n\n".to_string()));
        st.done_sent = true;
        return;
    }
    let Ok(mut json) = serde_json::from_str::<serde_json::Value>(payload) else {
        return;
    };
    st.last_template = Some(json.clone());
    let mut frame_content = String::new();
    if let Some(choices) = json.get_mut("choices").and_then(|v| v.as_array_mut()) {
        for choice in choices.iter_mut() {
            let Some(choice_obj) = choice.as_object_mut() else {
                continue;
            };
            let Some(delta) = choice_obj.get_mut("delta") else {
                continue;
            };
            let Some(delta_obj) = delta.as_object_mut() else {
                continue;
            };
            if !delta_obj.contains_key("role") {
                delta_obj.insert(
                    "role".to_string(),
                    serde_json::Value::String("assistant".to_string()),
                );
            }
            if let Some(content) = delta_obj
                .get("content")
                .and_then(|v| v.as_str())
                .map(str::to_string)
            {
                let restored = match st.content_restorer.as_mut() {
                    Some(r) => r.push(&content),
                    None => content,
                };
                frame_content.push_str(&restored);
                delta_obj.insert("content".to_string(), serde_json::Value::String(restored));
            }
            if let Some(reasoning) = delta_obj
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .map(str::to_string)
            {
                let restored = match st.reasoning_restorer.as_mut() {
                    Some(r) => r.push(&reasoning),
                    None => reasoning,
                };
                delta_obj.insert(
                    "reasoning_content".to_string(),
                    serde_json::Value::String(restored),
                );
            }
            let tool_payload: Vec<(usize, String)> = delta_obj
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|calls| {
                    calls
                        .iter()
                        .enumerate()
                        .filter_map(|(pos, tc)| {
                            let idx = tc
                                .get("index")
                                .and_then(|v| v.as_u64())
                                .map(|n| n as usize)
                                .unwrap_or(pos);
                            let args = tc
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .and_then(|a| a.as_str())?;
                            Some((idx, args.to_string()))
                        })
                        .collect()
                })
                .unwrap_or_default();
            for (idx, args) in tool_payload {
                if !st.args_restorers.contains_key(&idx) {
                    let r = st
                        .cloak_ctx
                        .as_ref()
                        .map(|c| c.new_stream_restorer())
                        .unwrap_or_default();
                    st.args_restorers.insert(idx, r);
                }
                let restored = match st.args_restorers.get_mut(&idx) {
                    Some(r) if st.cloak_ctx.is_some() => r.push(&args),
                    _ => args,
                };
                if let Some(calls) = delta_obj
                    .get_mut("tool_calls")
                    .and_then(|v| v.as_array_mut())
                {
                    for call in calls.iter_mut() {
                        let call_idx = call
                            .get("index")
                            .and_then(|v| v.as_u64())
                            .map(|n| n as usize);
                        let matches_idx = call_idx.is_none() || call_idx == Some(idx);
                        if matches_idx {
                            if let Some(args_val) = call
                                .get_mut("function")
                                .and_then(|f| f.get_mut("arguments"))
                            {
                                *args_val = serde_json::Value::String(restored.clone());
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    if !frame_content.is_empty() {
        st.output_accum.push_str(&frame_content);
        if st.output_accum.len() > 32 * 1024 {
            let excess = st.output_accum.len() - 32 * 1024;
            let mut cut = excess;
            while cut < st.output_accum.len() && !st.output_accum.is_char_boundary(cut) {
                cut += 1;
            }
            st.output_accum.drain(..cut);
        }
    }
    if st.output_active && !st.output_accum.is_empty() {
        let decision = crate::guardrails::evaluate_text_sync(
            &st.policy_cfg,
            crate::guardrails::RuleStage::Output,
            &st.output_accum,
            &crate::pii::DEFAULT_ALLOWLIST,
            st.observe,
        );
        if decision.blocked {
            st.pending.extend(sse_blocked_frames());
            st.blocked = true;
            st.done_sent = true;
            return;
        }
    }
    st.pending.push_back(sse_bytes(format!("data: {json}\n\n")));
}

fn guard_and_restore_sse_stream(
    body: Body,
    cloak_ctx: Option<crate::cloaking::CloakContext>,
    policy_cfg: crate::guardrails::GuardrailPolicyConfig,
    output_active: bool,
    observe: bool,
) -> Body {
    let (content_restorer, reasoning_restorer) = match &cloak_ctx {
        Some(ctx) => (
            Some(ctx.new_stream_restorer()),
            Some(ctx.new_stream_restorer()),
        ),
        None => (None, None),
    };
    let state = SseGuardState {
        inner: Box::pin(body.into_data_stream()),
        buffer: Vec::new(),
        pending: VecDeque::new(),
        cloak_ctx,
        content_restorer,
        reasoning_restorer,
        args_restorers: HashMap::new(),
        policy_cfg,
        output_active,
        observe,
        output_accum: String::new(),
        blocked: false,
        done_sent: false,
        input_eof: false,
        last_template: None,
    };
    let stream = futures_util::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(item) = st.pending.pop_front() {
                return Some((item, st));
            }
            if st.done_sent {
                return None;
            }
            if st.input_eof {
                if !st.buffer.is_empty() {
                    let frame = String::from_utf8_lossy(&st.buffer).to_string();
                    st.buffer.clear();
                    sse_process_frame(&mut st, &frame);
                    continue;
                }
                let flushed = sse_flush_frames(&mut st);
                st.pending.extend(flushed);
                st.pending
                    .push_back(sse_bytes("data: [DONE]\n\n".to_string()));
                st.done_sent = true;
                continue;
            }
            match futures_util::StreamExt::next(&mut st.inner).await {
                Some(Ok(chunk)) => {
                    st.buffer.extend_from_slice(&chunk);
                    while let Some(frame) = crate::anthropic::pop_sse_frame(&mut st.buffer) {
                        sse_process_frame(&mut st, &frame);
                        if st.done_sent {
                            break;
                        }
                    }
                }
                Some(Err(e)) => return Some((Err(e), st)),
                None => {
                    st.input_eof = true;
                }
            }
        }
    });
    Body::from_stream(stream)
}
#[cfg(test)]
mod p2_core_routing_tests {
    use super::*;
    use crate::cascade_features::MetricsRegistry;
    use crate::db::Db;
    use crate::registry::RegisterUpstreamRequest;
    use axum::{
        http::HeaderMap,
        response::IntoResponse,
        routing::{get, post},
        Json, Router,
    };
    use http_body_util::BodyExt;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn test_state() -> GatewayState {
        let mut cfg = AppConfig::from_env();
        cfg.standalone = true;
        cfg.large_model_multimodal = false;
        cfg.vision_prepass = true;
        cfg.cascade_model_name = "cascade-hybrid-v1".into();
        cfg.cb_threshold = 2;
        cfg.cb_reset_secs = 60;
        GatewayState::new(
            cfg,
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        )
    }

    #[tokio::test]
    async fn fetch_multimodal_returns_none_on_econnrefused_and_some_on_200() {
        let unused = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_port = unused.local_addr().unwrap().port();
        drop(unused);
        assert_eq!(
            fetch_large_model_multimodal_async(&format!("http://127.0.0.1:{dead_port}/cap")).await,
            None
        );

        let app = Router::new()
            .route("/mm", get(|| async { "multimodal" }))
            .route("/txt", get(|| async { "text-only" }))
            .route("/err", get(|| async { StatusCode::SERVICE_UNAVAILABLE }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        assert_eq!(
            fetch_large_model_multimodal_async(&format!("http://{addr}/mm")).await,
            Some(true)
        );
        assert_eq!(
            fetch_large_model_multimodal_async(&format!("http://{addr}/txt")).await,
            Some(false)
        );
        assert_eq!(
            fetch_large_model_multimodal_async(&format!("http://{addr}/err")).await,
            None
        );
    }

    #[tokio::test]
    async fn circuit_breaker_is_bounded_and_supports_half_open_single_probe() {
        let cb = CircuitBreaker {
            entries: Arc::new(tokio::sync::Mutex::new(LruCache::new(
                NonZeroUsize::new(CIRCUIT_BREAKER_MAX_ENTRIES).unwrap(),
            ))),
            threshold: 2,
            reset_duration: Duration::from_millis(40),
        };
        for i in 0..(CIRCUIT_BREAKER_MAX_ENTRIES + 50) {
            cb.record_failure(&format!("http://host-{i}.test")).await;
        }
        assert_eq!(cb.entries.lock().await.len(), CIRCUIT_BREAKER_MAX_ENTRIES);

        let target = "http://probe.test";
        cb.record_failure(target).await;
        assert!(!cb.is_open(target).await);
        cb.record_failure(target).await;
        assert!(cb.is_open(target).await);

        tokio::time::sleep(Duration::from_millis(60)).await;
        // First caller after cooldown gets the single half-open probe; concurrent callers see open.
        assert!(!cb.is_open(target).await);
        assert!(cb.is_open(target).await);

        // Probe failure immediately re-opens.
        cb.record_failure(target).await;
        assert!(cb.is_open(target).await);

        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(!cb.is_open(target).await);
        cb.record_success(target).await;
        assert!(!cb.is_open(target).await);
    }

    #[tokio::test]
    async fn vision_prepass_describes_each_image_independently_and_honors_cb_and_prompt() {
        let state = test_state();
        let aux_calls = Arc::new(AtomicUsize::new(0));
        let aux_calls_c = aux_calls.clone();
        let seen_prompts = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_prompts_c = seen_prompts.clone();

        let aux_app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let calls = aux_calls_c.clone();
                let prompts = seen_prompts_c.clone();
                async move {
                    calls.fetch_add(1, AtomicOrdering::SeqCst);
                    let parts = body["messages"][0]["content"].as_array().unwrap();
                    assert!(parts[0].get("image_url").is_some(), "image must precede text");
                    let prompt_text = parts[1]["text"].as_str().unwrap().to_string();
                    prompts.lock().unwrap().push(prompt_text);
                    let img = parts[0]["image_url"]["url"].as_str().unwrap();
                    let desc = if img.contains("IMG_ONE") {
                        "A detailed description of the first image showing a red bridge across a river at sunset."
                    } else {
                        "A detailed description of the second image showing a blue train arriving at a station platform."
                    };
                    Json(json!({
                        "id": "a1", "model": "aux",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": desc}}]
                    }))
                }
            }),
        );
        let l_aux = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_aux = l_aux.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l_aux, aux_app).await.unwrap() });
        let aux_url = format!("http://{addr_aux}/v1/chat/completions");
        state.registry.write().await.upsert(
            "auxiliary",
            RegisterUpstreamRequest {
                id: Some("aux-v".into()),
                endpoint_url: Some(aux_url.clone()),
                ..Default::default()
            },
        );

        let mut payload: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "cascade-hybrid-v1",
            "messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG_ONE"}}
                ]},
                {"role": "assistant", "content": "Got it."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Compare this with the first picture."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG_TWO"}}
                ]}
            ]
        }))
        .unwrap();

        let descs = state.vision_prepass(&payload).await.unwrap();
        assert_eq!(descs.len(), 2);
        assert_eq!(aux_calls.load(AtomicOrdering::SeqCst), 2);
        assert!(
            seen_prompts
                .lock()
                .unwrap()
                .iter()
                .all(|p| p == GatewayState::VISION_PROMPT_EN),
            "English default VISION_PROMPT must be injected"
        );

        state.replace_media_with_text(&mut payload, &descs, false);
        state.inject_vision_rule(&mut payload, false);

        let msg1_text = match &payload.messages[1].content {
            Some(MessageContent::Parts(p)) => match &p[0] {
                MessageContentPart::Text { text } => text.clone(),
                other => panic!("unexpected part {other:?}"),
            },
            other => panic!("unexpected content {other:?}"),
        };
        let msg3_text = match &payload.messages[3].content {
            Some(MessageContent::Parts(p)) => match &p[1] {
                MessageContentPart::Text { text } => text.clone(),
                other => panic!("unexpected part {other:?}"),
            },
            other => panic!("unexpected content {other:?}"),
        };
        assert!(
            msg1_text.contains("red bridge"),
            "first image must keep its own description: {msg1_text}"
        );
        assert!(
            msg3_text.contains("blue train"),
            "second image must keep its own description: {msg3_text}"
        );
        assert_ne!(msg1_text, msg3_text);

        // Cache key differs by prompt and second pass hits cache with 0 new aux calls.
        assert_ne!(
            GatewayState::vision_cache_key(
                "data:image/png;base64,IMG_ONE",
                GatewayState::VISION_PROMPT_EN
            ),
            GatewayState::vision_cache_key(
                "data:image/png;base64,IMG_ONE",
                GatewayState::VISION_PROMPT_DE
            ),
        );
        let _ = state.vision_prepass(&payload).await;
        assert_eq!(aux_calls.load(AtomicOrdering::SeqCst), 2);

        // Open circuit breaker blocks uncached vision pre-pass calls.
        state.circuit_breaker.record_failure(&aux_url).await;
        state.circuit_breaker.record_failure(&aux_url).await;
        let uncached: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG_THREE"}}]}]
        }))
        .unwrap();
        assert!(state.vision_prepass(&uncached).await.is_none());
    }

    #[tokio::test]
    async fn stream_options_400_retries_once_and_non_stream_tool_calls_rewrite_model() {
        let state = test_state();
        let seen_stream_opts = Arc::new(std::sync::Mutex::new(Vec::<bool>::new()));
        let seen_c = seen_stream_opts.clone();

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let seen = seen_c.clone();
                async move {
                    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                    if is_stream {
                        let has_so = body.get("stream_options").is_some();
                        seen.lock().unwrap().push(has_so);
                        if has_so {
                            return (StatusCode::BAD_REQUEST, "unknown field stream_options").into_response();
                        }
                        return (
                            [("content-type", "text/event-stream")],
                            "data: {\"id\":\"1\",\"model\":\"raw-backend\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n",
                        )
                            .into_response();
                    }
                    Json(json!({
                        "id": "t1",
                        "model": "raw-backend",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]
                            },
                            "finish_reason": "tool_calls"
                        }]
                    }))
                    .into_response()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        state.registry.write().await.upsert(
            "main",
            RegisterUpstreamRequest {
                id: Some("main-so".into()),
                endpoint_url: Some(format!("http://{addr}/v1/chat/completions")),
                ..Default::default()
            },
        );

        let stream_req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "cascade-hybrid-v1",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let (_h, body) = state
            .route_request_with_fallback(stream_req, true, "standard", &HeaderMap::new(), "test")
            .await
            .unwrap();
        let out = String::from_utf8(body.collect().await.unwrap().to_bytes().to_vec()).unwrap();
        assert!(out.contains("\"content\":\"ok\""), "{out}");
        assert_eq!(seen_stream_opts.lock().unwrap().as_slice(), &[true, false]);

        let tool_req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "cascade-hybrid-v1",
            "stream": false,
            "messages": [{"role": "user", "content": "call ping"}]
        }))
        .unwrap();
        let (_h2, body2) = state
            .route_request_with_fallback(tool_req, false, "standard", &HeaderMap::new(), "test")
            .await
            .unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&body2.collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(v["model"], "cascade-hybrid-v1");
        assert_eq!(
            v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "ping"
        );
    }

    #[test]
    fn clamp_max_output_tokens_handles_max_completion_tokens_and_complexity_ignores_four_five() {
        let mut body = json!({
            "model": "m",
            "max_tokens": 9000,
            "max_completion_tokens": 8192
        });
        clamp_max_output_tokens(&mut body, Some(2048));
        assert_eq!(body["max_tokens"], 2048);
        assert_eq!(body["max_completion_tokens"], 2048);

        let mut req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "top_p": 0.85,
            "seed": 7,
            "reasoning_effort": "low",
            "max_completion_tokens": 8192
        }))
        .unwrap();
        clamp_request_max_output_tokens(&mut req, Some(2048));
        assert_eq!(req.extra.get("max_completion_tokens"), Some(&json!(2048)));
        let prepared = prepare_openai_upstream_body(&req, None, None, Some(2048));
        assert_eq!(prepared["max_completion_tokens"], 2048);
        assert_eq!(prepared["top_p"], 0.85);
        assert_eq!(prepared["seed"], 7);
        assert_eq!(prepared["reasoning_effort"], "low");

        let state = GatewayState::new(
            AppConfig::from_env(),
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        );
        let msg: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Give me four or five short examples."}]
        }))
        .unwrap();
        assert_eq!(state.keyword_score(&msg.messages), 0.0);
    }

    #[tokio::test]
    async fn extraction_and_rag_worker_record_latency_ema_for_registry_nodes() {
        let state = test_state();
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "id": "e1", "model": "ext",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
                    }))
                }),
            )
            .route("/rag", post(|| async { Json(json!({"status": "ok"})) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        {
            let mut reg = state.registry.write().await;
            reg.upsert(
                "extraction",
                RegisterUpstreamRequest {
                    id: Some("ext-node".into()),
                    endpoint_url: Some(format!("http://{addr}/v1/chat/completions")),
                    ..Default::default()
                },
            );
            reg.upsert(
                "rag_worker",
                RegisterUpstreamRequest {
                    id: Some("rag-node".into()),
                    endpoint_url: Some(format!("http://{addr}/rag")),
                    ..Default::default()
                },
            );
        }

        let ext_req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "extract"}]
        }))
        .unwrap();
        state
            .route_extraction(ext_req, false, &HeaderMap::new())
            .await
            .unwrap();
        state
            .route_rag_extract(
                Some("application/json"),
                axum::body::Bytes::from_static(b"{}"),
            )
            .await
            .unwrap();

        let reg = state.registry.read().await;
        assert!(reg.get("ext-node").unwrap().latency_ema_ms.is_some());
        assert!(reg.get("rag-node").unwrap().latency_ema_ms.is_some());
    }
}

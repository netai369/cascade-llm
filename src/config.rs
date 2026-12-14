use crate::types::*;
use axum::http::{HeaderMap, HeaderName};

const STRIPPED_PROXY_HEADERS: &[&str] = &[
    "host",
    "content-length",
    "authorization",
    "cookie",
    "x-api-key",
    "x-cascade-admin-key",
];

const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

fn is_hop_by_hop(name: &str, connection_tokens: &[String]) -> bool {
    HOP_BY_HOP_HEADERS.contains(&name) || connection_tokens.iter().any(|t| t == name)
}

fn connection_header_tokens(headers: &HeaderMap) -> Vec<String> {
    headers
        .get_all(axum::http::header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(','))
        .map(|part| part.trim().to_ascii_lowercase())
        .filter(|part| !part.is_empty())
        .collect()
}

/// Copies non-sensitive request headers onto an outbound upstream `RequestBuilder`,
/// stripping gateway credentials (`authorization`, `cookie`, `x-api-key`,
/// `x-cascade-admin-key`), framing headers (`host`, `content-length`), and
/// RFC 9110 hop-by-hop headers (including any named in `Connection`).
pub fn copy_sanitized_proxy_headers(
    headers: &HeaderMap,
    mut req: reqwest::RequestBuilder,
) -> reqwest::RequestBuilder {
    let conn_tokens = connection_header_tokens(headers);
    for (key, value) in headers.iter() {
        let lower = key.as_str();
        if STRIPPED_PROXY_HEADERS.contains(&lower) || is_hop_by_hop(lower, &conn_tokens) {
            continue;
        }
        req = req.header(key.clone(), value.clone());
    }
    req
}

/// Copies upstream response headers to the client response while stripping
/// framing (`content-length`) and hop-by-hop headers.
pub fn copy_sanitized_response_headers(src: &HeaderMap, dst: &mut HeaderMap) {
    let conn_tokens = connection_header_tokens(src);
    for (key, value) in src.iter() {
        let lower = key.as_str();
        if lower == "content-length" || is_hop_by_hop(lower, &conn_tokens) {
            continue;
        }
        if let Ok(name) = HeaderName::from_bytes(key.as_str().as_bytes()) {
            dst.insert(name, value.clone());
        }
    }
}

fn parse_double_quoted_dotenv_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                // Stop at closing quote; ignore trailing `# comment` / whitespace.
                return out;
            }
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            },
            other => out.push(other),
        }
    }
    out
}

fn parse_single_quoted_dotenv_value(s: &str) -> String {
    match s.find('\'') {
        Some(end) => s[..end].to_string(),
        None => s.to_string(),
    }
}

fn strip_unquoted_inline_comment(s: &str) -> String {
    if s.starts_with('#') {
        return String::new();
    }
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'#' && idx > 0 && bytes[idx - 1].is_ascii_whitespace() {
            return s[..idx].trim_end().to_string();
        }
    }
    s.to_string()
}

/// Parses `.env`-style `KEY=VALUE` lines into `(key, value)` pairs.
/// Supports UTF-8 BOM, blank lines, `#` comments, inline `#`/`\t#` comments,
/// optional `export ` prefix, and single/double quotes.
pub fn parse_dotenv(content: &str) -> Vec<(String, String)> {
    let content = content.strip_prefix('\u{FEFF}').unwrap_or(content);
    let mut pairs = Vec::new();
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let line = trimmed
            .strip_prefix("export")
            .filter(|rest| rest.starts_with(char::is_whitespace))
            .map(str::trim_start)
            .unwrap_or(trimmed);
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            continue;
        }
        let val_trimmed = raw_val.trim();
        let value = if let Some(after_open) = val_trimmed.strip_prefix('"') {
            parse_double_quoted_dotenv_value(after_open)
        } else if let Some(after_open) = val_trimmed.strip_prefix('\'') {
            parse_single_quoted_dotenv_value(after_open)
        } else {
            strip_unquoted_inline_comment(val_trimmed)
        };
        pairs.push((key.to_string(), value));
    }
    pairs
}

/// Loads `.env`-format variables from `path` without overwriting existing env vars.
pub fn load_dotenv_path(path: &std::path::Path) -> Option<usize> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut loaded = 0usize;
    for (key, value) in parse_dotenv(&raw) {
        if std::env::var_os(&key).is_none() {
            std::env::set_var(&key, value);
            loaded += 1;
        }
    }
    Some(loaded)
}

/// Loads `.env` (or `CASCADE_ENV_FILE`) into process env without overriding existing env vars.
/// Returns `Some((path, count))` if a file was read.
pub fn load_dotenv() -> Option<(String, usize)> {
    let path = std::env::var("CASCADE_ENV_FILE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| ".env".to_string());
    let count = load_dotenv_path(std::path::Path::new(&path))?;
    Some((path, count))
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub small_mllm_url: String,
    pub large_mllm_url: String,
    pub large_text_url: String,
    pub ocr_server_url: String,
    /// True only when `OCR_URL` was explicitly configured. The default OCR host
    /// is a document service without `/v1/models`, so probing it every reconcile
    /// cycle produced a permanent "Failed to connect" log line.
    pub ocr_discovery_enabled: bool,
    pub docling_url: Option<String>,
    pub main_model_name: String,
    pub small_model_name: String,
    pub ocr_model_name: String,
    /// Unified model identity advertised in /v1/models, /model, x-model-name
    /// header, and streaming chunks. Default: "cascade-hybrid-v1".
    pub cascade_model_name: String,
    /// Capability metadata advertised on model-discovery responses. Built once
    /// from CASCADE_MAIN_CAPABILITIES / CASCADE_AUX_CAPABILITIES /
    /// CASCADE_MODEL_CAPABILITIES so a request does not re-read the environment.
    pub model_capabilities: CapabilityPolicy,
    pub router_threshold: f64,
    pub confidence_threshold: f64,
    pub large_model_multimodal: bool,
    pub route_tools_to_large: bool,
    pub cb_threshold: u32,
    pub cb_reset_secs: u64,
    pub max_concurrent_images: usize,
    pub inference_url: String,
    pub multimodal_capability_url: String,
    pub providers: Vec<ProviderConfig>,
    pub tts_url: String,
    /// Fallback id advertised when the TTS service's /v1/models is unreachable.
    pub tts_model_name: String,
    /// Bearer the TTS service requires, injected on the TTS proxy route.
    ///
    /// ★ The key was ALREADY in the container environment (`POCKET_API_KEY`,
    /// via `env_file: .env`) and nothing read it: `grep POCKET_API_KEY src/`
    /// returned zero hits, and `audio::tts_handler` forwarded only the
    /// CLIENT's headers, so `/v1/audio/speech` answered **401** to every
    /// caller that did not happen to send the key itself. Measured
    /// 2026-10-07. Same defect shape as `CASCADE_HYBRID_AUTO`: a credential
    /// is delivered and no code consumes it.
    ///
    /// STT is unaffected because `netai-stt` does not require a key — that
    /// asymmetry is why one half of the audio proxy worked and hid the other.
    pub tts_api_key: Option<String>,
    pub stt_url: String,
    /// Fallback id advertised when the STT service's /v1/models is unreachable.
    pub stt_model_name: String,
    /// Service key for the static STT fallback (STT_API_KEY); unset = none.
    pub stt_api_key: Option<String>,
    pub embeddings_url: String,
    /// Service keys for the static embeddings / rerank fallback
    /// (EMBEDDINGS_API_KEY / RERANK_API_KEY); unset = no Authorization.
    pub embeddings_api_key: Option<String>,
    pub rerank_url: String,
    pub rerank_api_key: Option<String>,

    // Extraction endpoint
    pub extract_cloud_url: Option<String>,
    pub extract_cloud_model: Option<String>,
    pub extract_cloud_api_key: Option<String>,
    pub extract_fallback_url: String,
    /// Shared secret guarding the upstream-override admin API (CASCADE_ADMIN_KEY).
    pub admin_key: Option<String>,
    /// Standalone mode (CASCADE_STANDALONE): disables NetAI-Stack-only sidecar
    /// defaults (provisioner, stack-health-api, billing) unless explicitly set
    /// and configures standalone admin login + client API key guards.
    pub standalone: bool,
    /// Username accepted for standalone MD5 password login (CASCADE_ADMIN_USER).
    pub admin_user: String,
    /// Optional 32-char lowercase MD5 hex digest for admin console login
    /// (CASCADE_ADMIN_PASSWORD_MD5).
    pub admin_password_md5: Option<String>,
    /// Admin session cookie lifetime in seconds (CASCADE_SESSION_TTL_SECS).
    pub session_ttl_secs: u64,
    /// Listen host (CASCADE_HOST, default 0.0.0.0) and port (CASCADE_PORT / PORT, default 3000).
    pub listen_host: String,
    pub listen_port: u16,
    /// True if `MULTIMODAL_CAPABILITY_URL` was explicitly set in the environment.
    pub multimodal_url_explicit: bool,
    /// Base URL of the stack's GPU provisioner (GPU_PROVISIONER_URL). The
    /// gateway proxies a small allowlist of its read/lifecycle endpoints to it
    /// so the GPU fleet is manageable from the same UI as the routing pool —
    /// these are exactly the endpoints whose effect lands in our registry.
    /// Empty disables the integration (the UI then says so instead of failing).
    pub provisioner_url: Option<String>,
    /// API key the provisioner expects in `X-API-Key`
    /// (GPU_PROVISIONER_API_KEY, falling back to KNOWLEDGE_API_KEY). Kept
    /// server-side on purpose: the browser authenticates to *us* with the admin
    /// key and never sees this.
    pub provisioner_api_key: Option<String>,
    /// Base URL of stack-health-api (STACK_HEALTH_URL, default
    /// http://stack-health-api:8083) for proxying host-privileged OVMS/model
    /// controls into Cascade's Local Engine tab.
    pub stack_health_url: Option<String>,
    /// Proof-of-proxy shared secret (KNOWLEDGE_PROXY_SECRET) forwarded on
    /// server-to-server admin requests to stack-health-api.
    pub proxy_secret: Option<String>,
    /// Optional Pollinations API key (POLLINATIONS_TOKEN) and image base URL
    /// (POLLINATIONS_IMAGE_URL). When a token is set, gen.pollinations.ai/image
    /// is used by default unless overridden.
    pub pollinations_token: Option<String>,
    pub pollinations_image_url: String,
    /// Bearer token sent to local static llama upstreams (LLAMA_API_KEY).
    /// Read once at startup; empty/unset means no header (today's behavior).
    pub llama_api_key: Option<String>,
    /// Stack-wide external API bearer (CASCADE_API_KEY). Only used by the
    /// console's Access page, which shows it masked and reveals it on demand;
    /// the actual /api2 check happens in Caddy. Never routed upstream.
    pub service_api_key: Option<String>,
    /// Canonical public URL for external clients (CASCADE_PUBLIC_URL). Unset
    /// falls back to `https://$DOMAIN`, then to the request's forwarded Host.
    pub public_url: Option<String>,
    /// Billing service origin (BILLING_URL). It owns the per-user `nbk_…`
    /// key store, so the Access page proxies list/create/revoke there.
    pub billing_url: Option<String>,
    /// Hard per-request output cap (CASCADE_MAX_OUTPUT_TOKENS). OVMS rejects
    /// `max_tokens` at or above the graph's `max_tokens_limit` with a 400, and
    /// Anthropic clients (Claude Code) routinely ask for 32k+. Clamping here
    /// keeps the request alive instead of surfacing an engine error.
    pub max_output_tokens: Option<u32>,
    /// Two-stage vision (CASCADE_VISION_PREPASS, default on): when a request
    /// carries an image AND tool definitions, the aux model describes the
    /// image, the description replaces the image part, and the MAIN model
    /// answers with the tools attached. Off = the whole turn goes to the aux.
    pub vision_prepass: bool,
    /// Base the vision pre-pass uses to fetch image file references
    /// (CASCADE_FILE_BASE_URL). LibreChat hands relative paths (/images/…)
    /// and auth-protected public URLs to the gateway; both must be fetched
    /// through the internal, guard-free LibreChat port — through Caddy the
    /// fetch only gets the forward_auth login redirect (measured 2026-11-12:
    /// a public-domain image URL made the aux answer "kein Bild zur
    /// Verfügung gestellt" in 580 ms).
    pub file_base_url: String,
    /// Deterministic routing mode: none|inference|auxiliary|ocr (CASCADE_DEFAULT_ROUTE).
    pub default_route: Option<String>,
    /// Hybrid complexity router: when the default route is auto, a short plain
    /// prompt goes to the auxiliary (fast) model instead of always using main
    /// (CASCADE_HYBRID_AUTO). Off by default.
    pub hybrid_auto: bool,
    /// Max length of the last user message that still counts as a "simple"
    /// prompt (CASCADE_HYBRID_AUX_MAX_CHARS). 0 disables the length gate.
    pub hybrid_aux_max_chars: usize,
    /// Marker matching mode for doc/compression detection: substring|prefix.
    pub marker_mode: String,

    // Media generation endpoints (fallback when no registry node is active)
    pub image_generation_url: String,
    /// Fallback id advertised for image generation (no /v1/models upstream).
    pub image_model_name: String,
    /// How the image route picks a backend. `CASCADE_IMAGE_MODE`:
    ///
    ///   `local`       — only the configured local backend. Nothing leaves the
    ///                   host. No free-tier fallback.
    ///   `local_free`  — local first, Pollinations free tier only if it fails.
    ///                   (default; the owner asked for a fallback that always
    ///                   exists)
    ///   `free`        — Pollinations free tier first, local backend unused.
    ///
    /// ★ This exists because the fallback was previously unconditional and
    /// invisible: an image prompt is USER TEXT, and it went to a third-party
    /// API whenever the local backend hiccuped. Their terms allow processing
    /// outside the EEA under SCCs, so "region = eu" is an EU *contract*, not a
    /// residency guarantee — `local` is the only mode that keeps prompts here.
    /// Set it when a deployment must not talk to anyone.
    pub image_mode: String,
    pub video_generation_url: String,

    // Background health prober
    /// Seconds between health probes of registered upstreams.
    pub health_interval_secs: u64,
    /// Consecutive failed probes before a node is demoted.
    pub health_failure_threshold: u32,
    /// Per-probe timeout in seconds.
    pub health_timeout_secs: u64,
    /// Node selection across a role's pool: round_robin|least_latency
    /// (CASCADE_ROUTING_STRATEGY).
    pub routing_strategy: crate::registry::RoutingStrategy,
    /// Selection across `/v1/extraction` backends: priority|round_robin
    /// (CASCADE_EXTRACTION_STRATEGY). Round-robin uses the local auxiliary
    /// server and GPU-provisioned nodes in parallel.
    pub extraction_strategy: ExtractionStrategy,
    /// Upstream pool seeds from an optional cascade_config.yaml.
    pub upstream_seeds: Vec<crate::registry::UpstreamSeed>,
    /// Standalone local `llama-server` binary override (`CASCADE_LLAMA_SERVER_BIN`).
    pub llama_server_bin: Option<String>,
    /// Extra directories scanned for local `.gguf` files (`CASCADE_MODELS_DIR`).
    pub models_dirs: Vec<String>,
    /// Optional Hugging Face token (`HF_TOKEN`) for gated GGUF models.
    pub hf_token: Option<String>,
    /// Directory storing downloaded `llama-server` releases (`CASCADE_LOCAL_DATA_DIR`).
    pub local_data_dir: String,
    /// Hugging Face Hub base URL (`CASCADE_HF_API_BASE`).
    pub hf_api_base: String,
    /// GitHub release endpoint for `llama.cpp` (`CASCADE_LLAMA_RELEASES_URL`).
    pub llama_releases_url: String,

    // Governance: PII detection and guard policy defaults.
    pub pii_ner_url: Option<String>,
    pub pii_ner_api_key: Option<String>,
    /// Root secret for encrypted governance credentials (`CASCADE_SECRETS_KEY`).
    pub secrets_key: Option<String>,
    pub guard_default_autonomy: Option<String>,
    pub guard_scan_all_turns: bool,
    pub guard_max_chars: usize,
}

fn env_unset_or_empty(name: &str) -> bool {
    std::env::var(name)
        .map(|v| v.trim().is_empty())
        .unwrap_or(true)
}

fn env_port(name: &str) -> Option<u16> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<u16>().ok())
        .filter(|p| *p > 0)
}

fn resolve_gateway_url(url: String, host_gateway: bool) -> String {
    crate::registry::resolve_host_gateway_url(&url, host_gateway)
}

impl AppConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::from_env_base();
        cfg.apply_config_file();
        cfg
    }

    /// Optional `cascade_config.yaml` (path via CASCADE_CONFIG_FILE). Inspired
    /// by LiteLLM's declarative model_list: seeds upstream pools and admin
    /// settings at boot. Env vars always win over file values.
    fn apply_config_file(&mut self) {
        let path = match std::env::var("CASCADE_CONFIG_FILE") {
            Ok(p) if !p.trim().is_empty() => p,
            _ => return,
        };
        let raw = match std::fs::read_to_string(&path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("WARN: CASCADE_CONFIG_FILE '{}' unreadable: {}", path, e);
                return;
            }
        };
        let host_gateway = env_flag("CASCADE_HOST_GATEWAY");
        self.apply_config_yaml(&path, &raw, host_gateway, env_unset_or_empty);
    }

    fn apply_config_yaml<F>(&mut self, path: &str, raw: &str, host_gateway: bool, env_unset: F)
    where
        F: Fn(&str) -> bool,
    {
        #[derive(serde::Deserialize)]
        struct ConfigFile {
            admin_key: Option<String>,
            standalone: Option<bool>,
            admin_user: Option<String>,
            admin_password_md5: Option<String>,
            routing_strategy: Option<String>,
            health: Option<HealthBlock>,
            #[serde(default)]
            upstreams: Vec<crate::registry::UpstreamSeed>,
        }
        #[derive(serde::Deserialize)]
        struct HealthBlock {
            interval_secs: Option<u64>,
            failure_threshold: Option<u32>,
            timeout_secs: Option<u64>,
        }

        let file: ConfigFile = match serde_yaml::from_str(raw) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("WARN: cascade config file '{}' invalid: {}", path, e);
                return;
            }
        };

        if let Some(k) = file.admin_key {
            if !k.is_empty() && env_unset("CASCADE_ADMIN_KEY") {
                self.admin_key = Some(k);
            }
        }
        if let Some(s) = file.standalone {
            if env_unset("CASCADE_STANDALONE") {
                self.standalone = s;
                if s {
                    if env_unset("GPU_PROVISIONER_URL") {
                        self.provisioner_url = None;
                    }
                    if env_unset("STACK_HEALTH_URL") {
                        self.stack_health_url = None;
                    }
                    if env_unset("BILLING_URL") {
                        self.billing_url = None;
                    }
                }
            }
        }
        if let Some(u) = file.admin_user {
            let u = u.trim().to_string();
            if !u.is_empty() && env_unset("CASCADE_ADMIN_USER") {
                self.admin_user = u;
            }
        }
        if let Some(h) = file.admin_password_md5 {
            if env_unset("CASCADE_ADMIN_PASSWORD_MD5") {
                if let Some(norm) = crate::auth::normalize_md5_hex(&h) {
                    self.admin_password_md5 = Some(norm);
                } else if !h.trim().is_empty() {
                    eprintln!("WARN: cascade config file admin_password_md5 invalid (expected 32 hex chars)");
                }
            }
        }
        if env_unset("CASCADE_ROUTING_STRATEGY") {
            if let Some(s) = file
                .routing_strategy
                .as_deref()
                .and_then(crate::registry::RoutingStrategy::parse)
            {
                self.routing_strategy = s;
            }
        }
        if let Some(h) = file.health {
            if let Some(i) = h.interval_secs {
                if env_unset("HEALTH_CHECK_INTERVAL_SECS") {
                    self.health_interval_secs = i.max(5);
                }
            }
            if let Some(t) = h.failure_threshold {
                if env_unset("HEALTH_CHECK_FAILURE_THRESHOLD") {
                    self.health_failure_threshold = t.max(1);
                }
            }
            if let Some(t) = h.timeout_secs {
                if env_unset("HEALTH_CHECK_TIMEOUT_SECS") {
                    self.health_timeout_secs = t.clamp(1, 30);
                }
            }
        }
        let mut seeds = Vec::with_capacity(file.upstreams.len());
        for mut seed in file.upstreams {
            if let Some(role) = crate::registry::canonical_role(&seed.role) {
                if let Some(url) = seed.node.endpoint_url.as_deref() {
                    let trimmed = url.trim();
                    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
                        eprintln!(
                            "WARN: cascade config file '{}' skipping upstream seed with non-http(s) URL '{}'",
                            path, trimmed
                        );
                        continue;
                    }
                    let rewritten =
                        crate::registry::resolve_host_gateway_url(trimmed, host_gateway);
                    seed.node.endpoint_url =
                        Some(crate::registry::normalize_endpoint_url(role, &rewritten));
                }
                seed.node.health_url = seed
                    .node
                    .health_url
                    .as_deref()
                    .map(|u| crate::registry::resolve_host_gateway_url(u.trim(), host_gateway));
            }
            seeds.push(seed);
        }
        self.upstream_seeds = seeds;
        tracing::info!(
            "Loaded cascade config file '{}' ({} upstream seed/s)",
            path,
            self.upstream_seeds.len()
        );
    }

    /// Resolves the upstream seed entries from the config file (empty when the
    /// feature is unused). Consumed by main after GatewayState is built.
    pub fn take_upstream_seeds(&mut self) -> Vec<crate::registry::UpstreamSeed> {
        std::mem::take(&mut self.upstream_seeds)
    }

    fn from_env_base() -> Self {
        let standalone = env_flag("CASCADE_STANDALONE");
        let host_gateway = env_flag("CASCADE_HOST_GATEWAY");
        let multimodal_url_explicit = std::env::var("MULTIMODAL_CAPABILITY_URL")
            .ok()
            .is_some_and(|s| !s.trim().is_empty());
        let admin_password_md5 = match std::env::var("CASCADE_ADMIN_PASSWORD_MD5") {
            Ok(raw) if !raw.trim().is_empty() => {
                let parsed = crate::auth::normalize_md5_hex(&raw);
                if parsed.is_none() {
                    eprintln!("WARN: CASCADE_ADMIN_PASSWORD_MD5 is invalid (expected 32 hex chars) — MD5 login disabled");
                }
                parsed
            }
            _ => None,
        };
        let listen_port = env_port("CASCADE_PORT")
            .or_else(|| env_port("PORT"))
            .unwrap_or(3000);

        Self {
            small_mllm_url: resolve_gateway_url(
                std::env::var("SMALL_MLLM_URL").unwrap_or_else(|_| {
                    "http://auxiliary-server:8080/v1/chat/completions".to_string()
                }),
                host_gateway,
            ),
            large_mllm_url: resolve_gateway_url(
                std::env::var("LARGE_MLLM_URL").unwrap_or_else(|_| {
                    "http://inference-server:8080/v1/chat/completions".to_string()
                }),
                host_gateway,
            ),
            large_text_url: resolve_gateway_url(
                std::env::var("LARGE_TEXT_URL").unwrap_or_else(|_| {
                    "http://inference-server:8080/v1/chat/completions".to_string()
                }),
                host_gateway,
            ),
            ocr_server_url: resolve_gateway_url(
                std::env::var("OCR_URL")
                    .unwrap_or_else(|_| "http://ocr-server:8082/v1/chat/completions".to_string()),
                host_gateway,
            ),
            ocr_discovery_enabled: std::env::var("OCR_URL")
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false),
            docling_url: std::env::var("DOCLING_URL")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .map(|u| resolve_gateway_url(u, host_gateway)),
            main_model_name: std::env::var("MAIN_MODEL_NAME")
                .unwrap_or_else(|_| "Qwythos-9B-v2".to_string()),
            small_model_name: std::env::var("SMALL_MODEL_NAME")
                .unwrap_or_else(|_| "LFM2.5-2.6B".to_string()),
            ocr_model_name: std::env::var("OCR_MODEL_NAME")
                .unwrap_or_else(|_| "PaddleOCR-VL-1.6".to_string()),
            cascade_model_name: std::env::var("CASCADE_MODEL_NAME")
                .unwrap_or_else(|_| "cascade-hybrid-v1".to_string()),
            model_capabilities: CapabilityPolicy::from_env(),
            router_threshold: std::env::var("ROUTER_THRESHOLD")
                .unwrap_or_else(|_| "0.5".to_string())
                .parse::<f64>()
                .unwrap_or(0.5),
            confidence_threshold: std::env::var("CONFIDENCE_THRESHOLD")
                .unwrap_or_else(|_| "0.7".to_string())
                .parse::<f64>()
                .unwrap_or(0.7),
            large_model_multimodal: false,
            route_tools_to_large: std::env::var("ROUTE_TOOLS_TO_LARGE")
                .unwrap_or_else(|_| "true".to_string())
                .eq_ignore_ascii_case("true"),
            cb_threshold: std::env::var("CIRCUIT_BREAKER_THRESHOLD")
                .unwrap_or_else(|_| "5".to_string())
                .parse::<u32>()
                .unwrap_or(5),
            cb_reset_secs: std::env::var("CIRCUIT_BREAKER_RESET_SECS")
                .unwrap_or_else(|_| "60".to_string())
                .parse::<u64>()
                .unwrap_or(60),
            max_concurrent_images: std::env::var("MAX_CONCURRENT_IMAGES")
                .unwrap_or_else(|_| "4".to_string())
                .parse::<usize>()
                .unwrap_or(4),
            inference_url: resolve_gateway_url(
                std::env::var("INFERENCE_URL")
                    .unwrap_or_else(|_| "http://netai-inference:8080".to_string()),
                host_gateway,
            ),
            multimodal_capability_url: resolve_gateway_url(
                std::env::var("MULTIMODAL_CAPABILITY_URL").unwrap_or_else(|_| {
                    "http://inference-server:18081/multimodal-capability".to_string()
                }),
                host_gateway,
            ),
            providers: Vec::new(),
            tts_url: resolve_gateway_url(
                std::env::var("TTS_URL")
                    .unwrap_or_else(|_| "http://speech-tts:8800/v1/audio".to_string()),
                host_gateway,
            ),
            tts_model_name: std::env::var("TTS_MODEL_NAME")
                .unwrap_or_else(|_| "pocket-tts".to_string()),
            tts_api_key: std::env::var("POCKET_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty()),
            stt_url: resolve_gateway_url(
                std::env::var("STT_URL")
                    .unwrap_or_else(|_| "http://speech-stt:5092/v1/audio".to_string()),
                host_gateway,
            ),
            stt_model_name: std::env::var("STT_MODEL_NAME")
                .unwrap_or_else(|_| "parakeet-tdt-0.6b-v3".to_string()),
            stt_api_key: std::env::var("STT_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty()),
            embeddings_url: resolve_gateway_url(
                std::env::var("EMBEDDINGS_URL")
                    .unwrap_or_else(|_| "http://embeddings:8801".to_string()),
                host_gateway,
            ),
            embeddings_api_key: std::env::var("EMBEDDINGS_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty()),
            rerank_url: resolve_gateway_url(
                std::env::var("RERANK_URL")
                    .unwrap_or_else(|_| "http://embeddings:8801".to_string()),
                host_gateway,
            ),
            rerank_api_key: std::env::var("RERANK_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty()),

            extract_cloud_url: std::env::var("EXTRACT_CLOUD_URL")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|u| resolve_gateway_url(u, host_gateway)),
            extract_cloud_model: std::env::var("EXTRACT_CLOUD_MODEL")
                .ok()
                .filter(|s| !s.is_empty()),
            extract_cloud_api_key: std::env::var("EXTRACT_CLOUD_API_KEY")
                .ok()
                .filter(|s| !s.is_empty()),
            extract_fallback_url: resolve_gateway_url(
                std::env::var("EXTRACT_FALLBACK_URL")
                    .unwrap_or_else(|_| "http://auxiliary-server:8080".to_string()),
                host_gateway,
            ),
            admin_key: std::env::var("CASCADE_ADMIN_KEY")
                .ok()
                .filter(|s| !s.is_empty()),
            standalone,
            admin_user: std::env::var("CASCADE_ADMIN_USER")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "admin".to_string()),
            admin_password_md5,
            session_ttl_secs: std::env::var("CASCADE_SESSION_TTL_SECS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .map(|v| v.clamp(60, 2_592_000))
                .unwrap_or(86_400),
            listen_host: std::env::var("CASCADE_HOST")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "0.0.0.0".to_string()),
            listen_port,
            multimodal_url_explicit,
            provisioner_url: std::env::var("GPU_PROVISIONER_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    if standalone {
                        None
                    } else {
                        Some("http://netai-gpu-provisioner:8091".to_string())
                    }
                })
                .map(|u| resolve_gateway_url(u, host_gateway)),
            // `GPU_PROVISIONER_ADMIN_KEY` is required by gpu-provisioner mutating
            // routes; fall back to GPU_PROVISIONER_API_KEY / KNOWLEDGE_API_KEY
            // for read-only deployments. Proxy secret + admin role header are also
            // attached in `provisioner.rs`.
            provisioner_api_key: std::env::var("GPU_PROVISIONER_ADMIN_KEY")
                .ok()
                .filter(|s| !s.is_empty())
                .or_else(|| std::env::var("GPU_PROVISIONER_API_KEY").ok())
                .filter(|s| !s.is_empty())
                .or_else(|| std::env::var("KNOWLEDGE_API_KEY").ok())
                .filter(|s| !s.is_empty()),
            stack_health_url: std::env::var("STACK_HEALTH_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    if standalone {
                        None
                    } else {
                        Some("http://stack-health-api:8083".to_string())
                    }
                })
                .map(|u| resolve_gateway_url(u, host_gateway)),
            proxy_secret: std::env::var("KNOWLEDGE_PROXY_SECRET")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            pollinations_token: std::env::var("POLLINATIONS_TOKEN")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            pollinations_image_url: std::env::var("POLLINATIONS_IMAGE_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    if std::env::var("POLLINATIONS_TOKEN")
                        .ok()
                        .map(|s| !s.trim().is_empty())
                        .unwrap_or(false)
                    {
                        "https://gen.pollinations.ai/image".to_string()
                    } else {
                        "https://image.pollinations.ai".to_string()
                    }
                }),
            llama_api_key: std::env::var("LLAMA_API_KEY")
                .ok()
                .filter(|s| !s.is_empty()),
            service_api_key: std::env::var("CASCADE_API_KEY")
                .ok()
                .filter(|s| !s.is_empty()),
            public_url: std::env::var("CASCADE_PUBLIC_URL")
                .ok()
                .filter(|s| !s.is_empty()),
            billing_url: std::env::var("BILLING_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    if standalone {
                        None
                    } else {
                        Some("http://billing:8099".to_string())
                    }
                })
                .map(|u| resolve_gateway_url(u, host_gateway)),
            max_output_tokens: std::env::var("CASCADE_MAX_OUTPUT_TOKENS")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|v| *v > 0),
            vision_prepass: std::env::var("CASCADE_VISION_PREPASS")
                .unwrap_or_else(|_| "true".to_string())
                .eq_ignore_ascii_case("true"),
            file_base_url: resolve_gateway_url(
                std::env::var("CASCADE_FILE_BASE_URL")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "http://netai-librechat:3080".to_string()),
                host_gateway,
            ),
            default_route: std::env::var("CASCADE_DEFAULT_ROUTE")
                .ok()
                .filter(|s| !s.is_empty()),
            hybrid_auto: std::env::var("CASCADE_HYBRID_AUTO")
                .unwrap_or_else(|_| "false".to_string())
                .eq_ignore_ascii_case("true"),
            hybrid_aux_max_chars: std::env::var("CASCADE_HYBRID_AUX_MAX_CHARS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(600),
            marker_mode: std::env::var("MARKER_MODE").unwrap_or_else(|_| "substring".to_string()),

            image_mode: std::env::var("CASCADE_IMAGE_MODE")
                .ok()
                .map(|m| m.trim().to_lowercase())
                .filter(|m| matches!(m.as_str(), "local" | "local_free" | "free"))
                .unwrap_or_else(|| "local_free".to_string()),
            image_generation_url: resolve_gateway_url(
                std::env::var("IMAGE_GENERATION_URL")
                    .unwrap_or_else(|_| "http://localhost:8080/v1/images/generations".to_string()),
                host_gateway,
            ),
            image_model_name: std::env::var("IMAGE_MODEL_NAME")
                .unwrap_or_else(|_| "z-image-turbo".to_string()),
            video_generation_url: resolve_gateway_url(
                std::env::var("VIDEO_GENERATION_URL")
                    .unwrap_or_else(|_| "http://localhost:8080/v1/video/generations".to_string()),
                host_gateway,
            ),

            health_interval_secs: std::env::var("HEALTH_CHECK_INTERVAL_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|v| *v >= 5)
                .unwrap_or(30),
            health_failure_threshold: std::env::var("HEALTH_CHECK_FAILURE_THRESHOLD")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|v| *v >= 1)
                .unwrap_or(2),
            health_timeout_secs: std::env::var("HEALTH_CHECK_TIMEOUT_SECS")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|v| (1..=30).contains(v))
                .unwrap_or(5),
            routing_strategy: std::env::var("CASCADE_ROUTING_STRATEGY")
                .ok()
                .and_then(|v| crate::registry::RoutingStrategy::parse(&v))
                .unwrap_or_default(),
            extraction_strategy: std::env::var("CASCADE_EXTRACTION_STRATEGY")
                .ok()
                .and_then(|v| ExtractionStrategy::parse(&v))
                .unwrap_or_default(),
            upstream_seeds: Vec::new(),
            llama_server_bin: std::env::var("CASCADE_LLAMA_SERVER_BIN")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            models_dirs: std::env::var_os("CASCADE_MODELS_DIR")
                .map(|v| {
                    std::env::split_paths(&v)
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(|p| p.to_string_lossy().to_string())
                        .collect()
                })
                .unwrap_or_default(),
            hf_token: std::env::var("HF_TOKEN")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            local_data_dir: std::env::var("CASCADE_LOCAL_DATA_DIR")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    if std::path::Path::new("/data").is_dir() {
                        "/data/local-engine".to_string()
                    } else {
                        "./.cascade-local".to_string()
                    }
                }),
            hf_api_base: std::env::var("CASCADE_HF_API_BASE")
                .ok()
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "https://huggingface.co".to_string()),
            llama_releases_url: std::env::var("CASCADE_LLAMA_RELEASES_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest".to_string()
                }),
            pii_ner_url: std::env::var("PII_NER_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(|u| resolve_gateway_url(u, host_gateway)),
            pii_ner_api_key: std::env::var("PII_NER_API_KEY")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            secrets_key: std::env::var("CASCADE_SECRETS_KEY")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            guard_default_autonomy: std::env::var("CASCADE_GUARD_AUTONOMY")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| matches!(s.as_str(), "off" | "permissive" | "balanced" | "tight")),
            guard_scan_all_turns: std::env::var("GUARD_SCAN_ALL_TURNS")
                .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "false" | "0" | "no"))
                .unwrap_or(true),
            guard_max_chars: std::env::var("GUARD_MAX_CHARS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|v| *v > 0)
                .unwrap_or(20_000),
        }
    }

    /// Capability policy resolved at startup (env wins over the defaults).
    pub fn capability_policy(&self) -> CapabilityPolicy {
        self.model_capabilities.clone()
    }

    /// Builds the initial extraction backend entries from env vars.
    /// Called at startup; the local fallback is always registered.
    pub fn build_extraction_backends(&self) -> Vec<ExtractionBackendEntry> {
        let mut backends = Vec::new();

        if let Some(url) = &self.extract_cloud_url {
            backends.push(ExtractionBackendEntry {
                id: "cloud".to_string(),
                backend_type: if self
                    .extract_cloud_model
                    .as_deref()
                    .unwrap_or("")
                    .contains('/')
                    || url.contains("openrouter")
                    || url.contains("googleapis")
                {
                    ExtractionBackendType::CloudLlm
                } else {
                    ExtractionBackendType::CloudGpu
                },
                name: "Cloud extraction backend".to_string(),
                url: url.clone(),
                model: self.extract_cloud_model.clone(),
                api_key: self.extract_cloud_api_key.clone(),
                enabled: true,
                priority: 10,
                weight: 1,
                max_cost_per_hour: None,
                last_validated: None,
                healthy: true,
            });
        }

        backends.push(ExtractionBackendEntry {
            id: "local".to_string(),
            backend_type: ExtractionBackendType::Local,
            name: "Local auxiliary server".to_string(),
            url: self.extract_fallback_url.clone(),
            model: Some(self.small_model_name.clone()),
            api_key: self.llama_api_key.clone(),
            enabled: true,
            priority: 99,
            weight: 1,
            max_cost_per_hour: None,
            last_validated: None,
            healthy: true,
        });

        backends
    }

    pub fn to_settings(&self) -> Settings {
        Settings {
            providers: self.providers.clone(),
            routing: RoutingSettings {
                router_threshold: self.router_threshold,
                confidence_threshold: self.confidence_threshold,
                route_tools_to_large: self.route_tools_to_large,
                default_route: self.default_route.clone(),
                hybrid_auto: Some(self.hybrid_auto),
                hybrid_aux_max_chars: Some(self.hybrid_aux_max_chars),
                marker_mode: self.marker_mode.clone(),
            },
            audio: AudioSettings {
                tts_url: Some(self.tts_url.clone()),
                stt_url: Some(self.stt_url.clone()),
            },
            main_model_name: Some(self.main_model_name.clone()),
            small_model_name: Some(self.small_model_name.clone()),
            small_mllm_url: Some(self.small_mllm_url.clone()),
            large_mllm_url: Some(self.large_mllm_url.clone()),
            large_text_url: Some(self.large_text_url.clone()),
            ocr_server_url: Some(self.ocr_server_url.clone()),
            extract_cloud_url: self.extract_cloud_url.clone(),
            extract_cloud_model: self.extract_cloud_model.clone(),
            extract_fallback_url: Some(self.extract_fallback_url.clone()),
            routing_strategy: Some(self.routing_strategy.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_dotenv_handles_comments_quotes_and_export() {
        let input = r#"
# Full line comment
CASCADE_STANDALONE=true
export CASCADE_ADMIN_USER="admin"
CASCADE_ADMIN_PASSWORD_MD5='21232f297a57a5a743894a0e4a801fc3'
QUOTED_ESC="hello \"world\"\\ok"
TRAILING_COMMENT=value_here # inline comment
EMPTY=
BAD LINE WITHOUT EQUALS
"#;
        let parsed = parse_dotenv(input);
        assert_eq!(
            parsed,
            vec![
                ("CASCADE_STANDALONE".to_string(), "true".to_string()),
                ("CASCADE_ADMIN_USER".to_string(), "admin".to_string()),
                (
                    "CASCADE_ADMIN_PASSWORD_MD5".to_string(),
                    "21232f297a57a5a743894a0e4a801fc3".to_string()
                ),
                ("QUOTED_ESC".to_string(), "hello \"world\"\\ok".to_string()),
                ("TRAILING_COMMENT".to_string(), "value_here".to_string()),
                ("EMPTY".to_string(), "".to_string()),
            ]
        );
    }

    #[test]
    fn parse_dotenv_handles_bom_quoted_comments_tab_comments_and_escaped_backslash_n() {
        let input = "\u{FEFF}FIRST_KEY=first\n\
                     CASCADE_ADMIN_PASSWORD_MD5=\"21232f297a57a5a743894a0e4a801fc3\" # inline comment\n\
                     SINGLE_COMMENT='secret_val'\t# tab comment\n\
                     TAB_UNQUOTED=plain_val\t# tab comment\n\
                     HASH_IN_VAL=abc#123\n\
                     LITERAL_ESC=\"a\\\\nb\"\n\
                     NEWLINE_ESC=\"a\\nb\"\n\
                     COMMENT_ONLY= # empty with comment\n";
        let parsed = parse_dotenv(input);
        assert_eq!(
            parsed,
            vec![
                ("FIRST_KEY".to_string(), "first".to_string()),
                (
                    "CASCADE_ADMIN_PASSWORD_MD5".to_string(),
                    "21232f297a57a5a743894a0e4a801fc3".to_string()
                ),
                ("SINGLE_COMMENT".to_string(), "secret_val".to_string()),
                ("TAB_UNQUOTED".to_string(), "plain_val".to_string()),
                ("HASH_IN_VAL".to_string(), "abc#123".to_string()),
                ("LITERAL_ESC".to_string(), "a\\nb".to_string()),
                ("NEWLINE_ESC".to_string(), "a\nb".to_string()),
                ("COMMENT_ONLY".to_string(), "".to_string()),
            ]
        );
    }

    #[test]
    fn copy_sanitized_proxy_headers_strips_credentials_and_hop_by_hop() {
        use axum::http::HeaderValue;

        let mut headers = HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("gateway.example.com"));
        headers.insert("content-length", HeaderValue::from_static("123"));
        headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer gw-secret"),
        );
        headers.insert(
            "cookie",
            HeaderValue::from_static("cascade_admin_session=tok"),
        );
        headers.insert("x-api-key", HeaderValue::from_static("sk-master"));
        headers.insert(
            "x-cascade-admin-key",
            HeaderValue::from_static("adm-secret"),
        );
        headers.insert(
            "connection",
            HeaderValue::from_static("keep-alive, x-custom-hop"),
        );
        headers.insert("keep-alive", HeaderValue::from_static("timeout=5"));
        headers.insert("proxy-authenticate", HeaderValue::from_static("Basic"));
        headers.insert("proxy-authorization", HeaderValue::from_static("Basic abc"));
        headers.insert("te", HeaderValue::from_static("trailers"));
        headers.insert("trailers", HeaderValue::from_static("X-Checksum"));
        headers.insert("transfer-encoding", HeaderValue::from_static("chunked"));
        headers.insert("upgrade", HeaderValue::from_static("websocket"));
        headers.insert("x-custom-hop", HeaderValue::from_static("drop-me"));
        headers.insert("content-type", HeaderValue::from_static("application/json"));
        headers.insert("x-billing-tenant", HeaderValue::from_static("acme"));

        let client = reqwest::Client::new();
        let req = copy_sanitized_proxy_headers(&headers, client.post("http://127.0.0.1:9999/test"))
            .build()
            .unwrap();
        let out = req.headers();

        for forbidden in [
            "host",
            "content-length",
            "authorization",
            "cookie",
            "x-api-key",
            "x-cascade-admin-key",
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailers",
            "transfer-encoding",
            "upgrade",
            "x-custom-hop",
        ] {
            assert!(
                out.get(forbidden).is_none(),
                "header {forbidden} must be stripped"
            );
        }
        assert_eq!(out.get("content-type").unwrap(), "application/json");
        assert_eq!(out.get("x-billing-tenant").unwrap(), "acme");
    }

    #[test]
    fn yaml_config_respects_env_precedence_and_rewrites_seed_urls() {
        let mut cfg = AppConfig::from_env_base();
        cfg.routing_strategy = crate::registry::RoutingStrategy::LeastLatency;
        cfg.health_interval_secs = 45;
        cfg.health_failure_threshold = 4;
        cfg.health_timeout_secs = 9;

        let yaml = r#"
routing_strategy: round_robin
health:
  interval_secs: 10
  failure_threshold: 1
  timeout_secs: 2
upstreams:
  - role: main
    endpoint_url: http://localhost:11434/v1
    health_url: http://127.0.0.1:11434/health
  - role: main
    endpoint_url: file:///etc/passwd
"#;
        // Pretend CASCADE_ROUTING_STRATEGY and HEALTH_CHECK_* were set in env.
        cfg.apply_config_yaml("test.yaml", yaml, true, |name| {
            !matches!(
                name,
                "CASCADE_ROUTING_STRATEGY"
                    | "HEALTH_CHECK_INTERVAL_SECS"
                    | "HEALTH_CHECK_FAILURE_THRESHOLD"
                    | "HEALTH_CHECK_TIMEOUT_SECS"
            )
        });
        assert_eq!(
            cfg.routing_strategy,
            crate::registry::RoutingStrategy::LeastLatency
        );
        assert_eq!(cfg.health_interval_secs, 45);
        assert_eq!(cfg.health_failure_threshold, 4);
        assert_eq!(cfg.health_timeout_secs, 9);

        let seeds = cfg.take_upstream_seeds();
        assert_eq!(seeds.len(), 1, "invalid non-http(s) seed must be skipped");
        assert_eq!(
            seeds[0].node.endpoint_url.as_deref(),
            Some("http://host.docker.internal:11434/v1/chat/completions")
        );
        assert_eq!(
            seeds[0].node.health_url.as_deref(),
            Some("http://host.docker.internal:11434/health")
        );
    }

    #[test]
    fn empty_cascade_port_falls_back_to_port() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap();
        let prev_cp = std::env::var_os("CASCADE_PORT");
        let prev_p = std::env::var_os("PORT");

        std::env::set_var("CASCADE_PORT", "");
        std::env::set_var("PORT", "4321");
        let cfg = AppConfig::from_env_base();
        assert_eq!(cfg.listen_port, 4321);

        match prev_cp {
            Some(v) => std::env::set_var("CASCADE_PORT", v),
            None => std::env::remove_var("CASCADE_PORT"),
        }
        match prev_p {
            Some(v) => std::env::set_var("PORT", v),
            None => std::env::remove_var("PORT"),
        }
    }
}

use crate::types::*;

/// Parses `.env`-style `KEY=VALUE` lines into `(key, value)` pairs.
/// Supports blank lines, `#` comments, optional `export ` prefix, and single/double quotes.
pub fn parse_dotenv(content: &str) -> Vec<(String, String)> {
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
        if key.is_empty()
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            continue;
        }
        let val_trimmed = raw_val.trim();
        let value = if val_trimmed.len() >= 2
            && val_trimmed.starts_with('"')
            && val_trimmed.ends_with('"')
        {
            let inner = &val_trimmed[1..val_trimmed.len() - 1];
            inner
                .replace("\\n", "\n")
                .replace("\\r", "\r")
                .replace("\\\"", "\"")
                .replace("\\\\", "\\")
        } else if val_trimmed.len() >= 2
            && val_trimmed.starts_with('\'')
            && val_trimmed.ends_with('\'')
        {
            val_trimmed[1..val_trimmed.len() - 1].to_string()
        } else {
            // Strip inline `# comment` only when preceded by whitespace on unquoted values.
            match val_trimmed.find(" #") {
                Some(idx) => val_trimmed[..idx].trim_end().to_string(),
                None => val_trimmed.to_string(),
            }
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
            Ok(p) if !p.is_empty() => p,
            _ => return,
        };
        let raw = match std::fs::read_to_string(&path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("WARN: CASCADE_CONFIG_FILE '{}' unreadable: {}", path, e);
                return;
            }
        };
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

        let file: ConfigFile = match serde_yaml::from_str(&raw) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("WARN: cascade config file '{}' invalid: {}", path, e);
                return;
            }
        };

        if let Some(k) = file.admin_key {
            if !k.is_empty() && std::env::var("CASCADE_ADMIN_KEY").map(|v| v.is_empty()).unwrap_or(true) {
                self.admin_key = Some(k);
            }
        }
        if let Some(s) = file.standalone {
            if std::env::var("CASCADE_STANDALONE").map(|v| v.is_empty()).unwrap_or(true) {
                self.standalone = s;
                if s {
                    if std::env::var("GPU_PROVISIONER_URL").map(|v| v.trim().is_empty()).unwrap_or(true) {
                        self.provisioner_url = None;
                    }
                    if std::env::var("STACK_HEALTH_URL").map(|v| v.trim().is_empty()).unwrap_or(true) {
                        self.stack_health_url = None;
                    }
                    if std::env::var("BILLING_URL").map(|v| v.trim().is_empty()).unwrap_or(true) {
                        self.billing_url = None;
                    }
                }
            }
        }
        if let Some(u) = file.admin_user {
            let u = u.trim().to_string();
            if !u.is_empty() && std::env::var("CASCADE_ADMIN_USER").map(|v| v.trim().is_empty()).unwrap_or(true) {
                self.admin_user = u;
            }
        }
        if let Some(h) = file.admin_password_md5 {
            if std::env::var("CASCADE_ADMIN_PASSWORD_MD5").map(|v| v.trim().is_empty()).unwrap_or(true) {
                if let Some(norm) = crate::auth::normalize_md5_hex(&h) {
                    self.admin_password_md5 = Some(norm);
                } else if !h.trim().is_empty() {
                    eprintln!("WARN: cascade config file admin_password_md5 invalid (expected 32 hex chars)");
                }
            }
        }
        if let Some(s) = file.routing_strategy.as_deref().and_then(crate::registry::RoutingStrategy::parse) {
            self.routing_strategy = s;
        }
        if let Some(h) = file.health {
            if let Some(i) = h.interval_secs {
                self.health_interval_secs = i.max(5);
            }
            if let Some(t) = h.failure_threshold {
                self.health_failure_threshold = t.max(1);
            }
            if let Some(t) = h.timeout_secs {
                self.health_timeout_secs = t.clamp(1, 30);
            }
        }
        self.upstream_seeds = file.upstreams;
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
        let listen_port = std::env::var("CASCADE_PORT")
            .ok()
            .or_else(|| std::env::var("PORT").ok())
            .and_then(|v| v.trim().parse::<u16>().ok())
            .filter(|p| *p > 0)
            .unwrap_or(3000);

        Self {
            small_mllm_url: std::env::var("SMALL_MLLM_URL")
                .unwrap_or_else(|_| "http://auxiliary-server:8080/v1/chat/completions".to_string()),
            large_mllm_url: std::env::var("LARGE_MLLM_URL")
                .unwrap_or_else(|_| "http://inference-server:8080/v1/chat/completions".to_string()),
            large_text_url: std::env::var("LARGE_TEXT_URL")
                .unwrap_or_else(|_| "http://inference-server:8080/v1/chat/completions".to_string()),
            ocr_server_url: std::env::var("OCR_URL")
                .unwrap_or_else(|_| "http://ocr-server:8082/v1/chat/completions".to_string()),
            ocr_discovery_enabled: std::env::var("OCR_URL")
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false),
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
            inference_url: std::env::var("INFERENCE_URL")
                .unwrap_or_else(|_| "http://netai-inference:8080".to_string()),
            multimodal_capability_url: std::env::var("MULTIMODAL_CAPABILITY_URL")
                .unwrap_or_else(|_| "http://inference-server:18081/multimodal-capability".to_string()),
            providers: Vec::new(),
            tts_url: std::env::var("TTS_URL")
                .unwrap_or_else(|_| "http://speech-tts:8800/v1/audio".to_string()),
            tts_model_name: std::env::var("TTS_MODEL_NAME")
                .unwrap_or_else(|_| "pocket-tts".to_string()),
            tts_api_key: std::env::var("POCKET_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty()),
            stt_url: std::env::var("STT_URL")
                .unwrap_or_else(|_| "http://speech-stt:5092/v1/audio".to_string()),
            stt_model_name: std::env::var("STT_MODEL_NAME")
                .unwrap_or_else(|_| "parakeet-tdt-0.6b-v3".to_string()),
            stt_api_key: std::env::var("STT_API_KEY").ok().filter(|k| !k.trim().is_empty()),
            embeddings_url: std::env::var("EMBEDDINGS_URL")
                .unwrap_or_else(|_| "http://embeddings:8801".to_string()),
            embeddings_api_key: std::env::var("EMBEDDINGS_API_KEY").ok().filter(|k| !k.trim().is_empty()),
            rerank_url: std::env::var("RERANK_URL")
                .unwrap_or_else(|_| "http://embeddings:8801".to_string()),
            rerank_api_key: std::env::var("RERANK_API_KEY").ok().filter(|k| !k.trim().is_empty()),

            extract_cloud_url: std::env::var("EXTRACT_CLOUD_URL").ok().filter(|s| !s.is_empty()),
            extract_cloud_model: std::env::var("EXTRACT_CLOUD_MODEL").ok().filter(|s| !s.is_empty()),
            extract_cloud_api_key: std::env::var("EXTRACT_CLOUD_API_KEY").ok().filter(|s| !s.is_empty()),
            extract_fallback_url: std::env::var("EXTRACT_FALLBACK_URL")
                .unwrap_or_else(|_| "http://auxiliary-server:8080".to_string()),
            admin_key: std::env::var("CASCADE_ADMIN_KEY").ok().filter(|s| !s.is_empty()),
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
                }),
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
                }),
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
            llama_api_key: std::env::var("LLAMA_API_KEY").ok().filter(|s| !s.is_empty()),
            service_api_key: std::env::var("CASCADE_API_KEY").ok().filter(|s| !s.is_empty()),
            public_url: std::env::var("CASCADE_PUBLIC_URL").ok().filter(|s| !s.is_empty()),
            billing_url: std::env::var("BILLING_URL")
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    if standalone {
                        None
                    } else {
                        Some("http://billing:8099".to_string())
                    }
                }),
            max_output_tokens: std::env::var("CASCADE_MAX_OUTPUT_TOKENS")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|v| *v > 0),
            vision_prepass: std::env::var("CASCADE_VISION_PREPASS")
                .unwrap_or_else(|_| "true".to_string())
                .eq_ignore_ascii_case("true"),
            file_base_url: std::env::var("CASCADE_FILE_BASE_URL")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "http://netai-librechat:3080".to_string()),
            default_route: std::env::var("CASCADE_DEFAULT_ROUTE").ok().filter(|s| !s.is_empty()),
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
            image_generation_url: std::env::var("IMAGE_GENERATION_URL")
                .unwrap_or_else(|_| "http://localhost:8080/v1/images/generations".to_string()),
            image_model_name: std::env::var("IMAGE_MODEL_NAME")
                .unwrap_or_else(|_| "z-image-turbo".to_string()),
            video_generation_url: std::env::var("VIDEO_GENERATION_URL")
                .unwrap_or_else(|_| "http://localhost:8080/v1/video/generations".to_string()),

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
                backend_type: if self.extract_cloud_model.as_deref().unwrap_or("").contains('/')
                    || url.contains("openrouter") || url.contains("googleapis")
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
}

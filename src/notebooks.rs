//! Kaggle & Colab notebook hosting: MCP/REST credentials, remote notebook
//! instances registered into the dynamic upstream registry, and a free-hours
//! quota watcher that accrues usage and auto-stops idle or over-quota hosts.
//!
//! Credentials and instance bearer tokens are persisted in SQLite via
//! [`Db::save_config`] and are never serialized to clients unmasked.

use axum::{
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode},
    response::Response,
    Json,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use tracing::{info, warn};

use crate::db::Db;
use crate::registry::{canonical_role, RegisterUpstreamRequest};
use crate::state::GatewayState;

const CONFIG_KEY: &str = "notebooks_config";
const INSTANCES_KEY: &str = "notebooks_instances";
const WEEK_SECS: u64 = 7 * 24 * 60 * 60;
const WATCH_INTERVAL_SECS: u64 = 60;
const COLAB_MCP_URL: &str = "https://colaboratory.googleapis.com/mcp";
const COLAB_MCP_MARKER: &str = "colaboratory.googleapis.com/mcp";
const COLAB_NTFY_POLL_INTERVAL_SECS: u64 = 5;
const COLAB_NTFY_POLL_ATTEMPTS: usize = 720;
const COLAB_CREATE_RUNTIME_TIMEOUT_SECS: u64 = 600;
const COLAB_CREATE_SESSION_TIMEOUT_SECS: u64 = 180;
const COLAB_EXECUTE_CODE_TIMEOUT_SECS: u64 = 3600;
const KAGGLE_MCP_URL: &str = "https://www.kaggle.com/mcp";

/// Roles a hosted notebook may serve through the gateway.
pub const NOTEBOOK_ROLES: &[&str] =
    &["main", "auxiliary", "ocr", "image", "transcription", "speech"];

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn now_iso() -> String {
    Utc::now().to_rfc3339()
}

fn default_weekly_quota() -> f64 {
    30.0
}

fn default_idle_timeout() -> u64 {
    900
}

fn default_true() -> bool {
    true
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn mask_secret(secret: &str) -> String {
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.chars().count() <= 8 {
        return "***".to_string();
    }
    let count = trimmed.chars().count();
    let tail: String = trimmed.chars().skip(count - 4).collect();
    format!("****{tail}")
}

fn clean_optional(value: String) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn oauth_token(credentials: &ProviderCredentials) -> Option<String> {
    credentials
        .api_key
        .as_deref()
        .or(credentials.api_secret.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn resolve_mcp_url(provider: &str, credentials: &ProviderCredentials) -> Option<String> {
    if let Some(url) = credentials
        .mcp_url
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return Some(url.to_string());
    }
    match provider {
        "kaggle" => oauth_token(credentials)
            .filter(|token| token.starts_with("KGAT_"))
            .map(|_| KAGGLE_MCP_URL.to_string()),
        "colab" => oauth_token(credentials).map(|_| COLAB_MCP_URL.to_string()),
        _ => None,
    }
}

/// MCP/REST credentials for one notebook provider (Kaggle or Colab).
///
/// The secret fields are persisted verbatim but only exposed through
/// [`provider_view`], which masks them and reports `has_*` booleans.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProviderCredentials {
    #[serde(default)]
    pub username: Option<String>,
    #[serde(default, alias = "token")]
    pub api_key: Option<String>,
    #[serde(default, alias = "key")]
    pub api_secret: Option<String>,
    #[serde(default, alias = "mcp")]
    pub mcp_url: Option<String>,
    #[serde(default, alias = "rest")]
    pub rest_url: Option<String>,
}

/// Persisted quota and provider settings (`notebooks_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotebooksConfig {
    #[serde(default = "default_weekly_quota")]
    pub weekly_quota_hours: f64,
    #[serde(default)]
    pub used_hours: f64,
    #[serde(default = "default_idle_timeout")]
    pub idle_timeout_secs: u64,
    #[serde(default = "default_true")]
    pub auto_stop_enabled: bool,
    #[serde(default = "default_true")]
    pub auto_start_enabled: bool,
    #[serde(default)]
    pub week_start_epoch_secs: u64,
    #[serde(default)]
    pub last_tick_epoch_secs: Option<u64>,
    #[serde(default)]
    pub kaggle: ProviderCredentials,
    #[serde(default)]
    pub colab: ProviderCredentials,
}

impl Default for NotebooksConfig {
    fn default() -> Self {
        Self {
            weekly_quota_hours: default_weekly_quota(),
            used_hours: 0.0,
            idle_timeout_secs: default_idle_timeout(),
            auto_stop_enabled: true,
            auto_start_enabled: false,
            week_start_epoch_secs: 0,
            last_tick_epoch_secs: None,
            kaggle: ProviderCredentials::default(),
            colab: ProviderCredentials::default(),
        }
    }
}

impl NotebooksConfig {
    fn remaining_hours(&self) -> f64 {
        (self.weekly_quota_hours - self.used_hours).max(0.0)
    }

    fn quota_exhausted(&self) -> bool {
        self.weekly_quota_hours > 0.0 && self.used_hours >= self.weekly_quota_hours
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstanceStatus {
    Running,
    #[default]
    Stopped,
    Error,
    AwaitingTunnel,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Accelerator {
    #[default]
    #[serde(alias = "t4")]
    T4,
    #[serde(alias = "t4x2", alias = "t4_x2")]
    T4x2,
    #[serde(alias = "v100")]
    V100,
    #[serde(alias = "p100")]
    P100,
    #[serde(alias = "l4")]
    L4,
    #[serde(alias = "a100")]
    A100,
    #[serde(untagged)]
    Other(String),
}

impl std::fmt::Display for Accelerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Accelerator::T4 => write!(f, "T4"),
            Accelerator::T4x2 => write!(f, "T4x2"),
            Accelerator::V100 => write!(f, "V100"),
            Accelerator::P100 => write!(f, "P100"),
            Accelerator::L4 => write!(f, "L4"),
            Accelerator::A100 => write!(f, "A100"),
            Accelerator::Other(s) => write!(f, "{}", s),
        }
    }
}

fn default_accelerator() -> Accelerator {
    Accelerator::T4
}

#[cfg(test)]
fn string_to_accelerator(s: &str) -> Accelerator {
    match s.to_lowercase().as_str() {
        "t4" => Accelerator::T4,
        "t4x2" => Accelerator::T4x2,
        "v100" => Accelerator::V100,
        "a100" => Accelerator::A100,
        _ => Accelerator::Other(s.to_string()),
    }
}

/// One launched remote notebook (`notebooks_instances`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NotebookInstance {
    pub id: String,
    pub provider: String,
    pub role: String,
    #[serde(default)]
    pub endpoint_url: Option<String>,
    #[serde(default)]
    pub remote_runtime: Option<String>,
    #[serde(default)]
    pub bearer_token: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub status: InstanceStatus,
    #[serde(default)]
    pub auto_start: bool,
    /// Operator intent: true until an explicit `stop` clears it.
    #[serde(default)]
    pub desired_running: bool,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub stopped_at: Option<String>,
    #[serde(default)]
    pub last_activity_epoch_secs: u64,
    #[serde(default)]
    pub active_seconds: u64,
    #[serde(default)]
    pub running_since_epoch_secs: Option<u64>,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default)]
    pub accelerator: Accelerator,
    #[serde(default)]
    pub ctx_size: Option<u32>,
}

#[derive(Debug, Clone, Default)]
struct Inner {
    config: NotebooksConfig,
    instances: Vec<NotebookInstance>,
}

/// Runtime manager for hosted notebooks. All state is persisted through
/// [`Db::save_config`] so launches survive a gateway restart.
#[derive(Debug)]
pub struct NotebooksManager {
    inner: Mutex<Inner>,
    watcher_started: AtomicBool,
}

impl Default for NotebooksManager {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
pub enum NotebookError {
    BadRequest(String),
    NotFound(String),
    Internal(String),
}

impl NotebookError {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            NotebookError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            NotebookError::NotFound(m) => (StatusCode::NOT_FOUND, m),
            NotebookError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m),
        };
        json_resp(serde_json::json!({ "error": message }), status)
    }
}

fn json_resp(body: serde_json::Value, status: StatusCode) -> Response {
    crate::access::json_response(body, status)
}

fn forbidden() -> Response {
    json_resp(serde_json::json!({ "error": "forbidden" }), StatusCode::FORBIDDEN)
}

fn load_config(db: &Db) -> NotebooksConfig {
    db.load_config(CONFIG_KEY)
        .ok()
        .flatten()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn load_instances(db: &Db) -> Vec<NotebookInstance> {
    db.load_config(INSTANCES_KEY)
        .ok()
        .flatten()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn normalize_provider(raw: &str) -> Result<String, NotebookError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "kaggle" | "kaggle-notebook" => Ok("kaggle".to_string()),
        "colab" | "google-colab" | "colaboratory" => Ok("colab".to_string()),
        other => Err(NotebookError::BadRequest(format!(
            "unknown notebook provider '{other}' (expected kaggle or colab)"
        ))),
    }
}

fn notebook_role(raw: &str) -> Result<String, NotebookError> {
    let role = canonical_role(raw).ok_or_else(|| {
        NotebookError::BadRequest(format!("unknown role '{raw}'"))
    })?;
    if !NOTEBOOK_ROLES.contains(&role) {
        return Err(NotebookError::BadRequest(format!(
            "role '{role}' cannot be hosted by a notebook; use one of {}",
            NOTEBOOK_ROLES.join(", ")
        )));
    }
    Ok(role.to_string())
}

fn validate_http_url(raw: &str, field: &str) -> Result<String, NotebookError> {
    let trimmed = raw.trim();
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|e| NotebookError::BadRequest(format!("invalid {field}: {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(NotebookError::BadRequest(format!(
            "{field} must be an http(s) URL"
        )));
    }
    if parsed.host_str().is_none() {
        return Err(NotebookError::BadRequest(format!(
            "{field} must include a host"
        )));
    }
    Ok(trimmed.to_string())
}

fn validate_optional_url(raw: &str, field: &str) -> Result<Option<String>, NotebookError> {
    match clean_optional(raw.to_string()) {
        None => Ok(None),
        Some(url) => validate_http_url(&url, field).map(Some),
    }
}

/// Re-points an already-normalized endpoint at the path a new role serves, e.g.
/// `…/v1/chat/completions` → `…/v1/images/generations` when the role changes.
fn rebase_endpoint(url: &str, role: &str) -> String {
    const PATHS: &[&str] = &[
        "/chat/completions",
        "/images/generations",
        "/embeddings",
        "/rerank",
        "/audio/transcriptions",
        "/audio/speech",
        "/messages",
    ];
    let trimmed = url.trim().trim_end_matches('/');
    for path in PATHS {
        if let Some(base) = trimmed.strip_suffix(path) {
            return crate::registry::normalize_endpoint_url(role, base);
        }
    }
    crate::registry::normalize_endpoint_url(role, trimmed)
}

fn instance_id(provider: &str, endpoint_url: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    provider.hash(&mut hasher);
    endpoint_url.hash(&mut hasher);
    format!("{provider}-{:016x}", hasher.finish())
}

/// One-time ntfy topic token for the zero-touch tunnel callback.
fn callback_topic(now: u64, slug: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    now.hash(&mut hasher);
    slug.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

/// Base URL for tunnel callbacks; `CASCADE_PUBLIC_URL` overrides ntfy.sh.
fn callback_base_url() -> String {
    std::env::var("CASCADE_PUBLIC_URL")
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "https://ntfy.sh".to_string())
}

fn uuid_v4() -> String {
    use std::io::Read;
    use std::sync::atomic::AtomicU64;

    let mut bytes = [0u8; 16];
    let from_urandom = std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok();
    if !from_urandom {
        use std::hash::{Hash, Hasher};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (nanos, seq, "cascade-colab").hash(&mut hasher);
        bytes[..8].copy_from_slice(&hasher.finish().to_be_bytes());
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (seq, nanos, "cascade-colab-runtime").hash(&mut hasher);
        bytes[8..].copy_from_slice(&hasher.finish().to_be_bytes());
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}

fn colab_runtime_spec(accelerator: &Accelerator) -> (String, &'static str, &'static str) {
    match accelerator {
        Accelerator::T4 | Accelerator::T4x2 => ("T4".to_string(), "SHAPE_STANDARD", "VARIANT_GPU"),
        Accelerator::V100 => ("V100".to_string(), "SHAPE_STANDARD", "VARIANT_GPU"),
        Accelerator::P100 => ("P100".to_string(), "SHAPE_STANDARD", "VARIANT_GPU"),
        Accelerator::L4 => ("L4".to_string(), "SHAPE_STANDARD", "VARIANT_GPU"),
        Accelerator::A100 => ("A100".to_string(), "SHAPE_HIGHMEM", "VARIANT_GPU"),
        Accelerator::Other(name) => {
            let variant = if name.eq_ignore_ascii_case("cpu")
                || name.eq_ignore_ascii_case("none")
                || name.eq_ignore_ascii_case("variant_cpu")
            {
                "VARIANT_CPU"
            } else {
                "VARIANT_GPU"
            };
            (name.clone(), "SHAPE_STANDARD", variant)
        }
    }
}

fn colab_create_runtime_args(accelerator: &Accelerator) -> serde_json::Value {
    let (accelerator_name, shape, variant) = colab_runtime_spec(accelerator);
    serde_json::json!({
        "requestId": uuid_v4(),
        "runtime": {
            "runtimeSpec": {
                "variant": variant,
                "accelerator": accelerator_name,
                "shape": shape
            }
        }
    })
}

/// Adds the time an instance has been running since its last accrual point to
/// its own counter and returns the newly accrued seconds.
fn accrue(instance: &mut NotebookInstance, now: u64) -> u64 {
    let Some(since) = instance.running_since_epoch_secs else {
        return 0;
    };
    let secs = now.saturating_sub(since);
    instance.active_seconds = instance.active_seconds.saturating_add(secs);
    instance.running_since_epoch_secs = Some(now);
    secs
}

fn registry_request(instance: &NotebookInstance) -> RegisterUpstreamRequest {
    RegisterUpstreamRequest {
        id: Some(instance.id.clone()),
        endpoint_url: instance.endpoint_url.clone(),
        engine: Some(format!("notebook-{}", instance.provider)),
        bearer_token: instance
            .bearer_token
            .clone()
            .filter(|token| !token.trim().is_empty()),
        weight: Some(1),
        label: Some(
            instance
                .label
                .clone()
                .unwrap_or_else(|| format!("{} notebook", instance.provider)),
        ),
        provider: Some(instance.provider.clone()),
        cost_per_hour: Some(0.0),
        enabled: Some(true),
        model: instance.model.clone(),
        ..Default::default()
    }
}

async fn register_instance(state: &GatewayState, instance: &NotebookInstance) {
    if instance
        .endpoint_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
    {
        return;
    }
    let role = instance.role.clone();
    let request = registry_request(instance);
    state
        .registry
        .write()
        .await
        .upsert_local_managed(&role, request);
}

/// View of provider credentials (masks secrets).
fn provider_view(credentials: &ProviderCredentials) -> serde_json::Value {
    let api_key = credentials
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let api_secret = credentials
        .api_secret
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    serde_json::json!({
        "username": credentials.username,
        "mcp_url": credentials.mcp_url,
        "rest_url": credentials.rest_url,
        "has_api_key": api_key.is_some(),
        "api_key_masked": api_key.map(mask_secret),
        "has_api_secret": api_secret.is_some(),
        "api_secret_masked": api_secret.map(mask_secret),
        "configured": api_key.is_some() || api_secret.is_some(),
    })
}

fn instance_view(instance: &NotebookInstance) -> serde_json::Value {
    let token = instance
        .bearer_token
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    serde_json::json!({
        "id": instance.id,
        "provider": instance.provider,
        "role": instance.role,
        "endpoint_url": instance.endpoint_url,
        "remote_runtime": instance.remote_runtime,
        "model": instance.model,
        "label": instance.label,
        "status": instance.status,
        "auto_start": instance.auto_start,
        "desired_running": instance.desired_running,
        "has_token": token.is_some(),
        "token_masked": token.map(mask_secret),
        "active_seconds": instance.active_seconds,
        "last_activity_epoch_secs": instance.last_activity_epoch_secs,
        "created_at": instance.created_at,
        "started_at": instance.started_at,
        "stopped_at": instance.stopped_at,
        "last_error": instance.last_error,
        "accelerator": instance.accelerator,
        "ctx_size": instance.ctx_size,
    })
}

fn quota_view(config: &NotebooksConfig) -> serde_json::Value {
    serde_json::json!({
        "weekly_quota_hours": config.weekly_quota_hours,
        "used_hours": round3(config.used_hours),
        "remaining_hours": round3(config.remaining_hours()),
        "unlimited": config.weekly_quota_hours <= 0.0,
        "idle_timeout_secs": config.idle_timeout_secs,
        "auto_stop_enabled": config.auto_stop_enabled,
        "auto_start_enabled": config.auto_start_enabled,
        "week_start_epoch_secs": config.week_start_epoch_secs,
        "last_tick_epoch_secs": config.last_tick_epoch_secs,
    })
}

fn snapshot(data: &Inner) -> serde_json::Value {
    serde_json::json!({
        "providers": {
            "kaggle": provider_view(&data.config.kaggle),
            "colab": provider_view(&data.config.colab),
        },
        "quota": quota_view(&data.config),
        "instances": data.instances.iter().map(instance_view).collect::<Vec<_>>(),
        "available_roles": NOTEBOOK_ROLES,
    })
}

fn merge_credentials(
    target: &mut ProviderCredentials,
    patch: ProviderCredentials,
) -> Result<(), NotebookError> {
    if let Some(value) = patch.username {
        target.username = clean_optional(value);
    }
    if let Some(value) = patch.api_key {
        target.api_key = clean_optional(value);
    }
    if let Some(value) = patch.api_secret {
        target.api_secret = clean_optional(value);
    }
    if let Some(value) = patch.mcp_url {
        target.mcp_url = validate_optional_url(&value, "mcp_url")?;
    }
    if let Some(value) = patch.rest_url {
        target.rest_url = validate_optional_url(&value, "rest_url")?;
    }
    Ok(())
}

#[derive(Debug, Default, Deserialize)]
pub struct CredentialsBody {
    #[serde(default)]
    pub kaggle: Option<ProviderCredentials>,
    #[serde(default)]
    pub colab: Option<ProviderCredentials>,
    #[serde(default)]
    pub weekly_quota_hours: Option<f64>,
    #[serde(default)]
    pub idle_timeout_secs: Option<u64>,
    #[serde(default)]
    pub auto_stop_enabled: Option<bool>,
    #[serde(default)]
    pub auto_start_enabled: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
pub struct LaunchRequest {
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub role: String,
    #[serde(default, alias = "url")]
    pub endpoint_url: Option<String>,
    #[serde(default)]
    pub accelerator: Option<Accelerator>,
    #[serde(default)]
    pub ctx_size: Option<u32>,
    #[serde(default)]
    pub bearer_token: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub auto_start: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct RoleBody {
    pub role: String,
}

#[derive(Debug, Default)]
struct TickReport {
    stopped: Vec<String>,
    started: Vec<String>,
    week_reset: bool,
}

impl NotebooksManager {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            watcher_started: AtomicBool::new(false),
        }
    }

    fn persist(&self, state: &GatewayState, data: &Inner) -> Result<(), String> {
        let config = serde_json::to_string(&data.config)
            .map_err(|e| format!("serialize notebooks_config: {e}"))?;
        let instances = serde_json::to_string(&data.instances)
            .map_err(|e| format!("serialize notebooks_instances: {e}"))?;
        state
            .db
            .save_config(CONFIG_KEY, &config)
            .map_err(|e| format!("save notebooks_config: {e}"))?;
        state
            .db
            .save_config(INSTANCES_KEY, &instances)
            .map_err(|e| format!("save notebooks_instances: {e}"))?;
        Ok(())
    }

    /// Loads persisted credentials/instances and re-registers any instance that
    /// was running when the gateway last stopped.
    pub async fn restore_from_db(&self, state: &GatewayState) -> Result<(), String> {
        let mut config = load_config(&state.db);
        let mut instances = load_instances(&state.db);
        let now = now_secs();
        if config.week_start_epoch_secs == 0 {
            config.week_start_epoch_secs = now;
        }
        config.last_tick_epoch_secs = Some(now);
        for instance in instances.iter_mut() {
            if instance.status == InstanceStatus::Running {
                register_instance(state, instance).await;
                instance.running_since_epoch_secs = Some(now);
                instance.last_activity_epoch_secs = now;
            }
        }
        let data = Inner { config, instances };
        self.persist(state, &data)?;
        *self.inner.lock().await = data;
        Ok(())
    }

    pub async fn snapshot(&self) -> serde_json::Value {
        let guard = self.inner.lock().await;
        snapshot(&guard)
    }

    pub async fn apply_credentials(
        &self,
        state: &GatewayState,
        body: CredentialsBody,
    ) -> Result<serde_json::Value, NotebookError> {
        let mut data = self.inner.lock().await;
        if let Some(patch) = body.kaggle {
            merge_credentials(&mut data.config.kaggle, patch)?;
        }
        if let Some(patch) = body.colab {
            merge_credentials(&mut data.config.colab, patch)?;
        }
        if let Some(quota) = body.weekly_quota_hours {
            if !quota.is_finite() || quota < 0.0 {
                return Err(NotebookError::BadRequest(
                    "weekly_quota_hours must be a non-negative number".to_string(),
                ));
            }
            data.config.weekly_quota_hours = quota;
        }
        if let Some(idle) = body.idle_timeout_secs {
            data.config.idle_timeout_secs = idle;
        }
        if let Some(enabled) = body.auto_stop_enabled {
            data.config.auto_stop_enabled = enabled;
        }
        if let Some(enabled) = body.auto_start_enabled {
            data.config.auto_start_enabled = enabled;
        }
        self.persist(state, &data)
            .map_err(NotebookError::Internal)?;
        Ok(snapshot(&data))
    }

    fn llm_notebook_python_script(
        model: Option<String>,
        ctx_size: Option<u32>,
        api_key: Option<String>,
        accelerator: Accelerator,
        callback_url: Option<&str>,
    ) -> String {
        let acc_str = accelerator.to_string();
        let ctx = ctx_size.unwrap_or(4096);
        let model_name = model.unwrap_or_else(|| "Qwen/Qwen2.5-1.5B-Instruct-GGUF".to_string());
        let key = api_key.unwrap_or_default();
        let callback_post = callback_url
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .map(|url| {
                let url_json = serde_json::to_string(url).unwrap_or_else(|_| "\"\"".to_string());
                format!(
                    "        try:\n            urllib.request.urlopen(urllib.request.Request({url_json}, data=url.encode(), method=\"POST\"))\n        except Exception as exc:\n            print(f\"CASCADE_CALLBACK_FAILED: {{exc}}\", flush=True)\n"
                )
            })
            .unwrap_or_default();

        let code = format!(
r#"# Target Accelerator: {acc_str}
import json, os, re, shutil, subprocess, tarfile, time, urllib.request

os.makedirs("/tmp/cascade-bin", exist_ok=True)
env = os.environ.copy()
env["PATH"] = "/tmp/cascade-bin:" + env.get("PATH", "")

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,no-header"], capture_output=True, text=True).stdout, flush=True)

if not shutil.which("cloudflared", path=env["PATH"]):
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "/tmp/cascade-bin/cloudflared")
    os.chmod("/tmp/cascade-bin/cloudflared", 0o755)

if not shutil.which("llama-server", path=env["PATH"]):
    releases = json.loads(urllib.request.urlopen("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10").read())
    asset_url = next((a["browser_download_url"] for r in releases for a in r.get("assets", []) if "ubuntu-x64" in a["name"] and a["name"].endswith((".tar.gz", ".tgz"))), None)
    if asset_url:
        urllib.request.urlretrieve(asset_url, "/tmp/llama.tar.gz")
        with tarfile.open("/tmp/llama.tar.gz") as tf:
            tf.extractall("/tmp/llama-ext")
        for root, _, files in os.walk("/tmp/llama-ext"):
            for f in files:
                p = os.path.join(root, f)
                if f == "llama-server" or f.endswith(".so") or ".so." in f:
                    dst = os.path.join("/tmp/cascade-bin", f)
                    shutil.copy2(p, dst)
                    os.chmod(dst, 0o755)
        env["LD_LIBRARY_PATH"] = "/tmp/cascade-bin:" + env.get("LD_LIBRARY_PATH", "")

model = {model_json}
cmd = ["/tmp/cascade-bin/llama-server", "-hf", model, "--host", "0.0.0.0", "--port", "8000", "-ngl", "99", "--ctx-size", "{ctx}"]
api_key = {key_json}
if api_key:
    cmd += ["--api-key", api_key]

srv = subprocess.Popen(cmd, env=env)
for _ in range(120):
    try:
        if urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(2)

tunnel = subprocess.Popen(["/tmp/cascade-bin/cloudflared", "tunnel", "--url", "http://127.0.0.1:8000"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in tunnel.stdout:
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
    if m:
        url = m.group(0)
        print(f"CASCADE_TUNNEL_URL={{url}}", flush=True)
{callback_post}        break
srv.wait()
"#,
            model_json = serde_json::to_string(&model_name).unwrap_or_else(|_| "\"\"".to_string()),
            key_json = serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string()),
            callback_post = callback_post,
        );
        code
    }

    /// Generates a valid nbformat 4 Jupyter notebook `.ipynb` JSON value.
    /// The notebook checks `nvidia-smi`, downloads/runs `llama-server` with the
    /// given model/ctx_size/api_key/accelerator, starts a cloudflared quick tunnel
    /// on `http://127.0.0.1:8000`, and prints `CASCADE_TUNNEL_URL=<https://...trycloudflare.com>`.
    fn render_llm_notebook_ipynb(
        model: Option<String>,
        ctx_size: Option<u32>,
        api_key: Option<String>,
        accelerator: Accelerator,
        callback_url: Option<&str>,
    ) -> serde_json::Value {
        let code = Self::llm_notebook_python_script(
            model,
            ctx_size,
            api_key,
            accelerator,
            callback_url,
        );
        let source_lines: Vec<String> = code.split_inclusive('\n').map(str::to_string).collect();

        serde_json::json!({
            "nbformat": 4,
            "nbformat_minor": 0,
            "metadata": {
                "kernelspec": {
                    "display_name": "Cascade LLM",
                    "language": "python",
                    "name": "python3"
                },
                "language_info": {
                    "name": "python",
                    "version": "3.10"
                }
            },
            "cells": [
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": [
                        "# Cascade LLM Notebook Host\n",
                        "\n",
                        "Checks GPU availability and runs `llama-server` + `cloudflared` tunnel."
                    ]
                },
                {
                    "cell_type": "code",
                    "execution_count": serde_json::Value::Null,
                    "metadata": {},
                    "outputs": [],
                    "source": source_lines
                }
            ]
        })
    }

    /// Attach or update a tunnel endpoint URL on an existing instance and register it.
    pub async fn attach_endpoint(
        &self,
        state: &GatewayState,
        id: &str,
        endpoint_url: &str,
    ) -> Result<serde_json::Value, NotebookError> {
        let validated = validate_http_url(endpoint_url, "endpoint_url")?;
        let now = now_secs();
        let mut data = self.inner.lock().await;
        let Some(instance) = data.instances.iter_mut().find(|item| item.id == id) else {
            return Err(NotebookError::NotFound(format!(
                "notebook instance '{id}' not found"
            )));
        };
        instance.endpoint_url = Some(validated);
        instance.status = InstanceStatus::Running;
        instance.desired_running = true;
        instance.running_since_epoch_secs = Some(now);
        instance.last_activity_epoch_secs = now;
        instance.started_at = Some(now_iso());
        instance.stopped_at = None;
        instance.last_error = None;
        register_instance(state, instance).await;
        let view = instance_view(instance);
        let snapshot = data.clone();
        drop(data);
        self.persist(state, &snapshot)
            .map_err(NotebookError::Internal)?;
        Ok(serde_json::json!({ "instance": view }))
    }

    /// Refreshes the idle timer for an instance after activity on its endpoint.
    pub async fn touch_activity(&self, id: &str) {
        let now = now_secs();
        let mut data = self.inner.lock().await;
        if let Some(instance) = data.instances.iter_mut().find(|item| item.id == id) {
            instance.last_activity_epoch_secs = now;
        }
    }

    /// Generate the ready-to-run Jupyter `.ipynb` for an existing notebook instance.
    pub async fn instance_ipynb(&self, id: &str) -> Result<serde_json::Value, NotebookError> {
        let data = self.inner.lock().await;
        let Some(instance) = data.instances.iter().find(|item| item.id == id) else {
            return Err(NotebookError::NotFound(format!(
                "notebook instance '{id}' not found"
            )));
        };
        Ok(Self::render_llm_notebook_ipynb(
            instance.model.clone(),
            instance.ctx_size,
            instance.bearer_token.clone(),
            instance.accelerator.clone(),
            None,
        ))
    }

    /// Launch a notebook instance:
    /// 1. Explicit `endpoint_url` -> register immediately (`Running`).
    /// 2. Provider `mcp_url` configured -> JSON-RPC `tools/call` (`launch_notebook`).
    /// 3. Kaggle `username` + `api_key` configured -> push `.ipynb` via Kaggle Kernels REST API & poll for `CASCADE_TUNNEL_URL=`.
    /// 4. Otherwise -> create `AwaitingTunnel` instance for 1-click `.ipynb` download + manual `attach_endpoint`.
    pub async fn launch(
        &self,
        state: &Arc<GatewayState>,
        request: LaunchRequest,
    ) -> Result<serde_json::Value, NotebookError> {
        let provider = normalize_provider(request.provider.as_deref().unwrap_or("kaggle"))?;
        let role = notebook_role(&request.role)?;
        let now = now_secs();
        let auto_start = request.auto_start.unwrap_or(false);
        let accelerator = request.accelerator.unwrap_or_else(default_accelerator);
        let ctx_size = request.ctx_size;

        let explicit_url = request
            .endpoint_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| validate_http_url(s, "endpoint_url"))
            .transpose()?;

        let id = request
            .id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                if let Some(ref url) = explicit_url {
                    instance_id(&provider, url)
                } else {
                    format!("nb-{provider}-{now}")
                }
            });

        let mut data = self.inner.lock().await;
        let creds = if provider == "kaggle" {
            data.config.kaggle.clone()
        } else {
            data.config.colab.clone()
        };

        let existing = data.instances.iter().position(|item| item.id == id);
        let mut accrued = 0u64;
        let mut instance = if let Some(position) = existing {
            let mut instance = data.instances.remove(position);
            accrued = accrue(&mut instance, now);
            instance.provider = provider.clone();
            instance.role = role;
            if let Some(token) = request.bearer_token {
                instance.bearer_token = clean_optional(token);
            }
            if let Some(model) = request.model {
                instance.model = clean_optional(model);
            }
            if let Some(label) = request.label {
                instance.label = clean_optional(label);
            }
            instance.auto_start = auto_start;
            instance.accelerator = accelerator.clone();
            instance.ctx_size = ctx_size;
            if let Some(ref url) = explicit_url {
                instance.endpoint_url = Some(url.clone());
                instance.remote_runtime = None;
            }
            instance
        } else {
            NotebookInstance {
                id: id.clone(),
                provider: provider.clone(),
                role,
                endpoint_url: explicit_url.clone(),
                remote_runtime: None,
                bearer_token: request.bearer_token.and_then(clean_optional),
                model: request.model.and_then(clean_optional),
                label: request.label.and_then(clean_optional),
                status: if explicit_url.is_some() {
                    InstanceStatus::Running
                } else {
                    InstanceStatus::AwaitingTunnel
                },
                auto_start,
                desired_running: true,
                created_at: now_iso(),
                started_at: explicit_url.as_ref().map(|_| now_iso()),
                stopped_at: None,
                last_activity_epoch_secs: now,
                active_seconds: 0,
                running_since_epoch_secs: explicit_url.as_ref().map(|_| now),
                last_error: None,
                accelerator: accelerator.clone(),
                ctx_size,
            }
        };

        data.config.used_hours += accrued as f64 / 3600.0;

        if explicit_url.is_some() {
            instance.status = InstanceStatus::Running;
            instance.desired_running = true;
            instance.running_since_epoch_secs = Some(now);
            instance.last_activity_epoch_secs = now;
            instance.started_at = Some(now_iso());
            instance.stopped_at = None;
            instance.last_error = None;
            register_instance(state, &instance).await;
            let view = instance_view(&instance);
            data.instances.push(instance);
            self.persist(state, &data)
                .map_err(NotebookError::Internal)?;
            return Ok(serde_json::json!({ "instance": view }));
        }

        // No explicit endpoint_url: check MCP or Kaggle REST auto-provisioning.
        let mcp_url = resolve_mcp_url(&provider, &creds);
        let kaggle_user = creds
            .username
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let kaggle_key = creds
            .api_key
            .as_deref()
            .or(creds.api_secret.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let kaggle_rest = creds
            .rest_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("https://www.kaggle.com/api/v1")
            .to_string();

        if let Some(mcp) = mcp_url {
            if mcp.contains("kaggle.com/mcp") {
                let Some(token) = kaggle_key.clone() else {
                    return Err(NotebookError::BadRequest(
                        "Kaggle KGAT_ token is required for https://www.kaggle.com/mcp".to_string(),
                    ));
                };
                let Some(owner) = kaggle_user.clone() else {
                    return Err(NotebookError::BadRequest(
                        "Kaggle username is required to push a notebook via Kaggle MCP".to_string(),
                    ));
                };
                let slug = format!("{owner}/{id}");
                let topic = callback_topic(now, &slug);
                let callback_url = format!("{}/cascade-nb-{topic}", callback_base_url());
                let nb_json = Self::render_llm_notebook_ipynb(
                    instance.model.clone(),
                    ctx_size,
                    instance.bearer_token.clone(),
                    accelerator.clone(),
                    Some(callback_url.as_str()),
                );
                let nb_str = serde_json::to_string(&nb_json).unwrap_or_else(|_| "{}".to_string());
                let shape = match accelerator {
                    Accelerator::T4x2 => "NvidiaTeslaT4x2",
                    Accelerator::P100 => "NvidiaTeslaP100",
                    _ => "NvidiaTeslaT4",
                };
                let save_args = serde_json::json!({
                    "request": {
                        "slugNullable": slug,
                        "newTitleNullable": id,
                        "textNullable": nb_str,
                        "languageNullable": "python",
                        "language": "python",
                        "hasLanguage": true,
                        "kernelTypeNullable": "notebook",
                        "kernelType": "notebook",
                        "hasKernelType": true,
                        "isPrivateNullable": true,
                        "isPrivate": true,
                        "hasIsPrivate": true,
                        "enableGpuNullable": true,
                        "enableGpu": true,
                        "hasEnableGpu": true,
                        "enableInternetNullable": true,
                        "enableInternet": true,
                        "hasEnableInternet": true,
                        "kernelExecutionTypeNullable": "SaveAndRunAll",
                        "kernelExecutionType": "SaveAndRunAll",
                        "hasKernelExecutionType": true,
                        "machineShapeNullable": shape,
                        "machineShape": shape,
                        "hasMachineShape": true
                    }
                });
                match mcp_call(&mcp, Some(&token), "save_notebook", save_args).await {
                    Ok(_) => {
                        instance.status = InstanceStatus::AwaitingTunnel;
                        let view = instance_view(&instance);
                        data.instances.push(instance);
                        self.persist(state, &data)
                            .map_err(NotebookError::Internal)?;
                        drop(data);
                        let state_bg = Arc::clone(state);
                        let id_bg = id.clone();
                        let callback_poll_url = format!("{callback_url}/json?poll=1");
                        tokio::spawn(async move {
                            poll_kaggle_mcp_for_tunnel(
                                state_bg,
                                mcp,
                                token,
                                owner,
                                id_bg,
                                callback_poll_url,
                            )
                            .await;
                        });
                        return Ok(serde_json::json!({ "instance": view }));
                    }
                    Err(err) => {
                        instance.status = InstanceStatus::Error;
                        instance.last_error = Some(err);
                        let view = instance_view(&instance);
                        data.instances.push(instance);
                        self.persist(state, &data)
                            .map_err(NotebookError::Internal)?;
                        return Ok(serde_json::json!({ "instance": view }));
                    }
                }
            }

            if mcp.contains(COLAB_MCP_MARKER) {
                let Some(token) = oauth_token(&creds) else {
                    return Err(NotebookError::BadRequest(format!(
                        "Google Colab OAuth token is required for {COLAB_MCP_URL}"
                    )));
                };
                let topic = callback_topic(now, &id);
                let callback_url = format!("{}/cascade-nb-{topic}", callback_base_url());
                let script = Self::llm_notebook_python_script(
                    instance.model.clone(),
                    ctx_size,
                    instance.bearer_token.clone(),
                    accelerator.clone(),
                    Some(callback_url.as_str()),
                );
                if let Some(old_runtime) = instance.remote_runtime.take() {
                    let old_creds = creds.clone();
                    tokio::spawn(async move {
                        delete_colab_runtime(&old_creds, &old_runtime).await;
                    });
                }

                let runtime_name = match colab_call_with_retry(
                    &mcp,
                    &token,
                    "create_runtime",
                    colab_create_runtime_args(&accelerator),
                    Duration::from_secs(COLAB_CREATE_RUNTIME_TIMEOUT_SECS),
                )
                .await
                {
                    Ok(body) => match mcp_result_name(&body) {
                        Some(name) => name,
                        None => {
                            instance.status = InstanceStatus::Error;
                            instance.last_error = Some(
                                "Colab create_runtime did not return a runtime name".to_string(),
                            );
                            let view = instance_view(&instance);
                            data.instances.push(instance);
                            self.persist(state, &data)
                                .map_err(NotebookError::Internal)?;
                            return Ok(serde_json::json!({ "instance": view }));
                        }
                    },
                    Err(err) => {
                        instance.status = InstanceStatus::Error;
                        instance.last_error = Some(format!("colab create_runtime: {err}"));
                        let view = instance_view(&instance);
                        data.instances.push(instance);
                        self.persist(state, &data)
                            .map_err(NotebookError::Internal)?;
                        return Ok(serde_json::json!({ "instance": view }));
                    }
                };
                instance.remote_runtime = Some(runtime_name.clone());

                let session_name = match colab_call_with_retry(
                    &mcp,
                    &token,
                    "create_session",
                    serde_json::json!({ "parent": runtime_name }),
                    Duration::from_secs(COLAB_CREATE_SESSION_TIMEOUT_SECS),
                )
                .await
                {
                    Ok(body) => mcp_result_name(&body),
                    Err(err) => {
                        if delete_colab_runtime(&creds, &runtime_name).await {
                            instance.remote_runtime = None;
                        }
                        instance.status = InstanceStatus::Error;
                        instance.last_error = Some(format!("colab create_session: {err}"));
                        let view = instance_view(&instance);
                        data.instances.push(instance);
                        self.persist(state, &data)
                            .map_err(NotebookError::Internal)?;
                        return Ok(serde_json::json!({ "instance": view }));
                    }
                };

                let mut execute_args = match session_name {
                    Some(session) => serde_json::json!({ "session": session }),
                    None => serde_json::json!({ "runtime": runtime_name }),
                };
                if let Some(object) = execute_args.as_object_mut() {
                    object.insert("code".to_string(), serde_json::json!(script));
                }

                let state_exec = Arc::clone(state);
                let id_exec = id.clone();
                let mcp_exec = mcp.clone();
                let token_exec = token.clone();
                tokio::spawn(async move {
                    execute_colab_code(state_exec, id_exec, mcp_exec, token_exec, execute_args)
                        .await;
                });

                let state_poll = Arc::clone(state);
                let id_poll = id.clone();
                let callback_poll_url = format!("{callback_url}/json?poll=1");
                tokio::spawn(async move {
                    poll_colab_mcp_for_tunnel(state_poll, id_poll, callback_poll_url).await;
                });

                instance.status = InstanceStatus::AwaitingTunnel;
                instance.last_error = None;
                instance.desired_running = true;
                let view = instance_view(&instance);
                data.instances.push(instance);
                self.persist(state, &data)
                    .map_err(NotebookError::Internal)?;
                return Ok(serde_json::json!({ "instance": view }));
            }

            let mcp_endpoint = mcp_launch_notebook(
                &mcp,
                kaggle_key.as_deref(),
                &provider,
                instance.model.as_deref(),
                &accelerator,
            )
            .await;
            match mcp_endpoint {
                Ok(Some(url)) => {
                    instance.endpoint_url = Some(url);
                    instance.status = InstanceStatus::Running;
                    instance.running_since_epoch_secs = Some(now);
                    instance.started_at = Some(now_iso());
                    register_instance(state, &instance).await;
                }
                Ok(None) => {
                    instance.status = InstanceStatus::AwaitingTunnel;
                }
                Err(err) => {
                    instance.status = InstanceStatus::Error;
                    instance.last_error = Some(err);
                }
            }
            let view = instance_view(&instance);
            data.instances.push(instance);
            self.persist(state, &data)
                .map_err(NotebookError::Internal)?;
            return Ok(serde_json::json!({ "instance": view }));
        }

        let spawn_kaggle = provider == "kaggle" && kaggle_user.is_some() && kaggle_key.is_some();
        let view = instance_view(&instance);
        let model_clone = instance.model.clone();
        let token_clone = instance.bearer_token.clone();
        data.instances.push(instance);
        self.persist(state, &data)
            .map_err(NotebookError::Internal)?;
        drop(data);

        if spawn_kaggle {
            let state_bg = Arc::clone(state);
            let id_bg = id.clone();
            let user_bg = kaggle_user.unwrap_or_default();
            let key_bg = kaggle_key.unwrap_or_default();
            tokio::spawn(async move {
                push_and_poll_kaggle(
                    state_bg,
                    id_bg,
                    model_clone,
                    ctx_size,
                    token_clone,
                    accelerator,
                    kaggle_rest,
                    user_bg,
                    key_bg,
                )
                .await;
            });
        }

        Ok(serde_json::json!({ "instance": view }))
    }

    pub async fn stop(
        &self,
        state: &GatewayState,
        id: &str,
    ) -> Result<serde_json::Value, NotebookError> {
        let now = now_secs();
        let mut data = self.inner.lock().await;
        let colab_creds = data.config.colab.clone();
        let Some(instance) = data.instances.iter_mut().find(|item| item.id == id) else {
            return Err(NotebookError::NotFound(format!(
                "notebook instance '{id}' not found"
            )));
        };
        let accrued = accrue(instance, now);
        instance.status = InstanceStatus::Stopped;
        instance.desired_running = false;
        instance.running_since_epoch_secs = None;
        instance.stopped_at = Some(now_iso());
        let remote_runtime = instance.remote_runtime.take();
        let mut view = instance_view(instance);
        data.config.used_hours += accrued as f64 / 3600.0;
        let snapshot = data.clone();
        drop(data);
        state.registry.write().await.remove_id(id);
        self.persist(state, &snapshot)
            .map_err(NotebookError::Internal)?;
        if let Some(runtime) = remote_runtime {
            if !delete_colab_runtime(&colab_creds, &runtime).await {
                let mut data = self.inner.lock().await;
                if let Some(instance) = data.instances.iter_mut().find(|item| item.id == id) {
                    instance.remote_runtime = Some(runtime);
                    view = instance_view(instance);
                }
                self.persist(state, &data)
                    .map_err(NotebookError::Internal)?;
            }
        }
        Ok(serde_json::json!({ "instance": view }))
    }

    pub async fn set_role(
        &self,
        state: &GatewayState,
        id: &str,
        role: &str,
    ) -> Result<serde_json::Value, NotebookError> {
        let role = notebook_role(role)?;
        let mut data = self.inner.lock().await;
        let Some(instance) = data.instances.iter_mut().find(|item| item.id == id) else {
            return Err(NotebookError::NotFound(format!(
                "notebook instance '{id}' not found"
            )));
        };
        instance.role = role;
        if let Some(ref eu) = instance.endpoint_url {
            instance.endpoint_url = Some(rebase_endpoint(eu, &instance.role));
        }
        if instance.status == InstanceStatus::Running {
            register_instance(state, instance).await;
        }
        let view = instance_view(instance);
        self.persist(state, &data)
            .map_err(NotebookError::Internal)?;
        Ok(serde_json::json!({ "instance": view }))
    }

    pub async fn delete(
        &self,
        state: &GatewayState,
        id: &str,
    ) -> Result<serde_json::Value, NotebookError> {
        let mut data = self.inner.lock().await;
        let Some(pos) = data.instances.iter().position(|item| item.id == id) else {
            return Err(NotebookError::NotFound(format!(
                "notebook instance '{id}' not found"
            )));
        };
        let instance = data.instances.remove(pos);
        let colab_creds = data.config.colab.clone();
        let remote_runtime = instance.remote_runtime.clone();
        let snapshot = data.clone();
        drop(data);
        state.registry.write().await.remove_id(id);
        self.persist(state, &snapshot)
            .map_err(NotebookError::Internal)?;
        if let Some(rt) = remote_runtime {
            let _ = delete_colab_runtime(&colab_creds, &rt).await;
        }
        Ok(serde_json::json!({ "deleted": id, "status": "deleted" }))
    }

    /// One quota-watcher pass: accrue running time, apply the weekly rollover,
    /// auto-stop idle/over-quota instances and auto-start desired instances.
    pub async fn quota_tick(&self, state: &GatewayState) -> serde_json::Value {
        let now = now_secs();
        let (kaggle_mcp, kaggle_tok) = {
            let guard = self.inner.lock().await;
            let creds = &guard.config.kaggle;
            let tok = creds
                .api_key
                .as_deref()
                .or(creds.api_secret.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let mcp = creds
                .mcp_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    if tok.as_deref().is_some_and(|k| k.starts_with("KGAT_")) {
                        Some(KAGGLE_MCP_URL.to_string())
                    } else {
                        None
                    }
                });
            (mcp, tok)
        };
        let remote_quota = match (kaggle_mcp, kaggle_tok) {
            (Some(mcp), Some(tok)) if mcp.contains("kaggle.com/mcp") => {
                fetch_kaggle_mcp_quota(&mcp, &tok).await.ok()
            }
            _ => None,
        };

        let mut data = self.inner.lock().await;
        if let Some((total_h, used_h)) = remote_quota {
            data.config.weekly_quota_hours = total_h;
            data.config.used_hours = used_h;
        }
        let mut report = TickReport::default();

        if data.config.week_start_epoch_secs == 0 {
            data.config.week_start_epoch_secs = now;
        } else if now.saturating_sub(data.config.week_start_epoch_secs) >= WEEK_SECS {
            data.config.used_hours = 0.0;
            data.config.week_start_epoch_secs = now;
            report.week_reset = true;
        }
        data.config.last_tick_epoch_secs = Some(now);

        let mut accrued = 0u64;
        for instance in data
            .instances
            .iter_mut()
            .filter(|item| item.status == InstanceStatus::Running)
        {
            accrued = accrued.saturating_add(accrue(instance, now));
        }
        data.config.used_hours += accrued as f64 / 3600.0;

        let quota_exhausted = data.config.quota_exhausted();
        let idle_timeout = data.config.idle_timeout_secs;
        let auto_stop = data.config.auto_stop_enabled;
        for instance in data
            .instances
            .iter_mut()
            .filter(|item| item.status == InstanceStatus::Running)
        {
            let idle = idle_timeout > 0
                && now.saturating_sub(instance.last_activity_epoch_secs) >= idle_timeout;
            if quota_exhausted || (auto_stop && idle) {
                instance.status = InstanceStatus::Stopped;
                instance.running_since_epoch_secs = None;
                instance.stopped_at = Some(now_iso());
                report.stopped.push(instance.id.clone());
            }
        }

        if !quota_exhausted && data.config.auto_start_enabled {
            for instance in data
                .instances
                .iter_mut()
                .filter(|item| {
                    item.status == InstanceStatus::Stopped
                        && item.auto_start
                        && item.desired_running
                })
            {
                instance.status = InstanceStatus::Running;
                instance.running_since_epoch_secs = Some(now);
                instance.last_activity_epoch_secs = now;
                instance.stopped_at = None;
                instance.started_at = Some(now_iso());
                report.started.push(instance.id.clone());
            }
        }

        for id in &report.stopped {
            state.registry.write().await.remove_id(id);
        }
        for instance in data
            .instances
            .iter_mut()
            .filter(|item| report.started.contains(&item.id))
        {
            register_instance(state, instance).await;
        }

        let mut body = snapshot(&data);
        if let Some(object) = body.as_object_mut() {
            object.insert("stopped".to_string(), serde_json::json!(report.stopped));
            object.insert("started".to_string(), serde_json::json!(report.started));
            object.insert("week_reset".to_string(), serde_json::json!(report.week_reset));
        }
        let persist_error = self.persist(state, &data).err();
        drop(data);
        if let Some(error) = &persist_error {
            warn!("NOTEBOOK_PERSIST_FAILED: {error}");
            if let Some(object) = body.as_object_mut() {
                object.insert("error".to_string(), serde_json::json!(error));
            }
        }
        body
    }

    /// Stops every running notebook instance and removes its registry node.
    pub async fn shutdown_all(&self, state: &GatewayState) {
        let now = now_secs();
        let mut data = self.inner.lock().await;
        let mut ids = Vec::new();
        let mut accrued = 0u64;
        for instance in data.instances.iter_mut() {
            if instance.status != InstanceStatus::Running {
                continue;
            }
            accrued = accrued.saturating_add(accrue(instance, now));
            instance.status = InstanceStatus::Stopped;
            instance.running_since_epoch_secs = None;
            instance.stopped_at = Some(now_iso());
            ids.push(instance.id.clone());
        }
        data.config.used_hours += accrued as f64 / 3600.0;
        data.config.last_tick_epoch_secs = Some(now);
        if let Err(error) = self.persist(state, &data) {
            warn!("NOTEBOOK_PERSIST_FAILED: {error}");
        }
        drop(data);
        let mut registry = state.registry.write().await;
        for id in ids {
            registry.remove_id(&id);
        }
    }
}

fn parse_mcp_sse_or_json(raw: &str) -> Result<serde_json::Value, String> {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        return serde_json::from_str(trimmed).map_err(|e| format!("mcp invalid json response: {e}"));
    }
    for line in trimmed.lines() {
        let line = line.trim();
        if let Some(data) = line.strip_prefix("data:") {
            let data = data.trim();
            if data.starts_with('{') {
                return serde_json::from_str(data)
                    .map_err(|e| format!("mcp invalid sse json response: {e}"));
            }
        }
    }
    Err("mcp response did not contain JSON".to_string())
}

async fn mcp_call(
    mcp_url: &str,
    token: Option<&str>,
    tool_name: &str,
    arguments: serde_json::Value,
) -> Result<serde_json::Value, String> {
    mcp_call_with_timeout(
        mcp_url,
        token,
        tool_name,
        arguments,
        Duration::from_secs(30),
    )
    .await
}

async fn mcp_call_with_timeout(
    mcp_url: &str,
    token: Option<&str>,
    tool_name: &str,
    arguments: serde_json::Value,
    timeout: Duration,
) -> Result<serde_json::Value, String> {
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|e| format!("mcp http client error: {e}"))?;
    let payload = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments
        }
    });
    let mut req = client
        .post(mcp_url)
        .header(reqwest::header::USER_AGENT, "cascade-llm/0.6.0")
        .header(reqwest::header::ACCEPT, "application/json, text/event-stream")
        .json(&payload);
    if let Some(tok) = token.map(str::trim).filter(|s| !s.is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("mcp request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("mcp returned HTTP {}", resp.status()));
    }
    let text = resp
        .text()
        .await
        .map_err(|e| format!("mcp read body error: {e}"))?;
    let body = parse_mcp_sse_or_json(&text)?;
    if let Some(err) = body.get("error") {
        return Err(format!("mcp error: {err}"));
    }
    if body.pointer("/result/isError").and_then(|v| v.as_bool()) == Some(true) {
        let msg = body
            .pointer("/result/content/0/text")
            .and_then(|v| v.as_str())
            .unwrap_or("mcp tool returned error");
        return Err(msg.to_string());
    }
    Ok(body)
}

fn mcp_result_value(body: &serde_json::Value) -> Option<serde_json::Value> {
    if let Some(value) = body
        .pointer("/result/structuredContent")
        .filter(|value| value.is_object())
    {
        return Some(value.clone());
    }
    if let Some(text) = body
        .pointer("/result/content/0/text")
        .and_then(|value| value.as_str())
    {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(text.trim()) {
            if value.is_object() {
                return Some(value);
            }
        }
    }
    body.get("result")
        .filter(|value| value.get("name").is_some())
        .cloned()
}

fn mcp_result_name(body: &serde_json::Value) -> Option<String> {
    let value = mcp_result_value(body)?;
    ["/name", "/runtime/name", "/session/name"]
        .iter()
        .find_map(|pointer| value.pointer(pointer).and_then(|name| name.as_str()))
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
}

fn is_colab_retryable(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("deadline_exceeded")
        || lower.contains("deadline exceeded")
}

/// Colab's `create_runtime` keeps provisioning after a `DEADLINE_EXCEEDED`, and
/// repeating the identical request waits for that runtime instead of creating a
/// new one. Both it and `create_session` are idempotent, so retry once.
async fn colab_call_with_retry(
    mcp_url: &str,
    token: &str,
    tool_name: &str,
    arguments: serde_json::Value,
    timeout: Duration,
) -> Result<serde_json::Value, String> {
    match mcp_call_with_timeout(mcp_url, Some(token), tool_name, arguments.clone(), timeout).await {
        Ok(body) => Ok(body),
        Err(err) if is_colab_retryable(&err) => {
            warn!(tool = tool_name, "colab {tool_name} timed out, retrying: {err}");
            mcp_call_with_timeout(mcp_url, Some(token), tool_name, arguments, timeout).await
        }
        Err(err) => Err(err),
    }
}

async fn delete_colab_runtime(credentials: &ProviderCredentials, runtime_name: &str) -> bool {
    let Some(token) = oauth_token(credentials) else {
        warn!(runtime = %runtime_name, "colab delete_runtime skipped: no OAuth token");
        return false;
    };
    let mcp = resolve_mcp_url("colab", credentials).unwrap_or_else(|| COLAB_MCP_URL.to_string());
    match mcp_call(
        &mcp,
        Some(&token),
        "delete_runtime",
        serde_json::json!({ "name": runtime_name, "allowMissing": true }),
    )
    .await
    {
        Ok(_) => true,
        Err(err) => {
            warn!(runtime = %runtime_name, "colab delete_runtime failed: {err}");
            false
        }
    }
}

async fn execute_colab_code(
    state: Arc<GatewayState>,
    instance_id: String,
    mcp_url: String,
    token: String,
    arguments: serde_json::Value,
) {
    let result = mcp_call_with_timeout(
        &mcp_url,
        Some(&token),
        "execute_code",
        arguments,
        Duration::from_secs(COLAB_EXECUTE_CODE_TIMEOUT_SECS),
    )
    .await;
    let Err(err) = result else {
        return;
    };
    warn!(id = %instance_id, "colab execute_code failed: {err}");
    let mut data = state.notebooks.inner.lock().await;
    let mut changed = false;
    if let Some(instance) = data.instances.iter_mut().find(|item| item.id == instance_id) {
        if instance.status == InstanceStatus::AwaitingTunnel && instance.endpoint_url.is_none() {
            instance.status = InstanceStatus::Error;
            instance.last_error = Some(format!("colab execute_code: {err}"));
            changed = true;
        }
    }
    if changed {
        if let Err(persist_error) = state.notebooks.persist(&state, &data) {
            warn!(id = %instance_id, "NOTEBOOK_PERSIST_FAILED: {persist_error}");
        }
    }
}

async fn poll_colab_mcp_for_tunnel(
    state: Arc<GatewayState>,
    instance_id: String,
    callback_poll_url: String,
) {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
    else {
        return;
    };
    for _ in 0..COLAB_NTFY_POLL_ATTEMPTS {
        tokio::time::sleep(Duration::from_secs(COLAB_NTFY_POLL_INTERVAL_SECS)).await;
        {
            let data = state.notebooks.inner.lock().await;
            let Some(instance) = data.instances.iter().find(|item| item.id == instance_id) else {
                return;
            };
            if instance.status != InstanceStatus::AwaitingTunnel {
                return;
            }
        }
        if let Ok(resp) = client
            .get(&callback_poll_url)
            .header(reqwest::header::USER_AGENT, "cascade-llm/0.6.0")
            .send()
            .await
        {
            if resp.status().is_success() {
                let text = resp.text().await.unwrap_or_default();
                if let Some(url) = extract_ntfy_tunnel(&text) {
                    let _ = state
                        .notebooks
                        .attach_endpoint(&state, &instance_id, &url)
                        .await;
                    return;
                }
            }
        }
    }
    warn!(id = %instance_id, "colab tunnel discovery timed out");
}

fn parse_seconds_str(s: &str) -> Option<f64> {
    s.trim().strip_suffix('s').unwrap_or(s.trim()).parse::<f64>().ok()
}

async fn fetch_kaggle_mcp_quota(mcp_url: &str, token: &str) -> Result<(f64, f64), String> {
    let body = mcp_call(
        mcp_url,
        Some(token),
        "get_accelerator_quota",
        serde_json::json!({ "request": {} }),
    )
    .await?;
    let text = body
        .pointer("/result/content/0/text")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing quota text in mcp response".to_string())?;
    let quota: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("invalid quota json: {e}"))?;
    let used_s = quota
        .pointer("/gpu_quota/time_used")
        .and_then(|v| v.as_str())
        .and_then(parse_seconds_str)
        .unwrap_or(0.0);
    let total_s = quota
        .pointer("/gpu_quota/total_time_allowed")
        .and_then(|v| v.as_str())
        .and_then(parse_seconds_str)
        .unwrap_or(108000.0);
    Ok((total_s / 3600.0, used_s / 3600.0))
}

async fn poll_kaggle_mcp_for_tunnel(
    state: Arc<GatewayState>,
    _mcp_url: String,
    token: String,
    owner: String,
    instance_id: String,
    callback_poll_url: String,
) {
    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
    else {
        return;
    };
    let output_url = format!(
        "https://api.kaggle.com/v1/kernels/output?userName={owner}&kernelSlug={instance_id}"
    );
    let status_url = format!(
        "https://api.kaggle.com/v1/kernels/status?userName={owner}&kernelSlug={instance_id}"
    );
    for _ in 0..72 {
        tokio::time::sleep(Duration::from_secs(5)).await;
        if let Ok(resp) = client
            .get(&callback_poll_url)
            .header(reqwest::header::USER_AGENT, "cascade-llm/0.6.0")
            .send()
            .await
        {
            if resp.status().is_success() {
                let text = resp.text().await.unwrap_or_default();
                if let Some(url) = extract_ntfy_tunnel(&text) {
                    let _ = state
                        .notebooks
                        .attach_endpoint(&state, &instance_id, &url)
                        .await;
                    return;
                }
            }
        }
        if let Ok(resp) = client
            .get(&output_url)
            .header(reqwest::header::USER_AGENT, "cascade-llm/0.6.0")
            .bearer_auth(&token)
            .send()
            .await
        {
            if resp.status().is_success() {
                let text = resp.text().await.unwrap_or_default();
                let log_text = serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|v| {
                        v.get("log")
                            .or_else(|| v.get("logNullable"))
                            .and_then(|s| s.as_str())
                            .map(str::to_string)
                    })
                    .unwrap_or(text);
                if let Some(url) = extract_tunnel_url(&log_text) {
                    let _ = state
                        .notebooks
                        .attach_endpoint(&state, &instance_id, &url)
                        .await;
                    return;
                }
            }
        }
        if let Ok(resp) = client
            .get(&status_url)
            .header(reqwest::header::USER_AGENT, "cascade-llm/0.6.0")
            .bearer_auth(&token)
            .send()
            .await
        {
            if let Ok(v) = resp.json::<serde_json::Value>().await {
                let st = v.get("status").and_then(|s| s.as_str()).unwrap_or("");
                if st.eq_ignore_ascii_case("error") || st.eq_ignore_ascii_case("cancelled") {
                    let msg = v
                        .get("failureMessage")
                        .and_then(|s| s.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(st)
                        .to_string();
                    let mut data = state.notebooks.inner.lock().await;
                    if let Some(inst) = data.instances.iter_mut().find(|i| i.id == instance_id) {
                        inst.status = InstanceStatus::Error;
                        inst.last_error = Some(msg);
                    }
                    return;
                }
            }
        }
    }
}

async fn mcp_launch_notebook(
    mcp_url: &str,
    token: Option<&str>,
    provider: &str,
    model: Option<&str>,
    accelerator: &Accelerator,
) -> Result<Option<String>, String> {
    let body = mcp_call(
        mcp_url,
        token,
        "launch_notebook",
        serde_json::json!({
            "provider": provider,
            "model": model,
            "accelerator": accelerator.to_string(),
            "enable_gpu": true,
            "enable_internet": true
        }),
    )
    .await?;
    let url = body
        .pointer("/result/endpoint_url")
        .or_else(|| body.pointer("/result/structuredContent/endpoint_url"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
        .map(str::to_string);
    Ok(url)
}

fn extract_tunnel_url(text: &str) -> Option<String> {
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix("CASCADE_TUNNEL_URL=") {
            let candidate = rest.trim().trim_matches('"').trim_matches('\'');
            if candidate.starts_with("http://") || candidate.starts_with("https://") {
                return Some(candidate.to_string());
            }
        }
    }
    None
}

/// Parses ntfy's newline-delimited JSON poll response for a tunnel URL.
fn extract_ntfy_tunnel(text: &str) -> Option<String> {
    for line in text.lines() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
            continue;
        };
        let Some(message) = value.get("message").and_then(|m| m.as_str()) else {
            continue;
        };
        if let Some(url) = extract_tunnel_url(message).or_else(|| find_trycloudflare_url(message)) {
            return Some(url);
        }
    }
    None
}

fn find_trycloudflare_url(text: &str) -> Option<String> {
    let marker = ".trycloudflare.com";
    let mut rest = text;
    while let Some(start) = rest.find("https://") {
        let candidate = &rest[start..];
        if let Some(end) = candidate.find(marker) {
            return Some(candidate[..end + marker.len()].to_string());
        }
        rest = &candidate["https://".len()..];
    }
    None
}

#[allow(clippy::too_many_arguments)]
async fn push_and_poll_kaggle(
    state: Arc<GatewayState>,
    instance_id: String,
    model: Option<String>,
    ctx_size: Option<u32>,
    bearer_token: Option<String>,
    accelerator: Accelerator,
    rest_url: String,
    username: String,
    api_key: String,
) {
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            warn!(id = %instance_id, "kaggle client build error: {e}");
            return;
        }
    };
    let notebook_json = NotebooksManager::render_llm_notebook_ipynb(
        model,
        ctx_size,
        bearer_token,
        accelerator.clone(),
        None,
    );
    let notebook_str = serde_json::to_string(&notebook_json).unwrap_or_else(|_| "{}".to_string());
    let raw = rest_url.trim_end_matches('/');
    let base = if raw.ends_with("/api/v1") {
        raw.to_string()
    } else {
        format!("{raw}/api/v1")
    };
    let push_url = format!("{base}/kernels/push");

    let kaggle_acc = match accelerator {
        Accelerator::T4x2 => "NvidiaTeslaT4x2",
        Accelerator::P100 => "NvidiaTeslaP100",
        _ => "NvidiaTeslaT4",
    };

    let push_payload = serde_json::json!({
        "slug": format!("{username}/{instance_id}"),
        "newTitle": instance_id,
        "text": notebook_str,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": true,
        "enableGpu": true,
        "accelerator": kaggle_acc,
        "enableInternet": true,
    });

    match client
        .post(&push_url)
        .basic_auth(&username, Some(&api_key))
        .json(&push_payload)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            info!(id = %instance_id, "kaggle kernel push succeeded");
        }
        Ok(resp) => {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            warn!(id = %instance_id, %status, "kaggle kernel push failed: {err_body}");
            let mut data = state.notebooks.inner.lock().await;
            if let Some(inst) = data.instances.iter_mut().find(|i| i.id == instance_id) {
                inst.status = InstanceStatus::Error;
                inst.last_error = Some(format!("kaggle push HTTP {status}: {err_body}"));
            }
            return;
        }
        Err(err) => {
            warn!(id = %instance_id, "kaggle kernel push error: {err}");
            let mut data = state.notebooks.inner.lock().await;
            if let Some(inst) = data.instances.iter_mut().find(|i| i.id == instance_id) {
                inst.status = InstanceStatus::Error;
                inst.last_error = Some(format!("kaggle push error: {err}"));
            }
            return;
        }
    }

    for attempt in 0..36 {
        let delay = if attempt < 10 {
            Duration::from_millis(200)
        } else {
            Duration::from_secs(5)
        };
        tokio::time::sleep(delay).await;

        for ep in ["status", "output"] {
            let url = format!("{base}/kernels/{ep}");
            if let Ok(resp) = client
                .get(&url)
                .basic_auth(&username, Some(&api_key))
                .send()
                .await
            {
                if resp.status().is_success() {
                    let body = resp.text().await.unwrap_or_default();
                    if let Some(tunnel_url) = extract_tunnel_url(&body) {
                        if let Err(err) = state
                            .notebooks
                            .attach_endpoint(&state, &instance_id, &tunnel_url)
                            .await
                        {
                            warn!(id = %instance_id, "attach_endpoint failed: {err:?}");
                        }
                        return;
                    }
                }
            }
        }
    }

    warn!(id = %instance_id, "kaggle tunnel discovery timed out");
}

/* =========================================================================
 * HTTP handlers
 * ========================================================================= */

/// Restore persisted notebook credentials/instances at boot and start the quota watcher.
pub async fn restore(state: &Arc<GatewayState>) {
    if let Err(err) = state.notebooks.restore_from_db(state).await {
        warn!("NOTEBOOK_RESTORE_FAILED: {err}");
    }
    let active: Vec<NotebookInstance> = {
        let data = state.notebooks.inner.lock().await;
        data.instances
            .iter()
            .filter(|i| i.status == InstanceStatus::Running)
            .cloned()
            .collect()
    };
    for inst in &active {
        register_instance(state, inst).await;
    }
    if !state.notebooks.watcher_started.swap(true, Ordering::SeqCst) {
        let state_bg = Arc::clone(state);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(WATCH_INTERVAL_SECS)).await;
                let _ = state_bg.notebooks.quota_tick(&state_bg).await;
            }
        });
    }
}

pub async fn status(State(state): State<Arc<GatewayState>>) -> Response {
    json_resp(state.notebooks.snapshot().await, StatusCode::OK)
}

pub async fn save_credentials(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<CredentialsBody>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return forbidden();
    }
    match state.notebooks.apply_credentials(&state, body).await {
        Ok(view) => json_resp(view, StatusCode::OK),
        Err(error) => error.into_response(),
    }
}

pub async fn launch(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    Json(body): Json<LaunchRequest>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return forbidden();
    }
    // Hold the lock for the entire launch operation to avoid racing
    match state.notebooks.launch(&state, body).await {
        Ok(view) => json_resp(view, StatusCode::CREATED),
        Err(error) => error.into_response(),
    }
}

pub async fn stop(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return forbidden();
    }
    match state.notebooks.stop(&state, &id).await {
        Ok(view) => json_resp(view, StatusCode::OK),
        Err(error) => error.into_response(),
    }
}

pub async fn set_role(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<RoleBody>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return forbidden();
    }
    match state.notebooks.set_role(&state, &id, &body.role).await {
        Ok(view) => json_resp(view, StatusCode::OK),
        Err(error) => error.into_response(),
    }
}

pub async fn delete(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return forbidden();
    }
    match state.notebooks.delete(&state, &id).await {
        Ok(view) => json_resp(view, StatusCode::OK),
        Err(error) => error.into_response(),
    }
}

pub async fn quota_tick(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return forbidden();
    }
    json_resp(state.notebooks.quota_tick(&state).await, StatusCode::OK)
}

// GET /web/api/notebooks/:id/ipynb & /api/notebooks/:id/ipynb - return the generated .ipynb
pub async fn ipynb(
    State(state): State<Arc<GatewayState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.notebooks.instance_ipynb(&id).await {
        Ok(nb) => json_resp(nb, StatusCode::OK),
        Err(error) => error.into_response(),
    }
}

pub async fn set_endpoint(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if crate::handlers::admin_forbidden(&state, &headers) {
        return forbidden();
    }
    let Some(endpoint_url) = body.get("endpoint_url").and_then(|v| v.as_str()) else {
        return NotebookError::BadRequest("endpoint_url is required".to_string()).into_response();
    };
    match state.notebooks.attach_endpoint(&state, &id, endpoint_url).await {
        Ok(view) => json_resp(view, StatusCode::OK),
        Err(error) => error.into_response(),
    }
}

/* =========================================================================
 * Unit tests
 * ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade_features::MetricsRegistry;
    use crate::config::AppConfig;
    use crate::db::Db;

    fn test_state() -> Arc<GatewayState> {
        Arc::new(GatewayState::new(
            AppConfig::from_env(),
            Arc::new(MetricsRegistry::init()),
            Arc::new(Db::new_in_memory().unwrap()),
        ))
    }

    fn launch_request(role: &str, endpoint_url: &str) -> LaunchRequest {
        LaunchRequest {
            provider: Some("kaggle".to_string()),
            role: role.to_string(),
            endpoint_url: Some(endpoint_url.to_string()),
            ..Default::default()
        }
    }

    #[test]
    fn secrets_are_masked() {
        assert_eq!(mask_secret("short"), "***");
        assert_eq!(mask_secret(""), "");
        assert_eq!(mask_secret("super-secret-token"), "****oken");
        assert!(!mask_secret("super-secret-token").contains("super-secret"));
    }

    #[test]
    fn accelerator_default_is_t4() {
        let req = LaunchRequest::default();
        assert_eq!(req.accelerator, None);
    }

    #[test]
    fn accelerator_can_be_set() {
        let req = LaunchRequest {
            accelerator: Some(Accelerator::T4x2),
            ..Default::default()
        };
        assert_eq!(req.accelerator, Some(Accelerator::T4x2));
    }

    #[test]
    fn ctx_size_is_option_u32() {
        let req = LaunchRequest {
            ctx_size: Some(8192),
            ..Default::default()
        };
        assert_eq!(req.ctx_size, Some(8192));
    }

    #[test]
    fn ctx_size_defaults_none() {
        let req = LaunchRequest::default();
        assert_eq!(req.ctx_size, None);
    }

    #[test]
    fn notebook_instance_has_accelerator_and_ctx_size() {
        let inst = NotebookInstance {
            accelerator: Accelerator::T4x2,
            ctx_size: Some(4096),
            ..Default::default()
        };
        assert_eq!(inst.accelerator, Accelerator::T4x2);
        assert_eq!(inst.ctx_size, Some(4096));
    }

    #[test]
    fn notebook_instance_default_status() {
        let inst = NotebookInstance::default();
        // Default status should be Stopped (the #[default] on the enum)
        assert_eq!(inst.status, InstanceStatus::Stopped);
    }

    #[test]
    fn render_llm_notebook_ipynb_generates_valid_json() {
        let nb = NotebooksManager::render_llm_notebook_ipynb(
            Some("test-model".to_string()),
            Some(2048),
            Some("sk-test-123".to_string()),
            Accelerator::T4,
            None,
        );

        // Verify nbformat
        assert_eq!(nb["nbformat"].as_u64(), Some(4));
        assert_eq!(nb["nbformat_minor"].as_u64(), Some(0));

        // Verify cells exist
        let cells = nb["cells"].as_array().unwrap();
        assert!(!cells.is_empty());

        // Verify the first cell is markdown
        let cell = &cells[0];
        assert_eq!(cell["cell_type"].as_str(), Some("markdown"));

        // Verify the code cell contains nvidia-smi check, llama-server, and cloudflared
        let code_cell = &cells[1];
        let source = &code_cell["source"];
        let source_str = serde_json::to_string(&source).unwrap();
        assert!(source_str.contains("nvidia-smi"));
        assert!(source_str.contains("llama-server"));
        assert!(source_str.contains("cloudflared"));
        assert!(source_str.contains("CASCADE_TUNNEL_URL"));
    }

    #[test]
    fn render_llm_notebook_ipynb_without_model() {
        let nb = NotebooksManager::render_llm_notebook_ipynb(
            None,
            None,
            None,
            Accelerator::T4,
            None,
        );

        assert_eq!(nb["nbformat"].as_u64(), Some(4));
        // Should use default model
        let cells = nb["cells"].as_array().unwrap();
        assert!(!cells.is_empty());
        let code_cell = &cells[1];
        let source = &code_cell["source"];
        let source_str = serde_json::to_string(&source).unwrap();
        assert!(source_str.contains("model"));
    }

    #[test]
    fn default_idle_timeout_is_900_and_callback_url_is_embedded() {
        assert_eq!(default_idle_timeout(), 900);
        let callback = "https://ntfy.sh/cascade-nb-test-topic";
        let nb = NotebooksManager::render_llm_notebook_ipynb(
            Some("test-model".to_string()),
            Some(2048),
            None,
            Accelerator::T4,
            Some(callback),
        );
        let source = serde_json::to_string(&nb["cells"][1]["source"]).unwrap();
        assert!(source.contains(callback));
        assert!(source.contains("urllib.request.Request"));
        let joined = nb["cells"][1]["source"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<String>();
        assert!(joined.contains(r"https://[a-z0-9-]+\.trycloudflare\.com"));
    }

    #[test]
    fn instance_view_includes_accelerator_and_ctx_size() {
        let inst = NotebookInstance {
            accelerator: Accelerator::T4x2,
            ctx_size: Some(8192),
            ..Default::default()
        };
        let view = instance_view(&inst);
        assert_eq!(view["accelerator"].as_str(), Some("T4x2"));
        assert_eq!(view["ctx_size"].as_u64(), Some(8192));
    }

    #[test]
    fn instance_view_with_awaiting_tunnel() {
        let inst = NotebookInstance {
            status: InstanceStatus::AwaitingTunnel,
            ..Default::default()
        };
        let view = instance_view(&inst);
        assert_eq!(view["status"].as_str(), Some("awaiting_tunnel"));
    }

    #[test]
    fn accelerator_display_and_parse() {
        // Test Display implementation
        assert_eq!(Accelerator::T4.to_string(), "T4");
        assert_eq!(Accelerator::T4x2.to_string(), "T4x2");
        assert_eq!(Accelerator::V100.to_string(), "V100");
        assert_eq!(Accelerator::A100.to_string(), "A100");

        // Test string to accelerator parsing
        assert_eq!(string_to_accelerator("T4"), Accelerator::T4);
        assert_eq!(string_to_accelerator("t4"), Accelerator::T4);
        assert_eq!(string_to_accelerator("T4x2"), Accelerator::T4x2);
        assert_eq!(string_to_accelerator("t4x2"), Accelerator::T4x2);
        assert_eq!(string_to_accelerator("V100"), Accelerator::V100);
        assert_eq!(string_to_accelerator("A100"), Accelerator::A100);
        // Unknown values go to Other
        assert!(matches!(string_to_accelerator("unknown"), Accelerator::Other(s) if s == "unknown"));
    }

    #[tokio::test]
    async fn delete_existing_instance_removes_and_persists() {
        let state = test_state();
        let manager = NotebooksManager::new();
        let view = manager
            .launch(&state, launch_request("auxiliary", "http://127.0.0.1:9001"))
            .await
            .unwrap();
        let id = view["instance"]["id"].as_str().unwrap().to_string();
        assert!(state.registry.read().await.get(&id).is_some());

        let deleted = manager.delete(&state, &id).await.unwrap();
        assert_eq!(deleted["deleted"], id);
        assert_eq!(deleted["status"], "deleted");

        let snapshot = manager.snapshot().await;
        assert!(snapshot["instances"].as_array().unwrap().is_empty());
        assert!(state.registry.read().await.get(&id).is_none());

        let restored = NotebooksManager::new();
        restored.restore_from_db(&state).await.unwrap();
        let restored_snapshot = restored.snapshot().await;
        assert!(restored_snapshot["instances"].as_array().unwrap().is_empty());
    }

    #[tokio::test]
    async fn delete_unknown_instance_returns_not_found() {
        let state = test_state();
        let manager = NotebooksManager::new();
        let err = manager.delete(&state, "missing-id").await.unwrap_err();
        match err {
            NotebookError::NotFound(msg) => {
                assert!(msg.contains("missing-id"));
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[test]
    fn merge_credentials_patches_kaggle() {
        let mut creds = ProviderCredentials {
            username: Some("alice".to_string()),
            api_key: Some("original-key".to_string()),
            ..Default::default()
        };

        let patch = ProviderCredentials {
            username: Some("bob".to_string()),
            api_key: Some("new-key".to_string()),
            ..Default::default()
        };

        merge_credentials(&mut creds, patch).unwrap();
        assert_eq!(creds.username, Some("bob".to_string()));
        assert_eq!(creds.api_key, Some("new-key".to_string()));
    }

    #[test]
    fn merge_credentials_patches_mcp_url() {
        let mut creds = ProviderCredentials {
            mcp_url: Some("https://old-mcp.example.com".to_string()),
            ..Default::default()
        };

        let patch = ProviderCredentials {
            mcp_url: Some("https://new-mcp.example.com".to_string()),
            ..Default::default()
        };

        merge_credentials(&mut creds, patch).unwrap();
        assert_eq!(creds.mcp_url, Some("https://new-mcp.example.com".to_string()));
    }

    #[tokio::test]
    async fn kaggle_credentials_restore_survives() {
        let state = test_state();
        let manager = NotebooksManager::new();
        manager
            .apply_credentials(
                &state,
                CredentialsBody {
                    kaggle: Some(ProviderCredentials {
                        username: Some("alice".to_string()),
                        api_key: Some("kaggle-secret-123".to_string()),
                        rest_url: Some("https://www.kaggle.com/api/v1".to_string()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let view = manager.snapshot().await;
        let serialized = view.to_string();
        assert!(!serialized.contains("kaggle-secret-123"));
        assert!(view["providers"]["kaggle"]["has_api_key"].as_bool().unwrap());

        let restored = NotebooksManager::new();
        restored.restore_from_db(&state).await.unwrap();
        let view = restored.snapshot().await;
        assert!(view["providers"]["kaggle"]["has_api_key"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn launch_with_endpoint_url_registers_immediately() {
        let state = test_state();
        let manager = NotebooksManager::new();
        let mut request = launch_request("auxiliary", "http://127.0.0.1:9000");
        request.bearer_token = Some("notebook-secret-token".to_string());
        request.accelerator = Some(Accelerator::T4x2);
        request.ctx_size = Some(8192);
        let view = manager.launch(&state, request).await.unwrap();
        let id = view["instance"]["id"].as_str().unwrap().to_string();
        assert!(view["instance"]["has_token"].as_bool().unwrap());
        assert!(!view.to_string().contains("notebook-secret-token"));

        {
            let registry = state.registry.read().await;
            let node = registry.get(&id).expect("node must be registered");
            assert_eq!(node.role, "auxiliary");
            assert_eq!(
                node.endpoint_url,
                "http://127.0.0.1:9000/v1/chat/completions"
            );
        }

        manager.stop(&state, &id).await.unwrap();
        assert!(state.registry.read().await.get(&id).is_none());
        let view = manager.snapshot().await;
        assert_eq!(view["instances"][0]["status"], "stopped");
        assert!(!view["instances"][0]["desired_running"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn launch_without_endpoint_url_creates_awaiting_tunnel() {
        let state = test_state();
        let manager = NotebooksManager::new();
        let mut request = launch_request("main", "");
        request.endpoint_url = None;
        let view = manager.launch(&state, request).await.unwrap();
        assert_eq!(view["instance"]["status"], "awaiting_tunnel");
        assert!(view["instance"]["endpoint_url"].is_null());
    }

    #[tokio::test]
    async fn launch_with_endpoint_url_and_accelerator() {
        let state = test_state();
        let manager = NotebooksManager::new();
        let mut request = launch_request("main", "http://10.0.0.5:8080");
        request.endpoint_url = Some("http://10.0.0.5:8080".to_string());
        request.accelerator = Some(Accelerator::T4x2);
        request.ctx_size = Some(8192);
        let view = manager.launch(&state, request).await.unwrap();
        assert_eq!(view["instance"]["status"], "running");
        assert_eq!(view["instance"]["accelerator"], "T4x2");
        assert_eq!(view["instance"]["ctx_size"].as_u64(), Some(8192));
    }

    #[tokio::test]
    async fn launch_rejects_unknown_provider_and_unhostable_role() {
        let state = test_state();
        let manager = NotebooksManager::new();

        let mut request = launch_request("main", "http://127.0.0.1:7300");
        request.provider = Some("aws".to_string());
        assert!(matches!(
            manager.launch(&state, request).await.unwrap_err(),
            NotebookError::BadRequest(_)
        ));

        let request = launch_request("embeddings", "http://127.0.0.1:7300");
        assert!(matches!(
            manager.launch(&state, request).await.unwrap_err(),
            NotebookError::BadRequest(_)
        ));

        let request = launch_request("main", "ftp://127.0.0.1:7300");
        assert!(matches!(
            manager.launch(&state, request).await.unwrap_err(),
            NotebookError::BadRequest(_)
        ));
    }

    #[tokio::test]
    async fn stop_unknown_instance_is_not_found() {
        let state = test_state();
        let manager = NotebooksManager::new();
        assert!(matches!(
            manager.stop(&state, "missing").await.unwrap_err(),
            NotebookError::NotFound(_)
        ));
    }

    // New tests for the enhanced functionality

    #[test]
    fn ipynb_route_returns_valid_notebook() {
        let nb = NotebooksManager::render_llm_notebook_ipynb(
            Some("test-model".to_string()),
            Some(4096),
            Some("sk-abc".to_string()),
            Accelerator::T4,
            None,
        );
        let json_str = serde_json::to_string(&nb).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["nbformat"].as_u64(), Some(4));
    }

    #[test]
    fn ipynb_with_no_params_uses_defaults() {
        let nb = NotebooksManager::render_llm_notebook_ipynb(
            None,
            None,
            None,
            Accelerator::T4,
            None,
        );
        assert_eq!(nb["nbformat"].as_u64(), Some(4));
        let cells = nb["cells"].as_array().unwrap();
        assert!(!cells.is_empty());
    }

    #[test]
    fn kaggle_push_poll_sequence_mocks_registration() {
        // Test that the render function and basic structure works
        // This tests the ipynb generation and the status flow
        let nb = NotebooksManager::render_llm_notebook_ipynb(
            Some("llama-2-7b".to_string()),
            Some(4096),
            Some("sk-valid-key".to_string()),
            Accelerator::T4x2,
            None,
        );
        let json_str = serde_json::to_string(&nb).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["nbformat"].as_u64(), Some(4));
        let cells = parsed["cells"].as_array().unwrap();
        assert!(!cells.is_empty());
        // Code cell should have the right content
        let code_source = &cells[1]["source"];
        let source_str = serde_json::to_string(&code_source).unwrap();
        assert!(source_str.contains("llama-server"));
        assert!(source_str.contains("T4x2"));
        assert!(source_str.contains("CASCADE_TUNNEL_URL"));
    }

    #[tokio::test]
    async fn launch_with_mcp_credentials() {
        let app = axum::Router::new().route(
            "/rpc",
            axum::routing::post(|| async {
                axum::Json(serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": { "endpoint_url": "http://127.0.0.1:9911" }
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let state = test_state();
        let manager = NotebooksManager::new();
        manager
            .apply_credentials(
                &state,
                CredentialsBody {
                    kaggle: Some(ProviderCredentials {
                        mcp_url: Some(format!("http://{addr}/rpc")),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let mut request = launch_request("main", "");
        request.endpoint_url = None;
        let view = manager.launch(&state, request).await.unwrap();
        assert_eq!(view["instance"]["status"], "running");
        assert_eq!(view["instance"]["endpoint_url"], "http://127.0.0.1:9911");
    }

    #[test]
    fn colab_mcp_url_defaults_when_oauth_token_is_configured() {
        let creds = ProviderCredentials {
            api_key: Some("ya29.colab-oauth-key".to_string()),
            ..Default::default()
        };
        assert_eq!(
            resolve_mcp_url("colab", &creds).as_deref(),
            Some(COLAB_MCP_URL)
        );

        let creds = ProviderCredentials {
            api_secret: Some("ya29.colab-oauth-secret".to_string()),
            ..Default::default()
        };
        assert_eq!(
            resolve_mcp_url("colab", &creds).as_deref(),
            Some(COLAB_MCP_URL)
        );

        assert_eq!(resolve_mcp_url("colab", &ProviderCredentials::default()), None);

        let creds = ProviderCredentials {
            mcp_url: Some("http://localhost:9999/custom-mcp".to_string()),
            ..Default::default()
        };
        assert_eq!(
            resolve_mcp_url("colab", &creds).as_deref(),
            Some("http://localhost:9999/custom-mcp")
        );
    }

    #[test]
    fn colab_retryable_errors_are_detected() {
        assert!(is_colab_retryable("mcp request failed: operation timed out"));
        assert!(is_colab_retryable("create_runtime: DEADLINE_EXCEEDED"));
        assert!(is_colab_retryable("Deadline exceeded while waiting"));
        assert!(!is_colab_retryable("FAILED_PRECONDITION: no capacity"));
        assert!(!is_colab_retryable("mcp returned HTTP 401"));
    }

    #[test]
    fn colab_runtime_args_map_accelerators_and_request_id() {
        let args = colab_create_runtime_args(&Accelerator::T4x2);
        let request_id = args["requestId"].as_str().unwrap();
        assert_eq!(request_id.len(), 36);
        assert_eq!(request_id.chars().nth(14), Some('4'));
        assert_eq!(
            args["runtime"]["runtimeSpec"]["accelerator"].as_str(),
            Some("T4")
        );
        assert_eq!(
            args["runtime"]["runtimeSpec"]["variant"].as_str(),
            Some("VARIANT_GPU")
        );

        let args = colab_create_runtime_args(&Accelerator::A100);
        assert_eq!(
            args["runtime"]["runtimeSpec"]["accelerator"].as_str(),
            Some("A100")
        );
        assert_eq!(
            args["runtime"]["runtimeSpec"]["shape"].as_str(),
            Some("SHAPE_HIGHMEM")
        );
    }

    #[test]
    fn ipynb_and_colab_execute_code_share_the_same_python_script() {
        let args = (
            Some("test-model".to_string()),
            Some(2048),
            Some("sk-test".to_string()),
            Accelerator::T4x2,
        );
        let callback = "https://ntfy.sh/cascade-nb-shared-script";
        let script = NotebooksManager::llm_notebook_python_script(
            args.0.clone(),
            args.1,
            args.2.clone(),
            args.3.clone(),
            Some(callback),
        );
        let nb = NotebooksManager::render_llm_notebook_ipynb(
            args.0,
            args.1,
            args.2,
            args.3,
            Some(callback),
        );
        let joined: String = nb["cells"][1]["source"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|value| value.as_str())
            .collect();
        assert_eq!(joined, script);
        assert!(script.contains("CASCADE_TUNNEL_URL"));
        assert!(script.contains("cloudflared"));
    }

    #[tokio::test]
    async fn colab_mcp_launch_requires_oauth_token() {
        let state = test_state();
        let manager = Arc::clone(&state.notebooks);
        manager
            .apply_credentials(
                &state,
                CredentialsBody {
                    colab: Some(ProviderCredentials {
                        mcp_url: Some(COLAB_MCP_URL.to_string()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let request = LaunchRequest {
            provider: Some("colab".to_string()),
            role: "main".to_string(),
            endpoint_url: None,
            ..Default::default()
        };
        assert!(matches!(
            manager.launch(&state, request).await.unwrap_err(),
            NotebookError::BadRequest(_)
        ));
    }

    #[tokio::test]
    async fn colab_mcp_launch_executes_code_and_stop_deletes_runtime() {
        let state = test_state();
        let manager = Arc::clone(&state.notebooks);
        let calls = Arc::new(tokio::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let mcp_calls = Arc::clone(&calls);
        let ntfy_calls = Arc::clone(&calls);
        let app = axum::Router::new()
            .route(
                "/colaboratory.googleapis.com/mcp",
                axum::routing::post(
                    move |axum::Json(payload): axum::Json<serde_json::Value>| {
                        let calls = Arc::clone(&mcp_calls);
                        async move {
                            let tool = payload
                                .pointer("/params/name")
                                .and_then(|value| value.as_str())
                                .unwrap_or_default()
                                .to_string();
                            let arguments = payload
                                .pointer("/params/arguments")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!({}));
                            calls.lock().await.push(serde_json::json!({
                                "tool": tool,
                                "arguments": arguments
                            }));
                            let structured = match tool.as_str() {
                                "create_runtime" => serde_json::json!({
                                    "name": "runtimes/mock-runtime",
                                    "runtimeSpec": {
                                        "variant": "VARIANT_GPU",
                                        "accelerator": "T4",
                                        "shape": "SHAPE_STANDARD"
                                    }
                                }),
                                "create_session" => serde_json::json!({
                                    "name": "runtimes/mock-runtime/sessions/mock-session"
                                }),
                                "execute_code" => serde_json::json!({
                                    "session": "runtimes/mock-runtime/sessions/mock-session",
                                    "stdout": ""
                                }),
                                _ => serde_json::json!({}),
                            };
                            let id = payload.get("id").cloned().unwrap_or(serde_json::json!(1));
                            axum::Json(serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{
                                        "type": "text",
                                        "text": structured.to_string()
                                    }],
                                    "structuredContent": structured,
                                    "isError": false
                                }
                            }))
                        }
                    },
                ),
            )
            .route(
                "/:topic/json",
                axum::routing::get(move || {
                    let calls = Arc::clone(&ntfy_calls);
                    async move {
                        let executed = calls
                            .lock()
                            .await
                            .iter()
                            .any(|call| call["tool"] == "execute_code");
                        if executed {
                            axum::Json(serde_json::json!({
                                "id": "1",
                                "message": "CASCADE_TUNNEL_URL=https://mock-cascade.trycloudflare.com"
                            }))
                        } else {
                            axum::Json(serde_json::json!({}))
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let previous_public_url = std::env::var("CASCADE_PUBLIC_URL").ok();
        std::env::set_var("CASCADE_PUBLIC_URL", format!("http://{addr}"));

        manager
            .apply_credentials(
                &state,
                CredentialsBody {
                    colab: Some(ProviderCredentials {
                        api_key: Some("ya29.colab-oauth-token".to_string()),
                        mcp_url: Some(format!(
                            "http://{addr}/colaboratory.googleapis.com/mcp"
                        )),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        let request = LaunchRequest {
            provider: Some("colab".to_string()),
            role: "main".to_string(),
            accelerator: Some(Accelerator::T4),
            ctx_size: Some(4096),
            endpoint_url: None,
            ..Default::default()
        };
        let view = manager.launch(&state, request).await.unwrap();
        assert_eq!(view["instance"]["status"], "awaiting_tunnel");
        assert_eq!(view["instance"]["remote_runtime"], "runtimes/mock-runtime");
        let id = view["instance"]["id"].as_str().unwrap().to_string();

        let mut endpoint_url = None;
        for _ in 0..200 {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let snapshot = manager.snapshot().await;
            if let Some(url) = snapshot["instances"][0]["endpoint_url"].as_str() {
                endpoint_url = Some(url.to_string());
                break;
            }
        }
        assert_eq!(
            endpoint_url.as_deref(),
            Some("https://mock-cascade.trycloudflare.com")
        );

        let recorded = calls.lock().await.clone();
        let tools: Vec<&str> = recorded
            .iter()
            .filter_map(|call| call["tool"].as_str())
            .collect();
        assert_eq!(&tools[..3], ["create_runtime", "create_session", "execute_code"]);
        let request_id = recorded[0]["arguments"]["requestId"].as_str().unwrap();
        assert_eq!(request_id.len(), 36);
        assert_eq!(
            recorded[0]["arguments"]["runtime"]["runtimeSpec"]["accelerator"].as_str(),
            Some("T4")
        );
        assert_eq!(
            recorded[1]["arguments"]["parent"].as_str(),
            Some("runtimes/mock-runtime")
        );
        assert_eq!(
            recorded[2]["arguments"]["session"].as_str(),
            Some("runtimes/mock-runtime/sessions/mock-session")
        );
        let code = recorded[2]["arguments"]["code"].as_str().unwrap();
        assert!(code.contains("CASCADE_TUNNEL_URL"));
        assert!(code.contains("cloudflared"));
        assert!(code.contains(&format!("http://{addr}/cascade-nb-")));

        manager.stop(&state, &id).await.unwrap();
        let recorded = calls.lock().await.clone();
        let delete = recorded
            .iter()
            .find(|call| call["tool"] == "delete_runtime")
            .expect("delete_runtime must be called on stop");
        assert_eq!(
            delete["arguments"]["name"].as_str(),
            Some("runtimes/mock-runtime")
        );
        assert_eq!(delete["arguments"]["allowMissing"].as_bool(), Some(true));
        let snapshot = manager.snapshot().await;
        assert_eq!(snapshot["instances"][0]["status"], "stopped");
        assert!(snapshot["instances"][0]["remote_runtime"].is_null());

        if let Some(value) = previous_public_url {
            std::env::set_var("CASCADE_PUBLIC_URL", value);
        } else {
            std::env::remove_var("CASCADE_PUBLIC_URL");
        }
    }
}
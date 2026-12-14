//! Sovereign governance: per-request resolution of guardrail, cloak, ZDR and
//! residency policy, plus autonomy posture management with auditable undo.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::config::AppConfig;
use crate::crypto::{ct_eq_bytes, sha256_hex, MasterKey, SigningKeyPair};
use crate::db::{AdminAuditRow, ApiKeyPolicyRow, Db, GuardrailPolicyRow};

/// `config` table key holding the serialized [`GovernanceSettings`].
pub const GOVERNANCE_SETTINGS_KEY: &str = "governance_settings";

const GUARDRAIL_HEADER: &str = "x-cascade-guard-policy";
const CLOAK_HEADER: &str = "x-cascade-cloak";
const PROXY_SECRET_HEADER: &str = "x-knowledge-proxy-secret";

const BALANCED_POLICY_ID: &str = "autonomy-balanced";
const BALANCED_POLICY_NAME: &str = "balanced-guard";
const TIGHT_POLICY_ID: &str = "autonomy-tight";
const TIGHT_POLICY_NAME: &str = "tight-guard";

/// How aggressively cloak (PII pseudo-/masking) treats the payload.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum CloakCoverage {
    #[default]
    Essentials,
    Recommended,
    Strict,
}

/// Per-key cloak override mode.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum CloakMode {
    #[default]
    Inherit,
    On,
    Off,
}

/// Baseline enforcement posture an admin can apply (and undo) in one step.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AutonomyLevel {
    Permissive,
    Balanced,
    Tight,
}

impl AutonomyLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Permissive => "permissive",
            Self::Balanced => "balanced",
            Self::Tight => "tight",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "permissive" => Some(Self::Permissive),
            "balanced" => Some(Self::Balanced),
            "tight" => Some(Self::Tight),
            _ => None,
        }
    }
}

/// Operator-facing governance settings, persisted under
/// [`GOVERNANCE_SETTINGS_KEY`] so they survive restarts.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(default)]
pub struct GovernanceSettings {
    pub observe_mode: bool,
    pub cloak_enabled: bool,
    pub cloak_coverage: CloakCoverage,
    pub autonomy_level: Option<String>,
    pub declared_region: Option<String>,
    pub zdr_enabled: bool,
    pub payload_retention_hours: u32,
    pub audit_retention_days: u32,
}

impl Default for GovernanceSettings {
    fn default() -> Self {
        Self {
            observe_mode: false,
            cloak_enabled: false,
            cloak_coverage: CloakCoverage::Essentials,
            autonomy_level: None,
            declared_region: None,
            zdr_enabled: false,
            payload_retention_hours: 0,
            audit_retention_days: 90,
        }
    }
}

impl GovernanceSettings {
    pub const VALID_REGIONS: &'static [&'static str] =
        &["local", "dach", "eu", "uk", "us", "ap", "global"];

    /// Clamps/drops values that cannot be honored; safe defaults win so a
    /// malformed persisted blob can never widen retention or residency.
    pub fn normalized(mut self) -> Self {
        self.audit_retention_days = self.audit_retention_days.clamp(1, 180);
        self.declared_region = self
            .declared_region
            .as_deref()
            .map(|r| r.trim().to_ascii_lowercase())
            .filter(|r| Self::VALID_REGIONS.contains(&r.as_str()));
        self.autonomy_level = self
            .autonomy_level
            .as_deref()
            .and_then(AutonomyLevel::parse)
            .map(|l| l.as_str().to_string());
        self
    }

    /// Autonomy presets only touch settings owned by the posture itself.
    fn with_autonomy_baseline(mut self, level: AutonomyLevel) -> Self {
        self.autonomy_level = Some(level.as_str().to_string());
        match level {
            AutonomyLevel::Permissive => self.observe_mode = true,
            AutonomyLevel::Balanced => self.observe_mode = false,
            AutonomyLevel::Tight => {
                self.observe_mode = false;
                self.cloak_enabled = true;
            }
        }
        self.normalized()
    }
}

/// The exact policy set applied to one request, after key/header/default
/// precedence has been resolved.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResolvedPolicy {
    pub guardrail: Option<GuardrailPolicyRow>,
    pub api_key_policy: Option<ApiKeyPolicyRow>,
    pub observe_mode: bool,
    pub effective_cloak: bool,
    pub cloak_coverage: CloakCoverage,
    pub cloak_override_refused: bool,
    pub zdr_required: bool,
    pub residency_region: Option<String>,
    pub allowed_models: Option<Vec<String>>,
    pub trusted_internal_policy_override: Option<String>,
}

/// Snapshot captured before an autonomy change so it can be undone exactly.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct AutonomySnapshot {
    settings: GovernanceSettings,
    default_guardrail_id: Option<String>,
    touched_policy_ids: Vec<String>,
    before: Vec<GuardrailPolicyRow>,
}

pub struct GovernanceManager {
    pub db: Arc<Db>,
    pub master_key: Arc<MasterKey>,
    pub signing_key: Arc<SigningKeyPair>,
    pub settings: Arc<tokio::sync::RwLock<GovernanceSettings>>,
    pub cloak_vault: Arc<crate::cloaking::CloakSessionVault>,
}

impl std::fmt::Debug for GovernanceManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GovernanceManager")
            .field("db", &self.db)
            .field("master_key", &self.master_key)
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeKind {
    None,
    CurrentThread,
    MultiThread,
}

fn runtime_kind() -> RuntimeKind {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => match handle.runtime_flavor() {
            tokio::runtime::RuntimeFlavor::CurrentThread => RuntimeKind::CurrentThread,
            _ => RuntimeKind::MultiThread,
        },
        Err(_) => RuntimeKind::None,
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn new_audit_id() -> String {
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    hex::encode(bytes)
}

impl GovernanceManager {
    pub fn new(db: Arc<Db>, config: &AppConfig) -> Self {
        let master_key = MasterKey::load(config.secrets_key.as_deref(), db.db_path())
            .unwrap_or_else(|e| {
                warn!("governance: falling back to an ephemeral master key: {e}");
                MasterKey::load(None, None).expect("ephemeral master key")
            });
        let signing_key = SigningKeyPair::load_or_create(&db, &master_key).unwrap_or_else(|e| {
            warn!("governance: falling back to an ephemeral signing key: {e}");
            SigningKeyPair::ephemeral()
        });

        let persisted = match db.load_config(GOVERNANCE_SETTINGS_KEY) {
            Ok(Some(raw)) => match serde_json::from_str::<GovernanceSettings>(&raw) {
                Ok(settings) => Some(settings.normalized()),
                Err(e) => {
                    warn!("governance: unreadable settings, using defaults: {e}");
                    None
                }
            },
            Ok(None) => None,
            Err(e) => {
                warn!("governance: failed to load settings, using defaults: {e}");
                None
            }
        };

        // The env baseline is a first-run seed only; once an operator persists
        // settings the stored value always wins.
        let settings = match persisted {
            Some(settings) => settings,
            None => {
                let mut settings = GovernanceSettings::default();
                if let Some(level) = config
                    .guard_default_autonomy
                    .as_deref()
                    .and_then(AutonomyLevel::parse)
                {
                    settings = settings.with_autonomy_baseline(level);
                    if let Err(e) = db.save_config(
                        GOVERNANCE_SETTINGS_KEY,
                        &serde_json::to_string(&settings).unwrap_or_default(),
                    ) {
                        warn!("governance: failed to persist seeded settings: {e}");
                    }
                }
                settings
            }
        };

        let cloak_vault = Arc::new(crate::cloaking::CloakSessionVault::new());

        Self {
            db,
            master_key: Arc::new(master_key),
            signing_key: Arc::new(signing_key),
            settings: Arc::new(tokio::sync::RwLock::new(settings)),
            cloak_vault,
        }
    }

    pub fn get_settings(&self) -> GovernanceSettings {
        self.locked_settings()
    }

    pub async fn settings_async(&self) -> GovernanceSettings {
        self.settings.read().await.clone()
    }

    /// Validates, persists and swaps the in-memory snapshot (async callers).
    pub async fn update_settings(
        &self,
        settings: GovernanceSettings,
    ) -> Result<GovernanceSettings, String> {
        let settings = settings.normalized();
        self.persist_settings(&settings)?;
        *self.settings.write().await = settings.clone();
        Ok(settings)
    }

    /// Sync variant for admin handlers that do not hold an async lock.
    pub fn set_settings(&self, settings: GovernanceSettings) -> Result<GovernanceSettings, String> {
        let settings = settings.normalized();
        self.persist_settings(&settings)?;
        self.store_settings(&settings);
        Ok(settings)
    }

    /// Resolves the effective policy for a request from headers + stored
    /// state. Never blocks a Tokio worker: see [`Self::locked_settings`].
    pub fn resolve_for_request(
        &self,
        headers: &HeaderMap,
        proxy_secret: Option<&str>,
    ) -> ResolvedPolicy {
        let settings = self.locked_settings();
        let api_key_policy = self.key_policy_for(headers);

        // Explicit key attachment wins and never falls back to the default.
        let mut guardrail: Option<GuardrailPolicyRow> = None;
        let mut explicit_attachment_disabled = false;
        if let Some(id) = api_key_policy
            .as_ref()
            .and_then(|p| p.guardrail_id.as_deref())
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            match self.db.get_guardrail_policy(id) {
                Ok(Some(row)) if row.enabled => guardrail = Some(row),
                Ok(Some(_)) => explicit_attachment_disabled = true,
                Ok(None) => {}
                Err(e) => warn!("governance: guardrail lookup failed: {e}"),
            }
        }

        let mut trusted_internal_policy_override = None;
        if guardrail.is_none() && !explicit_attachment_disabled {
            if let Some((requested, row)) = self.trusted_guardrail_override(headers, proxy_secret) {
                guardrail = Some(row);
                trusted_internal_policy_override = Some(requested);
            }
        }

        if guardrail.is_none() && !explicit_attachment_disabled {
            match self.db.get_default_guardrail_policy() {
                Ok(row) => guardrail = row,
                Err(e) => warn!("governance: default guardrail lookup failed: {e}"),
            }
        }

        let base_cloak = match api_key_policy
            .as_ref()
            .map(|p| p.cloak_mode.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("on") => true,
            Some("off") => false,
            _ => settings.cloak_enabled,
        };
        let mut effective_cloak = base_cloak;
        let mut cloak_override_refused = false;
        if let Some(requested) = header_str(headers, CLOAK_HEADER) {
            match requested.trim().to_ascii_lowercase().as_str() {
                "on" => effective_cloak = true,
                "off" => {
                    let may_opt_out = api_key_policy
                        .as_ref()
                        .is_some_and(|p| p.allow_cloak_opt_out);
                    if may_opt_out || !base_cloak {
                        effective_cloak = false;
                    } else {
                        // Cloak cannot be turned off by this caller.
                        effective_cloak = true;
                        cloak_override_refused = true;
                    }
                }
                _ => {}
            }
        }

        let residency_region = api_key_policy
            .as_ref()
            .and_then(|p| p.residency_region.as_deref())
            .map(str::trim)
            .filter(|r| !r.is_empty())
            .map(str::to_string)
            .or_else(|| settings.declared_region.clone());

        let allowed_models = api_key_policy
            .as_ref()
            .and_then(|p| p.allowed_models_json.as_deref())
            .and_then(|raw| serde_json::from_str::<Vec<String>>(raw).ok())
            .map(|models| {
                models
                    .into_iter()
                    .filter(|m| !m.trim().is_empty())
                    .collect::<Vec<_>>()
            })
            .filter(|models| !models.is_empty());

        ResolvedPolicy {
            guardrail,
            observe_mode: settings.observe_mode,
            effective_cloak,
            cloak_coverage: settings.cloak_coverage,
            cloak_override_refused,
            zdr_required: settings.zdr_enabled
                || api_key_policy.as_ref().is_some_and(|p| p.zdr_required),
            residency_region,
            allowed_models,
            trusted_internal_policy_override,
            api_key_policy,
        }
    }

    /// Deterministic preview of what [`Self::apply_autonomy`] would change.
    pub fn simulate_autonomy(&self, level: AutonomyLevel) -> serde_json::Value {
        let current_settings = self.locked_settings();
        let target_settings = current_settings.clone().with_autonomy_baseline(level);
        let summary = match level {
            AutonomyLevel::Permissive => {
                "Observe-only: decisions are logged and the default guardrail is disabled."
            }
            AutonomyLevel::Balanced => {
                "Balanced: PII is masked and suspicious content is flagged; requests proceed."
            }
            AutonomyLevel::Tight => "Tight: cloak is forced on and high-risk prompts are blocked.",
        };
        serde_json::json!({
            "level": level.as_str(),
            "current_settings": current_settings,
            "target_settings": target_settings,
            "guardrail_to_install_or_activate": Self::baseline_guardrail_spec(level),
            "summary": summary,
        })
    }

    /// Applies an autonomy posture and returns the audit id needed to undo it.
    pub fn apply_autonomy(&self, actor: &str, level: AutonomyLevel) -> Result<String, String> {
        let before_settings = self.locked_settings();
        let prior_default = self
            .db
            .get_default_guardrail_policy()
            .map_err(|e| e.to_string())?;

        // Every row this change may rewrite: the current default (demoted or
        // disabled), the baseline guardrail of the target posture, and — when
        // the baseline does not exist yet — the id that will be created.
        let existing_baseline = match Self::baseline_policy_name(level) {
            Some(name) => self
                .db
                .get_guardrail_policy_by_name(name)
                .map_err(|e| e.to_string())?,
            None => None,
        };
        let baseline_target_id = match (Self::baseline_policy_id(level), existing_baseline.as_ref())
        {
            (Some(default_id), None) => Some(default_id.to_string()),
            (_, Some(row)) => Some(row.id.clone()),
            (None, None) => None,
        };
        let mut touched_policy_ids: Vec<String> = Vec::new();
        let mut before: Vec<GuardrailPolicyRow> = Vec::new();
        let mut remember = |row: &GuardrailPolicyRow, touched: &mut Vec<String>| {
            if !touched.iter().any(|id| id == &row.id) {
                touched.push(row.id.clone());
                before.push(row.clone());
            }
        };
        if let Some(row) = &prior_default {
            remember(row, &mut touched_policy_ids);
        }
        if let Some(row) = &existing_baseline {
            remember(row, &mut touched_policy_ids);
        }
        if let Some(id) = &baseline_target_id {
            if !touched_policy_ids.iter().any(|touched| touched == id) {
                touched_policy_ids.push(id.clone());
            }
        }

        let snapshot = AutonomySnapshot {
            settings: before_settings.clone(),
            default_guardrail_id: prior_default.as_ref().map(|r| r.id.clone()),
            touched_policy_ids,
            before,
        };

        let audit_id = new_audit_id();
        self.db
            .insert_admin_audit(&AdminAuditRow {
                id: audit_id.clone(),
                ts_ms: now_ms(),
                actor: actor.to_string(),
                action: "apply_autonomy".to_string(),
                target_type: "governance".to_string(),
                target_id: Some(level.as_str().to_string()),
                summary: Some(format!("autonomy posture set to {}", level.as_str())),
                snapshot_json: Some(
                    serde_json::to_string(&snapshot)
                        .map_err(|e| format!("failed to serialize autonomy snapshot: {e}"))?,
                ),
            })
            .map_err(|e| e.to_string())?;

        match level {
            AutonomyLevel::Permissive => {
                if let Some(row) = prior_default {
                    let mut disabled = row;
                    disabled.enabled = false;
                    disabled.is_default = false;
                    disabled.updated_at = now_ms();
                    self.db
                        .upsert_guardrail_policy(&disabled)
                        .map_err(|e| e.to_string())?;
                }
            }
            AutonomyLevel::Balanced | AutonomyLevel::Tight => {
                let (policy_id, name) = match (
                    Self::baseline_policy_id(level),
                    Self::baseline_policy_name(level),
                ) {
                    (Some(id), Some(name)) => (id, name),
                    _ => return Err("missing baseline guardrail definition".to_string()),
                };
                let id = existing_baseline
                    .as_ref()
                    .map(|r| r.id.clone())
                    .unwrap_or_else(|| policy_id.to_string());
                let version = existing_baseline
                    .as_ref()
                    .map(|r| r.version + 1)
                    .unwrap_or(1);
                let created_at = existing_baseline
                    .as_ref()
                    .map(|r| r.created_at)
                    .unwrap_or_else(now_ms);
                let config_json = Self::baseline_config_json(level);
                let row = GuardrailPolicyRow {
                    id: id.clone(),
                    name: name.to_string(),
                    enabled: true,
                    is_default: true,
                    log_raw_content: false,
                    config_json: config_json.clone(),
                    version,
                    created_at,
                    updated_at: now_ms(),
                };
                self.db
                    .upsert_guardrail_policy(&row)
                    .map_err(|e| e.to_string())?;
                let _ = self
                    .db
                    .insert_guardrail_version(&id, version, &config_json, Some(actor));
            }
        }

        let next = before_settings.with_autonomy_baseline(level);
        self.persist_settings(&next)?;
        self.store_settings(&next);
        Ok(audit_id)
    }

    /// Restores the settings and guardrail state captured by
    /// [`Self::apply_autonomy`], then records an `undo_autonomy` audit row.
    pub fn undo_autonomy(&self, actor: &str, audit_id: &str) -> Result<(), String> {
        let row = self
            .db
            .get_admin_audit(audit_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("audit entry '{audit_id}' not found"))?;
        if row.action != "apply_autonomy" {
            return Err(format!(
                "audit entry '{audit_id}' is not an autonomy change"
            ));
        }
        let snapshot_raw = row
            .snapshot_json
            .as_deref()
            .ok_or_else(|| format!("audit entry '{audit_id}' has no snapshot"))?;
        let snapshot: AutonomySnapshot = serde_json::from_str(snapshot_raw)
            .map_err(|e| format!("invalid autonomy snapshot: {e}"))?;

        for id in &snapshot.touched_policy_ids {
            match snapshot.before.iter().find(|r| &r.id == id) {
                Some(prior) => self
                    .db
                    .upsert_guardrail_policy(prior)
                    .map_err(|e| e.to_string())?,
                None => {
                    self.db
                        .delete_guardrail_policy(id)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        if let Some(default_id) = &snapshot.default_guardrail_id {
            self.db
                .set_default_guardrail_policy(default_id)
                .map_err(|e| e.to_string())?;
        }

        let restored = snapshot.settings.normalized();
        self.persist_settings(&restored)?;
        self.store_settings(&restored);

        self.db
            .insert_admin_audit(&AdminAuditRow {
                id: new_audit_id(),
                ts_ms: now_ms(),
                actor: actor.to_string(),
                action: "undo_autonomy".to_string(),
                target_type: "governance".to_string(),
                target_id: Some(audit_id.to_string()),
                summary: Some("restored pre-autonomy governance state".to_string()),
                snapshot_json: Some(
                    serde_json::to_string(&serde_json::json!({
                        "restored_settings": restored,
                        "restored_default_guardrail_id": snapshot.default_guardrail_id,
                    }))
                    .map_err(|e| format!("failed to serialize undo snapshot: {e}"))?,
                ),
            })
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    fn key_policy_for(&self, headers: &HeaderMap) -> Option<ApiKeyPolicyRow> {
        let key = caller_credential(headers)?;
        let key_hash = sha256_hex(key.as_bytes());
        match self.db.get_api_key_policy(&key_hash) {
            Ok(row) => row,
            Err(e) => {
                warn!("governance: api key policy lookup failed: {e}");
                None
            }
        }
    }

    /// Trusted stack-internal guardrail override. Fail-closed: an empty or
    /// missing proxy secret means the header is ignored entirely.
    fn trusted_guardrail_override(
        &self,
        headers: &HeaderMap,
        proxy_secret: Option<&str>,
    ) -> Option<(String, GuardrailPolicyRow)> {
        let expected = proxy_secret.map(str::trim).filter(|s| !s.is_empty())?;
        let presented = header_str(headers, PROXY_SECRET_HEADER)?;
        if !ct_eq_bytes(presented.as_bytes(), expected.as_bytes()) {
            return None;
        }
        let requested = header_str(headers, GUARDRAIL_HEADER)?.trim();
        if requested.is_empty() {
            return None;
        }
        let row = self
            .db
            .get_guardrail_policy(requested)
            .ok()
            .flatten()
            .or_else(|| {
                self.db
                    .get_guardrail_policy_by_name(requested)
                    .ok()
                    .flatten()
            });
        if let Some(row) = row {
            if !row.enabled {
                return None;
            }
            return Some((requested.to_string(), row));
        }
        let preset = crate::guardrails::get_preset(requested)?;
        let config_json = serde_json::to_string(&preset.policy).ok()?;
        Some((
            requested.to_string(),
            GuardrailPolicyRow {
                id: format!("preset-{}", preset.id),
                name: preset.id.clone(),
                enabled: true,
                is_default: false,
                log_raw_content: false,
                config_json,
                version: 1,
                created_at: 0,
                updated_at: 0,
            },
        ))
    }

    fn persist_settings(&self, settings: &GovernanceSettings) -> Result<(), String> {
        let json = serde_json::to_string(settings)
            .map_err(|e| format!("failed to serialize governance settings: {e}"))?;
        self.db
            .save_config(GOVERNANCE_SETTINGS_KEY, &json)
            .map_err(|e| e.to_string())
    }

    /// Reads the settings without ever blocking a Tokio worker thread.
    fn locked_settings(&self) -> GovernanceSettings {
        if let Ok(guard) = self.settings.try_read() {
            return guard.clone();
        }
        match runtime_kind() {
            RuntimeKind::None => self.settings.blocking_read().clone(),
            RuntimeKind::MultiThread => {
                tokio::task::block_in_place(|| self.settings.blocking_read().clone())
            }
            // A current-thread runtime has exactly one worker: blocking here
            // would deadlock, so fall back to the persisted snapshot.
            RuntimeKind::CurrentThread => self.persisted_settings(),
        }
    }

    fn store_settings(&self, settings: &GovernanceSettings) {
        if let Ok(mut guard) = self.settings.try_write() {
            *guard = settings.clone();
            return;
        }
        match runtime_kind() {
            RuntimeKind::None => *self.settings.blocking_write() = settings.clone(),
            RuntimeKind::MultiThread => {
                tokio::task::block_in_place(|| *self.settings.blocking_write() = settings.clone())
            }
            // DB is the source of truth and already persisted.
            RuntimeKind::CurrentThread => {}
        }
    }

    fn persisted_settings(&self) -> GovernanceSettings {
        self.db
            .load_config(GOVERNANCE_SETTINGS_KEY)
            .ok()
            .flatten()
            .and_then(|raw| serde_json::from_str::<GovernanceSettings>(&raw).ok())
            .map(GovernanceSettings::normalized)
            .unwrap_or_default()
    }

    fn baseline_policy_id(level: AutonomyLevel) -> Option<&'static str> {
        match level {
            AutonomyLevel::Permissive => None,
            AutonomyLevel::Balanced => Some(BALANCED_POLICY_ID),
            AutonomyLevel::Tight => Some(TIGHT_POLICY_ID),
        }
    }

    fn baseline_policy_name(level: AutonomyLevel) -> Option<&'static str> {
        match level {
            AutonomyLevel::Permissive => None,
            AutonomyLevel::Balanced => Some(BALANCED_POLICY_NAME),
            AutonomyLevel::Tight => Some(TIGHT_POLICY_NAME),
        }
    }

    fn baseline_guardrail_spec(level: AutonomyLevel) -> serde_json::Value {
        match level {
            AutonomyLevel::Permissive => serde_json::json!({
                "policy_id": serde_json::Value::Null,
                "name": serde_json::Value::Null,
                "mode": "observe",
                "default_action": "allow",
                "enabled": false,
                "install": false,
            }),
            AutonomyLevel::Balanced => serde_json::json!({
                "policy_id": BALANCED_POLICY_ID,
                "name": BALANCED_POLICY_NAME,
                "mode": "flag",
                "default_action": "flag",
                "enabled": true,
                "install": true,
            }),
            AutonomyLevel::Tight => serde_json::json!({
                "policy_id": TIGHT_POLICY_ID,
                "name": TIGHT_POLICY_NAME,
                "mode": "block",
                "default_action": "block",
                "enabled": true,
                "install": true,
            }),
        }
    }

    /// Declarative rule spec stored in `guardrail_policies.config_json`.
    fn baseline_config_json(level: AutonomyLevel) -> String {
        let spec = match level {
            AutonomyLevel::Balanced => serde_json::json!({
                "version": 1,
                "mode": "flag",
                "default_action": "flag",
                "rules": [
                    {
                        "id": "pii-essentials",
                        "type": "pii",
                        "stage": "input",
                        "entities": [
                            "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER",
                            "IBAN_CODE", "CREDIT_CARD"
                        ],
                        "action": "mask"
                    },
                    {
                        "id": "secrets",
                        "type": "secret",
                        "stage": "input",
                        "entities": ["SECRET"],
                        "action": "flag"
                    }
                ]
            }),
            AutonomyLevel::Tight => serde_json::json!({
                "version": 1,
                "mode": "block",
                "default_action": "block",
                "cloak": { "enabled": true, "coverage": "strict" },
                "rules": [
                    {
                        "id": "pii-strict",
                        "type": "pii",
                        "stage": "input",
                        "entities": [
                            "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER",
                            "IBAN_CODE", "CREDIT_CARD", "IP_ADDRESS"
                        ],
                        "action": "mask"
                    },
                    {
                        "id": "secrets",
                        "type": "secret",
                        "stage": "input",
                        "entities": ["SECRET"],
                        "action": "block"
                    }
                ]
            }),
            AutonomyLevel::Permissive => serde_json::json!({
                "version": 1,
                "mode": "observe",
                "default_action": "allow",
                "rules": []
            }),
        };
        serde_json::to_string(&spec).unwrap_or_else(|_| "{}".to_string())
    }
}

fn caller_credential(headers: &HeaderMap) -> Option<&str> {
    if let Some(raw) = header_str(headers, "authorization") {
        let raw = raw.trim();
        if raw.len() > 7 && raw[..7].eq_ignore_ascii_case("bearer ") {
            let token = raw[7..].trim();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    header_str(headers, "x-api-key")
        .map(str::trim)
        .filter(|key| !key.is_empty())
}

/// Response headers describing what governance did to a request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SecurityResponseHeaders {
    pub request_id: Option<String>,
    pub guardrail: Option<String>,
    pub cloaked_entities: u32,
    pub cloak_active: bool,
    pub restored_entities: Option<u32>,
    pub cloak_override_refused: bool,
    pub zdr_active: bool,
    pub residency_region: Option<String>,
}

impl SecurityResponseHeaders {
    pub fn from_policy(policy: &ResolvedPolicy, request_id: impl Into<String>) -> Self {
        Self {
            request_id: Some(request_id.into()),
            guardrail: policy.guardrail.as_ref().map(|g| g.name.clone()),
            cloak_active: policy.effective_cloak,
            cloak_override_refused: policy.cloak_override_refused,
            zdr_active: policy.zdr_required,
            residency_region: policy.residency_region.clone(),
            ..Self::default()
        }
    }

    pub fn apply_to_headers(&self, headers: &mut HeaderMap) {
        if let Some(value) = self
            .request_id
            .as_deref()
            .and_then(|v| HeaderValue::from_str(v).ok())
        {
            headers.insert(HeaderName::from_static("x-cascade-request-id"), value);
        }
        if let Some(value) = self
            .guardrail
            .as_deref()
            .and_then(|v| HeaderValue::from_str(v).ok())
        {
            headers.insert(HeaderName::from_static("x-cascade-guardrail"), value);
        }
        if self.cloaked_entities > 0 || self.cloak_active {
            let value = if self.cloaked_entities > 0 {
                self.cloaked_entities.to_string()
            } else {
                "active".to_string()
            };
            if let Ok(value) = HeaderValue::from_str(&value) {
                headers.insert(HeaderName::from_static("x-cascade-cloaked"), value);
            }
        }
        if let Some(restored) = self.restored_entities {
            if let Ok(value) = HeaderValue::from_str(&restored.to_string()) {
                headers.insert(HeaderName::from_static("x-cascade-restored"), value);
            }
        }
        if self.cloak_override_refused {
            headers.insert(
                HeaderName::from_static("x-cascade-cloak-override"),
                HeaderValue::from_static("refused"),
            );
        }
        if self.zdr_active {
            headers.insert(
                HeaderName::from_static("x-cascade-zdr"),
                HeaderValue::from_static("active"),
            );
        }
        if let Some(value) = self
            .residency_region
            .as_deref()
            .and_then(|v| HeaderValue::from_str(v).ok())
        {
            headers.insert(HeaderName::from_static("x-cascade-residency"), value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::ApiKeyPolicyRow;

    fn guardrail(id: &str, name: &str, enabled: bool, is_default: bool) -> GuardrailPolicyRow {
        GuardrailPolicyRow {
            id: id.to_string(),
            name: name.to_string(),
            enabled,
            is_default,
            log_raw_content: false,
            config_json: "{\"mode\":\"flag\"}".to_string(),
            version: 1,
            created_at: 1_000,
            updated_at: 1_000,
        }
    }

    fn key_policy(key: &str, guardrail_id: Option<&str>) -> ApiKeyPolicyRow {
        ApiKeyPolicyRow {
            key_hash: sha256_hex(key.as_bytes()),
            label: Some("test".to_string()),
            guardrail_id: guardrail_id.map(str::to_string),
            firewall_policy_id: None,
            cloak_mode: "inherit".to_string(),
            allow_cloak_opt_out: false,
            allowed_models_json: None,
            residency_region: None,
            zdr_required: false,
            scope: "inference".to_string(),
            updated_at: 1_000,
        }
    }

    fn manager_with(db: Arc<Db>) -> GovernanceManager {
        let cloak_vault = Arc::new(crate::cloaking::CloakSessionVault::new());
        GovernanceManager {
            db,
            master_key: Arc::new(MasterKey::from_bytes([3u8; 32])),
            signing_key: Arc::new(SigningKeyPair::ephemeral()),
            settings: Arc::new(tokio::sync::RwLock::new(GovernanceSettings::default())),
            cloak_vault,
        }
    }

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.insert(
                HeaderName::from_static(name),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        headers
    }

    #[test]
    fn defaults_flow_through_resolution() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = manager_with(db);
        let policy = manager.resolve_for_request(&HeaderMap::new(), None);

        assert!(policy.guardrail.is_none());
        assert!(policy.api_key_policy.is_none());
        assert!(!policy.observe_mode);
        assert!(!policy.effective_cloak);
        assert_eq!(policy.cloak_coverage, CloakCoverage::Essentials);
        assert!(!policy.cloak_override_refused);
        assert!(!policy.zdr_required);
        assert!(policy.residency_region.is_none());
        assert!(policy.allowed_models.is_none());
        assert!(policy.trusted_internal_policy_override.is_none());
    }

    #[test]
    fn settings_apply_to_resolution() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = manager_with(db);
        manager
            .set_settings(GovernanceSettings {
                observe_mode: true,
                cloak_enabled: true,
                cloak_coverage: CloakCoverage::Strict,
                declared_region: Some("EU".to_string()),
                zdr_enabled: true,
                audit_retention_days: 30,
                ..GovernanceSettings::default()
            })
            .unwrap();

        let policy = manager.resolve_for_request(&HeaderMap::new(), None);
        assert!(policy.observe_mode);
        assert!(policy.effective_cloak);
        assert_eq!(policy.cloak_coverage, CloakCoverage::Strict);
        assert!(policy.zdr_required);
        assert_eq!(policy.residency_region.as_deref(), Some("eu"));
    }

    #[test]
    fn guardrail_cascade_prefers_key_attachment_and_never_falls_back_when_disabled() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        db.upsert_guardrail_policy(&guardrail("p-default", "Default", true, true))
            .unwrap();
        db.upsert_guardrail_policy(&guardrail("p-key", "KeyBound", true, false))
            .unwrap();
        db.upsert_guardrail_policy(&guardrail("p-disabled", "Disabled", false, false))
            .unwrap();
        let manager = manager_with(db.clone());

        // No credential -> default guardrail.
        let policy = manager.resolve_for_request(&HeaderMap::new(), None);
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-default")
        );

        // Key attachment wins over the default.
        let mut row = key_policy("sk-test", Some("p-key"));
        db.upsert_api_key_policy(&row).unwrap();
        let auth = headers(&[("authorization", "Bearer sk-test")]);
        let policy = manager.resolve_for_request(&auth, None);
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-key")
        );
        assert_eq!(
            policy.api_key_policy.as_ref().map(|p| p.key_hash.as_str()),
            Some(sha256_hex(b"sk-test").as_str())
        );

        // x-api-key is accepted too.
        let api_key = headers(&[("x-api-key", "sk-test")]);
        let policy = manager.resolve_for_request(&api_key, None);
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-key")
        );

        // A disabled explicit attachment must NOT fall back to the default.
        row.guardrail_id = Some("p-disabled".to_string());
        db.upsert_api_key_policy(&row).unwrap();
        let policy = manager.resolve_for_request(&auth, None);
        assert!(policy.guardrail.is_none());

        // A dangling attachment id falls through to the default.
        row.guardrail_id = Some("p-missing".to_string());
        db.upsert_api_key_policy(&row).unwrap();
        let policy = manager.resolve_for_request(&auth, None);
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-default")
        );
    }

    #[test]
    fn untrusted_guard_policy_header_is_ignored() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        db.upsert_guardrail_policy(&guardrail("p-default", "Default", true, true))
            .unwrap();
        db.upsert_guardrail_policy(&guardrail("p-stack", "StackPolicy", true, false))
            .unwrap();
        let manager = manager_with(db.clone());
        let request = headers(&[("x-cascade-guard-policy", "p-stack")]);

        // No proxy secret configured -> header ignored.
        let policy = manager.resolve_for_request(&request, None);
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-default")
        );
        assert!(policy.trusted_internal_policy_override.is_none());

        // Empty proxy secret -> still ignored.
        let policy = manager.resolve_for_request(&request, Some("   "));
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-default")
        );

        // Wrong secret -> ignored (fail closed).
        let wrong = headers(&[
            ("x-cascade-guard-policy", "p-stack"),
            ("x-knowledge-proxy-secret", "nope"),
        ]);
        let policy = manager.resolve_for_request(&wrong, Some("top-secret"));
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-default")
        );
        assert!(policy.trusted_internal_policy_override.is_none());

        // Matching secret -> override honored.
        let trusted = headers(&[
            ("x-cascade-guard-policy", "p-stack"),
            ("x-knowledge-proxy-secret", "top-secret"),
        ]);
        let policy = manager.resolve_for_request(&trusted, Some("top-secret"));
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-stack")
        );
        assert_eq!(
            policy.trusted_internal_policy_override.as_deref(),
            Some("p-stack")
        );

        // Disabled policy behind a trusted header is ignored.
        db.upsert_guardrail_policy(&guardrail("p-off", "DisabledStack", false, false))
            .unwrap();
        let disabled = headers(&[
            ("x-cascade-guard-policy", "p-off"),
            ("x-knowledge-proxy-secret", "top-secret"),
        ]);
        let policy = manager.resolve_for_request(&disabled, Some("top-secret"));
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-default")
        );
        assert!(policy.trusted_internal_policy_override.is_none());
    }

    #[test]
    fn cloak_opt_out_is_refused_without_permission() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = manager_with(db.clone());
        manager
            .set_settings(GovernanceSettings {
                cloak_enabled: true,
                ..GovernanceSettings::default()
            })
            .unwrap();
        let off = headers(&[("x-cascade-cloak", "OFF")]);

        // Globally enabled cloak cannot be turned off by an unprivileged caller.
        let policy = manager.resolve_for_request(&off, None);
        assert!(policy.effective_cloak);
        assert!(policy.cloak_override_refused);

        // A privileged key may opt out.
        let mut row = key_policy("sk-optout", None);
        row.allow_cloak_opt_out = true;
        db.upsert_api_key_policy(&row).unwrap();
        let auth_off = headers(&[
            ("authorization", "Bearer sk-optout"),
            ("x-cascade-cloak", "off"),
        ]);
        let policy = manager.resolve_for_request(&auth_off, None);
        assert!(!policy.effective_cloak);
        assert!(!policy.cloak_override_refused);

        // Key mode "on" cannot be turned off without opt-out permission.
        let mut strict = key_policy("sk-on", None);
        strict.cloak_mode = "on".to_string();
        db.upsert_api_key_policy(&strict).unwrap();
        let on_off = headers(&[
            ("authorization", "Bearer sk-on"),
            ("x-cascade-cloak", "off"),
        ]);
        let policy = manager.resolve_for_request(&on_off, None);
        assert!(policy.effective_cloak);
        assert!(policy.cloak_override_refused);

        // Explicit "on" always enables cloak.
        let on = headers(&[("x-cascade-cloak", "on")]);
        let policy = manager.resolve_for_request(&on, None);
        assert!(policy.effective_cloak);
        assert!(!policy.cloak_override_refused);

        // Cloak disabled globally with no key mode: "off" is a no-op, not a
        // refusal.
        manager.set_settings(GovernanceSettings::default()).unwrap();
        let policy = manager.resolve_for_request(&off, None);
        assert!(!policy.effective_cloak);
        assert!(!policy.cloak_override_refused);
    }

    #[test]
    fn autonomy_simulation_is_deterministic_and_reflects_level() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = manager_with(db);
        manager
            .set_settings(GovernanceSettings {
                audit_retention_days: 45,
                ..GovernanceSettings::default()
            })
            .unwrap();

        let first = manager.simulate_autonomy(AutonomyLevel::Tight);
        let second = manager.simulate_autonomy(AutonomyLevel::Tight);
        assert_eq!(first, second);
        assert_eq!(first["current_settings"]["audit_retention_days"], 45);
        assert_eq!(first["target_settings"]["autonomy_level"], "tight");
        assert_eq!(first["target_settings"]["cloak_enabled"], true);
        assert_eq!(first["target_settings"]["observe_mode"], false);
        assert_eq!(
            first["guardrail_to_install_or_activate"]["name"],
            "tight-guard"
        );

        let permissive = manager.simulate_autonomy(AutonomyLevel::Permissive);
        assert_eq!(permissive["target_settings"]["observe_mode"], true);
        assert_eq!(
            permissive["target_settings"]["autonomy_level"],
            "permissive"
        );
        assert!(permissive["summary"].as_str().is_some());
        // Simulation must not mutate anything.
        assert_eq!(manager.get_settings().audit_retention_days, 45);
    }

    #[test]
    fn apply_and_undo_autonomy_restores_exact_prior_state() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        db.upsert_guardrail_policy(&guardrail("p-prior", "PriorDefault", true, true))
            .unwrap();
        let manager = manager_with(db.clone());
        let start = manager.get_settings();

        // Tight creates tight-guard (block mode) and makes it the default.
        let audit_id = manager
            .apply_autonomy("admin", AutonomyLevel::Tight)
            .unwrap();
        let applied = manager.get_settings();
        assert_eq!(applied.autonomy_level.as_deref(), Some("tight"));
        assert!(applied.cloak_enabled);
        assert!(!applied.observe_mode);
        let active = db.get_default_guardrail_policy().unwrap().unwrap();
        assert_eq!(active.name, "tight-guard");
        assert!(active.enabled);
        assert!(active.config_json.contains("\"mode\":\"block\""));
        let audit = db.get_admin_audit(&audit_id).unwrap().unwrap();
        assert_eq!(audit.action, "apply_autonomy");
        assert_eq!(audit.target_type, "governance");
        assert_eq!(audit.actor, "admin");

        manager.undo_autonomy("admin", &audit_id).unwrap();
        assert_eq!(manager.get_settings(), start);
        assert_eq!(
            db.get_default_guardrail_policy().unwrap().unwrap().id,
            "p-prior"
        );
        assert!(db.get_guardrail_policy("autonomy-tight").unwrap().is_none());
        let undo = db.list_admin_audit(1).unwrap();
        assert_eq!(undo[0].action, "undo_autonomy");
        assert_eq!(undo[0].target_id.as_deref(), Some(audit_id.as_str()));
    }

    #[test]
    fn undo_restores_pre_existing_baseline_guardrail() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        db.upsert_guardrail_policy(&guardrail("p-prior", "PriorDefault", true, true))
            .unwrap();
        // Pre-existing, non-default balanced-guard that apply() must not destroy.
        db.upsert_guardrail_policy(&guardrail("custom-id", "balanced-guard", true, false))
            .unwrap();
        let manager = manager_with(db.clone());

        let audit_id = manager
            .apply_autonomy("admin", AutonomyLevel::Balanced)
            .unwrap();
        let active = db.get_default_guardrail_policy().unwrap().unwrap();
        assert_eq!(active.id, "custom-id");
        assert_eq!(active.version, 2);

        manager.undo_autonomy("admin", &audit_id).unwrap();
        let restored = db.get_guardrail_policy("custom-id").unwrap().unwrap();
        assert_eq!(restored.version, 1);
        assert!(!restored.is_default);
        assert_eq!(
            db.get_default_guardrail_policy().unwrap().unwrap().id,
            "p-prior"
        );
    }

    #[test]
    fn permissive_disables_default_and_undo_reenables_it() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        db.upsert_guardrail_policy(&guardrail("p-prior", "PriorDefault", true, true))
            .unwrap();
        let manager = manager_with(db.clone());

        let audit_id = manager
            .apply_autonomy("admin", AutonomyLevel::Permissive)
            .unwrap();
        assert!(manager.get_settings().observe_mode);
        assert!(db.get_default_guardrail_policy().unwrap().is_none());
        assert!(!db.get_guardrail_policy("p-prior").unwrap().unwrap().enabled);

        manager.undo_autonomy("admin", &audit_id).unwrap();
        let restored = db.get_default_guardrail_policy().unwrap().unwrap();
        assert_eq!(restored.id, "p-prior");
        assert!(restored.enabled);
        assert!(!manager.get_settings().observe_mode);
    }

    #[test]
    fn undo_rejects_unknown_or_foreign_audit_rows() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = manager_with(db.clone());
        assert!(manager.undo_autonomy("admin", "missing").is_err());

        db.insert_admin_audit(&AdminAuditRow {
            id: "other".to_string(),
            ts_ms: 1,
            actor: "admin".to_string(),
            action: "policy.create".to_string(),
            target_type: "guardrail_policy".to_string(),
            target_id: None,
            summary: None,
            snapshot_json: None,
        })
        .unwrap();
        assert!(manager.undo_autonomy("admin", "other").is_err());
    }

    #[test]
    fn settings_validation_clamps_and_rejects_unknown_values() {
        let settings = GovernanceSettings {
            audit_retention_days: 0,
            declared_region: Some("  MARS ".to_string()),
            autonomy_level: Some("Relaxed".to_string()),
            ..GovernanceSettings::default()
        }
        .normalized();
        assert_eq!(settings.audit_retention_days, 1);
        assert!(settings.declared_region.is_none());
        assert!(settings.autonomy_level.is_none());

        let settings = GovernanceSettings {
            audit_retention_days: 10_000,
            declared_region: Some(" DACH ".to_string()),
            autonomy_level: Some("TIGHT".to_string()),
            ..GovernanceSettings::default()
        }
        .normalized();
        assert_eq!(settings.audit_retention_days, 180);
        assert_eq!(settings.declared_region.as_deref(), Some("dach"));
        assert_eq!(settings.autonomy_level.as_deref(), Some("tight"));

        // Defaults are already valid.
        let defaults = GovernanceSettings::default();
        assert_eq!(defaults.audit_retention_days, 90);
        assert_eq!(defaults, defaults.clone().normalized());
    }

    #[test]
    fn update_settings_persists_and_reloads() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = manager_with(db.clone());
        manager
            .set_settings(GovernanceSettings {
                cloak_enabled: true,
                audit_retention_days: 500,
                ..GovernanceSettings::default()
            })
            .unwrap();

        let stored = db.load_config(GOVERNANCE_SETTINGS_KEY).unwrap().unwrap();
        let parsed: GovernanceSettings = serde_json::from_str(&stored).unwrap();
        assert!(parsed.cloak_enabled);
        assert_eq!(parsed.audit_retention_days, 180);

        let config = AppConfig::from_env();
        let reloaded = GovernanceManager::new(db.clone(), &config);
        assert!(reloaded.get_settings().cloak_enabled);
        assert_eq!(reloaded.get_settings().audit_retention_days, 180);

        // Missing keys in a persisted blob fall back to defaults.
        db.save_config(GOVERNANCE_SETTINGS_KEY, "{\"cloak_enabled\":true}")
            .unwrap();
        let partial = manager.persisted_settings();
        assert!(partial.cloak_enabled);
        assert_eq!(partial.audit_retention_days, 90);
    }

    #[test]
    fn new_applies_env_baseline_only_when_nothing_is_persisted() {
        let mut config = AppConfig::from_env();
        config.guard_default_autonomy = Some("balanced".to_string());
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = GovernanceManager::new(db.clone(), &config);
        assert_eq!(
            manager.get_settings().autonomy_level.as_deref(),
            Some("balanced")
        );

        // Once persisted, the env seed is ignored.
        let mut config = AppConfig::from_env();
        config.guard_default_autonomy = Some("tight".to_string());
        let manager = GovernanceManager::new(db, &config);
        assert_eq!(
            manager.get_settings().autonomy_level.as_deref(),
            Some("balanced")
        );
    }

    #[test]
    fn security_response_headers_are_attached_selectively() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        let manager = manager_with(db);
        let policy = manager.resolve_for_request(&HeaderMap::new(), None);

        let mut response = HeaderMap::new();
        SecurityResponseHeaders::from_policy(&policy, "req-123").apply_to_headers(&mut response);
        assert_eq!(response.get("x-cascade-request-id").unwrap(), "req-123");
        assert!(response.get("x-cascade-guardrail").is_none());
        assert!(response.get("x-cascade-cloaked").is_none());
        assert!(response.get("x-cascade-zdr").is_none());
        assert!(response.get("x-cascade-residency").is_none());

        let mut full = HeaderMap::new();
        SecurityResponseHeaders {
            request_id: Some("req-9".to_string()),
            guardrail: Some("tight-guard".to_string()),
            cloaked_entities: 3,
            cloak_active: true,
            restored_entities: Some(2),
            cloak_override_refused: true,
            zdr_active: true,
            residency_region: Some("eu".to_string()),
        }
        .apply_to_headers(&mut full);
        assert_eq!(full.get("x-cascade-guardrail").unwrap(), "tight-guard");
        assert_eq!(full.get("x-cascade-cloaked").unwrap(), "3");
        assert_eq!(full.get("x-cascade-restored").unwrap(), "2");
        assert_eq!(full.get("x-cascade-cloak-override").unwrap(), "refused");
        assert_eq!(full.get("x-cascade-zdr").unwrap(), "active");
        assert_eq!(full.get("x-cascade-residency").unwrap(), "eu");

        // Cloak active without entity counts still advertises the state.
        let mut cloak_only = HeaderMap::new();
        SecurityResponseHeaders {
            cloak_active: true,
            ..SecurityResponseHeaders::default()
        }
        .apply_to_headers(&mut cloak_only);
        assert_eq!(cloak_only.get("x-cascade-cloaked").unwrap(), "active");
        assert!(cloak_only.get("x-cascade-request-id").is_none());
    }

    #[tokio::test]
    async fn sync_helpers_do_not_block_inside_tokio_runtime() {
        let db = Arc::new(Db::new_in_memory().unwrap());
        db.upsert_guardrail_policy(&guardrail("p-prior", "PriorDefault", true, true))
            .unwrap();
        let manager = manager_with(db.clone());

        // Reading, resolving and simulating from inside an async runtime must
        // not panic (current-thread flavor: blocking_read would deadlock).
        assert_eq!(manager.get_settings(), GovernanceSettings::default());
        let policy = manager.resolve_for_request(&HeaderMap::new(), None);
        assert_eq!(
            policy.guardrail.as_ref().map(|g| g.id.as_str()),
            Some("p-prior")
        );
        assert_eq!(
            manager.simulate_autonomy(AutonomyLevel::Balanced)["level"],
            "balanced"
        );

        let audit_id = manager
            .apply_autonomy("admin", AutonomyLevel::Tight)
            .unwrap();
        assert_eq!(
            manager.get_settings().autonomy_level.as_deref(),
            Some("tight")
        );
        manager.undo_autonomy("admin", &audit_id).unwrap();
        assert_eq!(manager.get_settings(), GovernanceSettings::default());

        // Async accessors stay consistent with the sync snapshot.
        let async_settings = manager
            .update_settings(GovernanceSettings {
                observe_mode: true,
                ..GovernanceSettings::default()
            })
            .await
            .unwrap();
        assert!(async_settings.observe_mode);
        assert_eq!(manager.settings_async().await, async_settings);
        assert_eq!(manager.get_settings(), async_settings);
    }
}

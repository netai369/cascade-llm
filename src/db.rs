use rusqlite::{params, Connection, OptionalExtension};
use std::sync::{Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};
use tracing::info;

use crate::registry::{RegisterUpstreamRequest, UpstreamNode};
use crate::types::ProviderConfig;
use crate::usage::UsageEvent;
use serde::{Deserialize, Serialize};

#[allow(dead_code)]
#[derive(Debug)]
pub struct Db {
    conn: Mutex<Connection>,
    db_path: Option<String>,
}

#[allow(dead_code)]
impl Db {
    pub fn new(db_path: &str) -> Result<Self, rusqlite::Error> {
        let conn = Connection::open(db_path)?;
        let db = Self {
            conn: Mutex::new(conn),
            db_path: Some(db_path.to_string()),
        };
        db.init_tables()?;
        Ok(db)
    }

    pub fn new_in_memory() -> Result<Self, rusqlite::Error> {
        let conn = Connection::open_in_memory()?;
        let db = Self {
            conn: Mutex::new(conn),
            db_path: None,
        };
        db.init_tables()?;
        Ok(db)
    }

    pub fn db_path(&self) -> Option<&str> {
        self.db_path.as_deref()
    }

    /// Acquires the SQLite connection lock, recovering from poison so a panic
    /// in one caller never brings down the entire gateway.
    fn conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn now_secs() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64
    }

    fn init_tables(&self) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS metrics_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                labels TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON metrics_history(timestamp);
            CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics_history(metric_name);
            CREATE TABLE IF NOT EXISTS providers (
                id TEXT PRIMARY KEY,
                config TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS upstreams (
                id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                config TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_upstreams_role ON upstreams(role);
            CREATE TABLE IF NOT EXISTS local_launches (
                id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                config TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_local_launches_role ON local_launches(role);
            CREATE TABLE IF NOT EXISTS usage_events (
                id TEXT PRIMARY KEY,
                ts_ms INTEGER NOT NULL,
                kind TEXT NOT NULL,
                route TEXT NOT NULL,
                model TEXT NOT NULL,
                tenant_id TEXT,
                user_id TEXT,
                source TEXT,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                audio_seconds REAL NOT NULL DEFAULT 0,
                characters INTEGER NOT NULL DEFAULT 0,
                images INTEGER NOT NULL DEFAULT 0,
                estimated INTEGER NOT NULL DEFAULT 0,
                metered_upstream INTEGER NOT NULL DEFAULT 0,
                status INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                delivered INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_events(ts_ms);
            CREATE INDEX IF NOT EXISTS idx_usage_undelivered ON usage_events(delivered, ts_ms);
            CREATE TABLE IF NOT EXISTS guardrail_policies (
                id TEXT PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                is_default INTEGER NOT NULL DEFAULT 0,
                log_raw_content INTEGER NOT NULL DEFAULT 0,
                config_json TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS guardrail_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                policy_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                config_json TEXT NOT NULL,
                changed_by TEXT,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_guardrail_versions_policy ON guardrail_versions(policy_id, version);
            CREATE TABLE IF NOT EXISTS guardrail_matches (
                id TEXT PRIMARY KEY,
                ts_ms INTEGER NOT NULL,
                request_id TEXT,
                policy_id TEXT,
                rule_id TEXT,
                rule_type TEXT NOT NULL,
                stage TEXT NOT NULL,
                action TEXT NOT NULL,
                detail TEXT NOT NULL,
                matched_text TEXT,
                false_positive INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_guardrail_matches_ts ON guardrail_matches(ts_ms);
            CREATE TABLE IF NOT EXISTS firewall_policies (
                id TEXT PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                is_default INTEGER NOT NULL DEFAULT 0,
                default_verdict TEXT NOT NULL DEFAULT 'audit',
                shadow_mode INTEGER NOT NULL DEFAULT 0,
                config_json TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS firewall_rules (
                id TEXT PRIMARY KEY,
                policy_id TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 100,
                label TEXT NOT NULL,
                stage TEXT,
                tool_name_glob TEXT NOT NULL,
                skill_name_glob TEXT,
                verdict TEXT NOT NULL,
                config_json TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_firewall_rules_policy ON firewall_rules(policy_id, priority, id);
            CREATE TABLE IF NOT EXISTS firewall_events (
                id TEXT PRIMARY KEY,
                ts_ms INTEGER NOT NULL,
                request_id TEXT,
                run_id TEXT,
                session_id TEXT,
                policy_id TEXT,
                rule_id TEXT,
                surface TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                verdict TEXT NOT NULL,
                reason TEXT,
                metadata_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_firewall_events_ts ON firewall_events(ts_ms);
            CREATE TABLE IF NOT EXISTS firewall_approvals (
                id TEXT PRIMARY KEY,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                status TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                args_hash TEXT NOT NULL,
                rule_id TEXT,
                token_hash TEXT,
                resolved_by TEXT,
                resolved_at INTEGER,
                note TEXT
            );
            CREATE TABLE IF NOT EXISTS mcp_servers (
                id TEXT PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                endpoint TEXT NOT NULL,
                auth_mode TEXT NOT NULL DEFAULT 'none',
                auth_encrypted TEXT,
                enabled INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'ok',
                last_checked_at INTEGER,
                tools_json TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS skill_manifests (
                id TEXT PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                risk_score INTEGER NOT NULL DEFAULT 0,
                risk_band TEXT NOT NULL DEFAULT 'low',
                mode TEXT NOT NULL DEFAULT 'allow',
                findings_json TEXT,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS api_key_policies (
                key_hash TEXT PRIMARY KEY,
                label TEXT,
                guardrail_id TEXT,
                firewall_policy_id TEXT,
                cloak_mode TEXT NOT NULL DEFAULT 'inherit',
                allow_cloak_opt_out INTEGER NOT NULL DEFAULT 0,
                allowed_models_json TEXT,
                residency_region TEXT,
                zdr_required INTEGER NOT NULL DEFAULT 0,
                scope TEXT NOT NULL DEFAULT 'inference',
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS compliance_reports (
                id TEXT PRIMARY KEY,
                framework TEXT NOT NULL,
                declared_region TEXT,
                period_start INTEGER NOT NULL,
                period_end INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                signature_b64 TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS admin_audit_log (
                id TEXT PRIMARY KEY,
                ts_ms INTEGER NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target_type TEXT NOT NULL,
                target_id TEXT,
                summary TEXT,
                snapshot_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_admin_audit_ts ON admin_audit_log(ts_ms);
            ",
        )?;
        Ok(())
    }

    pub fn save_config(&self, key: &str, value: &str) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        let now = Self::now_secs();
        conn.execute(
            "INSERT OR REPLACE INTO config (key, value, updated_at) VALUES (?1, ?2, ?3)",
            params![key, value, now],
        )?;
        Ok(())
    }

    pub fn load_config(&self, key: &str) -> Result<Option<String>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare("SELECT value FROM config WHERE key = ?1")?;
        let mut rows = stmt.query_map(params![key], |row| row.get::<_, String>(0))?;
        match rows.next() {
            Some(Ok(val)) => Ok(Some(val)),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }

    pub fn record_metric(
        &self,
        name: &str,
        value: f64,
        labels: Option<&str>,
    ) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        let now = Self::now_secs();
        conn.execute(
            "INSERT INTO metrics_history (timestamp, metric_name, metric_value, labels) VALUES (?1, ?2, ?3, ?4)",
            params![now, name, value, labels],
        )?;
        Ok(())
    }

    pub fn query_metrics(
        &self,
        name: &str,
        since_secs: u64,
    ) -> Result<Vec<(i64, f64)>, rusqlite::Error> {
        let conn = self.conn();
        let now = Self::now_secs();
        let since = now - since_secs as i64;
        let mut stmt = conn.prepare(
            "SELECT timestamp, metric_value FROM metrics_history WHERE metric_name = ?1 AND timestamp >= ?2 ORDER BY timestamp",
        )?;
        let rows = stmt.query_map(params![name, since], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, f64>(1)?))
        })?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn cleanup_old_metrics(&self, retention_secs: u64) -> Result<usize, rusqlite::Error> {
        let conn = self.conn();
        let now = Self::now_secs();
        let cutoff = now - retention_secs as i64;
        let deleted = conn.execute(
            "DELETE FROM metrics_history WHERE timestamp < ?1",
            params![cutoff],
        )?;
        if deleted > 0 {
            info!("Cleaned up {} old metric records (48h retention)", deleted);
        }
        Ok(deleted)
    }

    pub fn save_provider(&self, provider: &ProviderConfig) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        let now = Self::now_secs();
        let json = serde_json::to_string(provider)
            .map_err(|e| rusqlite::Error::InvalidParameterName(e.to_string()))?;
        conn.execute(
            "INSERT OR REPLACE INTO providers (id, config, updated_at) VALUES (?1, ?2, ?3)",
            params![provider.id, json, now],
        )?;
        Ok(())
    }

    pub fn delete_provider(&self, id: &str) {
        let conn = self.conn();
        let _ = conn.execute("DELETE FROM providers WHERE id = ?1", params![id]);
    }

    pub fn load_providers(&self) -> Result<Vec<ProviderConfig>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare("SELECT config FROM providers")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut providers = Vec::new();
        for json in rows.flatten() {
            if let Ok(provider) = serde_json::from_str::<ProviderConfig>(&json) {
                providers.push(provider);
            }
        }
        Ok(providers)
    }

    /// Persist the user-managed dynamic registry. Health/latency are runtime
    /// observations and are deliberately reset on restore; endpoint identity,
    /// role, credentials and activation settings survive gateway restarts.
    pub fn save_upstreams(&self, nodes: &[UpstreamNode]) -> Result<(), rusqlite::Error> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM upstreams", [])?;
        let now = Self::now_secs();
        for node in nodes {
            let stored = StoredUpstream::from(node);
            let json = serde_json::to_string(&stored)
                .map_err(|e| rusqlite::Error::InvalidParameterName(e.to_string()))?;
            tx.execute(
                "INSERT INTO upstreams (id, role, config, updated_at) VALUES (?1, ?2, ?3, ?4)",
                params![node.id, node.role, json, now],
            )?;
        }
        tx.commit()
    }

    pub fn load_upstreams(
        &self,
    ) -> Result<Vec<(String, RegisterUpstreamRequest)>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare("SELECT role, config FROM upstreams ORDER BY role, id")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut result = Vec::new();
        for row in rows {
            let (role, json) = row?;
            if let Ok(stored) = serde_json::from_str::<StoredUpstream>(&json) {
                result.push((role, stored.into_request()));
            }
        }
        Ok(result)
    }

    pub fn save_local_launch(
        &self,
        id: &str,
        role: &str,
        config: &StoredLocalLaunch,
    ) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        let now = Self::now_secs();
        let json = serde_json::to_string(config)
            .map_err(|e| rusqlite::Error::InvalidParameterName(e.to_string()))?;
        conn.execute(
            "INSERT OR REPLACE INTO local_launches (id, role, config, updated_at) VALUES (?1, ?2, ?3, ?4)",
            params![id, role, json, now],
        )?;
        Ok(())
    }

    pub fn load_local_launches(&self) -> Result<Vec<(String, StoredLocalLaunch)>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt =
            conn.prepare("SELECT id, config FROM local_launches ORDER BY updated_at DESC")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, json) = row?;
            if let Ok(cfg) = serde_json::from_str::<StoredLocalLaunch>(&json) {
                out.push((id, cfg));
            }
        }
        Ok(out)
    }

    pub fn delete_local_launch(&self, id: &str) {
        let conn = self.conn();
        let _ = conn.execute("DELETE FROM local_launches WHERE id = ?1", params![id]);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardrailPolicyRow {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub is_default: bool,
    pub log_raw_content: bool,
    pub config_json: String,
    pub version: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardrailVersionRow {
    pub id: i64,
    pub policy_id: String,
    pub version: i64,
    pub config_json: String,
    pub changed_by: Option<String>,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardrailMatchRow {
    pub id: String,
    pub ts_ms: i64,
    pub request_id: Option<String>,
    pub policy_id: Option<String>,
    pub rule_id: Option<String>,
    pub rule_type: String,
    pub stage: String,
    pub action: String,
    pub detail: String,
    pub matched_text: Option<String>,
    pub false_positive: bool,
    pub latency_ms: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GuardrailMatchFilter {
    pub policy_id: Option<String>,
    pub rule_type: Option<String>,
    pub action: Option<String>,
    pub stage: Option<String>,
    pub since_ms: Option<i64>,
    pub limit: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyPolicyRow {
    pub key_hash: String,
    pub label: Option<String>,
    pub guardrail_id: Option<String>,
    pub firewall_policy_id: Option<String>,
    pub cloak_mode: String,
    pub allow_cloak_opt_out: bool,
    pub allowed_models_json: Option<String>,
    pub residency_region: Option<String>,
    pub zdr_required: bool,
    pub scope: String,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdminAuditRow {
    pub id: String,
    pub ts_ms: i64,
    pub actor: String,
    pub action: String,
    pub target_type: String,
    pub target_id: Option<String>,
    pub summary: Option<String>,
    pub snapshot_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewallPolicyRow {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub is_default: bool,
    pub default_verdict: String,
    pub shadow_mode: bool,
    pub config_json: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewallRuleRow {
    pub id: String,
    pub policy_id: String,
    pub priority: i64,
    pub label: String,
    pub stage: Option<String>,
    pub tool_name_glob: String,
    pub skill_name_glob: Option<String>,
    pub verdict: String,
    pub config_json: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewallEventRow {
    pub id: String,
    pub ts_ms: i64,
    pub request_id: Option<String>,
    pub run_id: Option<String>,
    pub session_id: Option<String>,
    pub policy_id: Option<String>,
    pub rule_id: Option<String>,
    pub surface: String,
    pub tool_name: String,
    pub verdict: String,
    pub reason: Option<String>,
    pub metadata_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewallApprovalRow {
    pub id: String,
    pub created_at: i64,
    pub expires_at: i64,
    pub status: String,
    pub tool_name: String,
    pub args_hash: String,
    pub rule_id: Option<String>,
    pub token_hash: Option<String>,
    pub resolved_by: Option<String>,
    pub resolved_at: Option<i64>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerRow {
    pub id: String,
    pub name: String,
    pub endpoint: String,
    pub auth_mode: String,
    #[serde(default, skip_serializing)]
    pub auth_encrypted: Option<String>,
    pub enabled: bool,
    pub status: String,
    pub last_checked_at: Option<i64>,
    pub tools_json: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillManifestRow {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub source: String,
    pub manifest_json: String,
    pub risk_score: i64,
    pub risk_band: String,
    pub mode: String,
    pub findings_json: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComplianceReportRow {
    pub id: String,
    pub framework: String,
    pub declared_region: Option<String>,
    pub period_start: i64,
    pub period_end: i64,
    pub sha256: String,
    pub signature_b64: String,
    pub payload_json: String,
    pub created_at: i64,
}

fn guardrail_policy_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<GuardrailPolicyRow> {
    Ok(GuardrailPolicyRow {
        id: row.get(0)?,
        name: row.get(1)?,
        enabled: row.get::<_, i64>(2)? != 0,
        is_default: row.get::<_, i64>(3)? != 0,
        log_raw_content: row.get::<_, i64>(4)? != 0,
        config_json: row.get(5)?,
        version: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

fn guardrail_version_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<GuardrailVersionRow> {
    Ok(GuardrailVersionRow {
        id: row.get(0)?,
        policy_id: row.get(1)?,
        version: row.get(2)?,
        config_json: row.get(3)?,
        changed_by: row.get(4)?,
        created_at: row.get(5)?,
    })
}

fn guardrail_match_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<GuardrailMatchRow> {
    Ok(GuardrailMatchRow {
        id: row.get(0)?,
        ts_ms: row.get(1)?,
        request_id: row.get(2)?,
        policy_id: row.get(3)?,
        rule_id: row.get(4)?,
        rule_type: row.get(5)?,
        stage: row.get(6)?,
        action: row.get(7)?,
        detail: row.get(8)?,
        matched_text: row.get(9)?,
        false_positive: row.get::<_, i64>(10)? != 0,
        latency_ms: row.get(11)?,
    })
}

fn api_key_policy_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ApiKeyPolicyRow> {
    Ok(ApiKeyPolicyRow {
        key_hash: row.get(0)?,
        label: row.get(1)?,
        guardrail_id: row.get(2)?,
        firewall_policy_id: row.get(3)?,
        cloak_mode: row.get(4)?,
        allow_cloak_opt_out: row.get::<_, i64>(5)? != 0,
        allowed_models_json: row.get(6)?,
        residency_region: row.get(7)?,
        zdr_required: row.get::<_, i64>(8)? != 0,
        scope: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

fn admin_audit_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<AdminAuditRow> {
    Ok(AdminAuditRow {
        id: row.get(0)?,
        ts_ms: row.get(1)?,
        actor: row.get(2)?,
        action: row.get(3)?,
        target_type: row.get(4)?,
        target_id: row.get(5)?,
        summary: row.get(6)?,
        snapshot_json: row.get(7)?,
    })
}

fn firewall_policy_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FirewallPolicyRow> {
    Ok(FirewallPolicyRow {
        id: row.get(0)?,
        name: row.get(1)?,
        enabled: row.get::<_, i64>(2)? != 0,
        is_default: row.get::<_, i64>(3)? != 0,
        default_verdict: row.get(4)?,
        shadow_mode: row.get::<_, i64>(5)? != 0,
        config_json: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

fn firewall_rule_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FirewallRuleRow> {
    Ok(FirewallRuleRow {
        id: row.get(0)?,
        policy_id: row.get(1)?,
        priority: row.get(2)?,
        label: row.get(3)?,
        stage: row.get(4)?,
        tool_name_glob: row.get(5)?,
        skill_name_glob: row.get(6)?,
        verdict: row.get(7)?,
        config_json: row.get(8)?,
        created_at: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

fn firewall_event_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FirewallEventRow> {
    Ok(FirewallEventRow {
        id: row.get(0)?,
        ts_ms: row.get(1)?,
        request_id: row.get(2)?,
        run_id: row.get(3)?,
        session_id: row.get(4)?,
        policy_id: row.get(5)?,
        rule_id: row.get(6)?,
        surface: row.get(7)?,
        tool_name: row.get(8)?,
        verdict: row.get(9)?,
        reason: row.get(10)?,
        metadata_json: row.get(11)?,
    })
}

fn firewall_approval_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FirewallApprovalRow> {
    Ok(FirewallApprovalRow {
        id: row.get(0)?,
        created_at: row.get(1)?,
        expires_at: row.get(2)?,
        status: row.get(3)?,
        tool_name: row.get(4)?,
        args_hash: row.get(5)?,
        rule_id: row.get(6)?,
        token_hash: row.get(7)?,
        resolved_by: row.get(8)?,
        resolved_at: row.get(9)?,
        note: row.get(10)?,
    })
}

fn mcp_server_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<McpServerRow> {
    Ok(McpServerRow {
        id: row.get(0)?,
        name: row.get(1)?,
        endpoint: row.get(2)?,
        auth_mode: row.get(3)?,
        auth_encrypted: row.get(4)?,
        enabled: row.get::<_, i64>(5)? != 0,
        status: row.get(6)?,
        last_checked_at: row.get(7)?,
        tools_json: row.get(8)?,
        created_at: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

fn skill_manifest_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<SkillManifestRow> {
    Ok(SkillManifestRow {
        id: row.get(0)?,
        name: row.get(1)?,
        kind: row.get(2)?,
        source: row.get(3)?,
        manifest_json: row.get(4)?,
        risk_score: row.get(5)?,
        risk_band: row.get(6)?,
        mode: row.get(7)?,
        findings_json: row.get(8)?,
        created_at: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

fn compliance_report_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ComplianceReportRow> {
    Ok(ComplianceReportRow {
        id: row.get(0)?,
        framework: row.get(1)?,
        declared_region: row.get(2)?,
        period_start: row.get(3)?,
        period_end: row.get(4)?,
        sha256: row.get(5)?,
        signature_b64: row.get(6)?,
        payload_json: row.get(7)?,
        created_at: row.get(8)?,
    })
}

fn grouped_match_counts(
    conn: &Connection,
    column: &str,
    since_ms: i64,
) -> rusqlite::Result<serde_json::Value> {
    let sql = format!(
        "SELECT {column}, COUNT(*) FROM guardrail_matches WHERE ts_ms >= ?1 \
         GROUP BY {column} ORDER BY {column}"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![since_ms], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
    })?;
    let mut counts = serde_json::Map::new();
    for row in rows {
        let (key, count) = row?;
        counts.insert(key, serde_json::json!(count));
    }
    Ok(serde_json::Value::Object(counts))
}

/// Governance persistence for guardrails, API-key policy, and admin audit.
#[allow(dead_code)]
impl Db {
    pub fn upsert_guardrail_policy(&self, row: &GuardrailPolicyRow) -> Result<(), rusqlite::Error> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        if row.is_default {
            tx.execute("UPDATE guardrail_policies SET is_default = 0", [])?;
        }
        tx.execute(
            "INSERT INTO guardrail_policies (
                id, name, enabled, is_default, log_raw_content, config_json,
                version, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                enabled = excluded.enabled,
                is_default = excluded.is_default,
                log_raw_content = excluded.log_raw_content,
                config_json = excluded.config_json,
                version = excluded.version,
                updated_at = excluded.updated_at",
            params![
                row.id,
                row.name,
                row.enabled as i64,
                row.is_default as i64,
                row.log_raw_content as i64,
                row.config_json,
                row.version,
                row.created_at,
                row.updated_at,
            ],
        )?;
        tx.commit()
    }

    pub fn get_guardrail_policy(
        &self,
        id: &str,
    ) -> Result<Option<GuardrailPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, name, enabled, is_default, log_raw_content, config_json,
                    version, created_at, updated_at
             FROM guardrail_policies WHERE id = ?1",
            params![id],
            guardrail_policy_from_row,
        )
        .optional()
    }

    pub fn get_guardrail_policy_by_name(
        &self,
        name: &str,
    ) -> Result<Option<GuardrailPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, name, enabled, is_default, log_raw_content, config_json,
                    version, created_at, updated_at
             FROM guardrail_policies WHERE name = ?1",
            params![name],
            guardrail_policy_from_row,
        )
        .optional()
    }

    pub fn get_default_guardrail_policy(
        &self,
    ) -> Result<Option<GuardrailPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, name, enabled, is_default, log_raw_content, config_json,
                    version, created_at, updated_at
             FROM guardrail_policies WHERE is_default = 1 AND enabled = 1 LIMIT 1",
            [],
            guardrail_policy_from_row,
        )
        .optional()
    }

    pub fn list_guardrail_policies(&self) -> Result<Vec<GuardrailPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, name, enabled, is_default, log_raw_content, config_json,
                    version, created_at, updated_at
             FROM guardrail_policies ORDER BY name",
        )?;
        let rows = stmt.query_map([], guardrail_policy_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn delete_guardrail_policy(&self, id: &str) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let deleted = conn.execute("DELETE FROM guardrail_policies WHERE id = ?1", params![id])?;
        Ok(deleted > 0)
    }

    pub fn set_default_guardrail_policy(&self, id: &str) -> Result<bool, rusqlite::Error> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute("UPDATE guardrail_policies SET is_default = 0", [])?;
        let updated = tx.execute(
            "UPDATE guardrail_policies SET is_default = 1 WHERE id = ?1",
            params![id],
        )?;
        if updated > 0 {
            tx.commit()?;
            Ok(true)
        } else {
            tx.rollback()?;
            Ok(false)
        }
    }

    pub fn insert_guardrail_version(
        &self,
        policy_id: &str,
        version: i64,
        config_json: &str,
        changed_by: Option<&str>,
    ) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO guardrail_versions (policy_id, version, config_json, changed_by, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![policy_id, version, config_json, changed_by, Self::now_secs()],
        )?;
        Ok(())
    }

    pub fn list_guardrail_versions(
        &self,
        policy_id: &str,
    ) -> Result<Vec<GuardrailVersionRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, policy_id, version, config_json, changed_by, created_at
             FROM guardrail_versions WHERE policy_id = ?1 ORDER BY version",
        )?;
        let rows = stmt.query_map(params![policy_id], guardrail_version_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn get_guardrail_version(
        &self,
        policy_id: &str,
        version: i64,
    ) -> Result<Option<GuardrailVersionRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, policy_id, version, config_json, changed_by, created_at
             FROM guardrail_versions WHERE policy_id = ?1 AND version = ?2",
            params![policy_id, version],
            guardrail_version_from_row,
        )
        .optional()
    }

    pub fn insert_guardrail_match(&self, row: &GuardrailMatchRow) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO guardrail_matches (
                id, ts_ms, request_id, policy_id, rule_id, rule_type, stage, action,
                detail, matched_text, false_positive, latency_ms
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                row.id,
                row.ts_ms,
                row.request_id,
                row.policy_id,
                row.rule_id,
                row.rule_type,
                row.stage,
                row.action,
                row.detail,
                row.matched_text,
                row.false_positive as i64,
                row.latency_ms,
            ],
        )?;
        Ok(())
    }

    pub fn list_guardrail_matches(
        &self,
        filter: &GuardrailMatchFilter,
    ) -> Result<Vec<GuardrailMatchRow>, rusqlite::Error> {
        let mut sql = String::from(
            "SELECT id, ts_ms, request_id, policy_id, rule_id, rule_type, stage,
                    action, detail, matched_text, false_positive, latency_ms
             FROM guardrail_matches WHERE 1 = 1",
        );
        let mut args: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if let Some(v) = &filter.policy_id {
            sql.push_str(" AND policy_id = ?");
            args.push(Box::new(v.clone()));
        }
        if let Some(v) = &filter.rule_type {
            sql.push_str(" AND rule_type = ?");
            args.push(Box::new(v.clone()));
        }
        if let Some(v) = &filter.action {
            sql.push_str(" AND action = ?");
            args.push(Box::new(v.clone()));
        }
        if let Some(v) = &filter.stage {
            sql.push_str(" AND stage = ?");
            args.push(Box::new(v.clone()));
        }
        if let Some(v) = filter.since_ms {
            sql.push_str(" AND ts_ms >= ?");
            args.push(Box::new(v));
        }
        sql.push_str(" ORDER BY ts_ms DESC, rowid DESC LIMIT ?");
        let limit = if filter.limit == 0 { 100 } else { filter.limit };
        args.push(Box::new(limit as i64));

        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let params: Vec<&dyn rusqlite::ToSql> = args.iter().map(|b| b.as_ref()).collect();
        let rows = stmt.query_map(params.as_slice(), guardrail_match_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn mark_guardrail_match_fp(
        &self,
        id: &str,
        false_positive: bool,
    ) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let updated = conn.execute(
            "UPDATE guardrail_matches SET false_positive = ?2 WHERE id = ?1",
            params![id, false_positive as i64],
        )?;
        Ok(updated > 0)
    }

    pub fn guardrail_match_stats(
        &self,
        since_ms: i64,
    ) -> Result<serde_json::Value, rusqlite::Error> {
        let conn = self.conn();
        let total: i64 = conn.query_row(
            "SELECT COUNT(*) FROM guardrail_matches WHERE ts_ms >= ?1",
            params![since_ms],
            |row| row.get(0),
        )?;
        let fp_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM guardrail_matches
             WHERE ts_ms >= ?1 AND false_positive = 1",
            params![since_ms],
            |row| row.get(0),
        )?;
        let by_action = grouped_match_counts(&conn, "action", since_ms)?;
        let by_rule_type = grouped_match_counts(&conn, "rule_type", since_ms)?;
        Ok(serde_json::json!({
            "total": total,
            "by_action": by_action,
            "by_rule_type": by_rule_type,
            "fp_count": fp_count,
        }))
    }

    pub fn upsert_api_key_policy(&self, row: &ApiKeyPolicyRow) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO api_key_policies (
                key_hash, label, guardrail_id, firewall_policy_id, cloak_mode,
                allow_cloak_opt_out, allowed_models_json, residency_region,
                zdr_required, scope, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(key_hash) DO UPDATE SET
                label = excluded.label,
                guardrail_id = excluded.guardrail_id,
                firewall_policy_id = excluded.firewall_policy_id,
                cloak_mode = excluded.cloak_mode,
                allow_cloak_opt_out = excluded.allow_cloak_opt_out,
                allowed_models_json = excluded.allowed_models_json,
                residency_region = excluded.residency_region,
                zdr_required = excluded.zdr_required,
                scope = excluded.scope,
                updated_at = excluded.updated_at",
            params![
                row.key_hash,
                row.label,
                row.guardrail_id,
                row.firewall_policy_id,
                row.cloak_mode,
                row.allow_cloak_opt_out as i64,
                row.allowed_models_json,
                row.residency_region,
                row.zdr_required as i64,
                row.scope,
                row.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_api_key_policy(
        &self,
        key_hash: &str,
    ) -> Result<Option<ApiKeyPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT key_hash, label, guardrail_id, firewall_policy_id, cloak_mode,
                    allow_cloak_opt_out, allowed_models_json, residency_region,
                    zdr_required, scope, updated_at
             FROM api_key_policies WHERE key_hash = ?1",
            params![key_hash],
            api_key_policy_from_row,
        )
        .optional()
    }

    pub fn list_api_key_policies(&self) -> Result<Vec<ApiKeyPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT key_hash, label, guardrail_id, firewall_policy_id, cloak_mode,
                    allow_cloak_opt_out, allowed_models_json, residency_region,
                    zdr_required, scope, updated_at
             FROM api_key_policies ORDER BY key_hash",
        )?;
        let rows = stmt.query_map([], api_key_policy_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn delete_api_key_policy(&self, key_hash: &str) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let deleted = conn.execute(
            "DELETE FROM api_key_policies WHERE key_hash = ?1",
            params![key_hash],
        )?;
        Ok(deleted > 0)
    }

    pub fn insert_admin_audit(&self, row: &AdminAuditRow) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO admin_audit_log (
                id, ts_ms, actor, action, target_type, target_id, summary, snapshot_json
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                row.id,
                row.ts_ms,
                row.actor,
                row.action,
                row.target_type,
                row.target_id,
                row.summary,
                row.snapshot_json,
            ],
        )?;
        Ok(())
    }

    pub fn get_admin_audit(&self, id: &str) -> Result<Option<AdminAuditRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, ts_ms, actor, action, target_type, target_id, summary, snapshot_json
             FROM admin_audit_log WHERE id = ?1",
            params![id],
            admin_audit_from_row,
        )
        .optional()
    }

    pub fn list_admin_audit(&self, limit: usize) -> Result<Vec<AdminAuditRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, ts_ms, actor, action, target_type, target_id, summary, snapshot_json
             FROM admin_audit_log ORDER BY ts_ms DESC, rowid DESC LIMIT ?1",
        )?;
        let limit = if limit == 0 { 100 } else { limit };
        let rows = stmt.query_map(params![limit as i64], admin_audit_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }
}

/// Sovereign-governance persistence: firewall, MCP servers, skills, compliance.
#[allow(dead_code)]
impl Db {
    pub fn upsert_firewall_policy(&self, row: &FirewallPolicyRow) -> Result<(), rusqlite::Error> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        if row.is_default {
            tx.execute("UPDATE firewall_policies SET is_default = 0", [])?;
        }
        tx.execute(
            "INSERT INTO firewall_policies (
                id, name, enabled, is_default, default_verdict, shadow_mode,
                config_json, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                enabled = excluded.enabled,
                is_default = excluded.is_default,
                default_verdict = excluded.default_verdict,
                shadow_mode = excluded.shadow_mode,
                config_json = excluded.config_json,
                updated_at = excluded.updated_at",
            params![
                row.id,
                row.name,
                row.enabled as i64,
                row.is_default as i64,
                row.default_verdict,
                row.shadow_mode as i64,
                row.config_json,
                row.created_at,
                row.updated_at,
            ],
        )?;
        tx.commit()
    }

    pub fn get_firewall_policy(
        &self,
        id: &str,
    ) -> Result<Option<FirewallPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, name, enabled, is_default, default_verdict, shadow_mode,
                    config_json, created_at, updated_at
             FROM firewall_policies WHERE id = ?1",
            params![id],
            firewall_policy_from_row,
        )
        .optional()
    }

    pub fn list_firewall_policies(&self) -> Result<Vec<FirewallPolicyRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, name, enabled, is_default, default_verdict, shadow_mode,
                    config_json, created_at, updated_at
             FROM firewall_policies ORDER BY name",
        )?;
        let rows = stmt.query_map([], firewall_policy_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    /// Delete a firewall policy and all of its rules in one transaction.
    /// Returns true when the policy itself existed.
    pub fn delete_firewall_policy(&self, id: &str) -> Result<bool, rusqlite::Error> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM firewall_rules WHERE policy_id = ?1",
            params![id],
        )?;
        let deleted = tx.execute("DELETE FROM firewall_policies WHERE id = ?1", params![id])?;
        tx.commit()?;
        Ok(deleted > 0)
    }

    pub fn upsert_firewall_rule(&self, row: &FirewallRuleRow) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO firewall_rules (
                id, policy_id, priority, label, stage, tool_name_glob,
                skill_name_glob, verdict, config_json, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(id) DO UPDATE SET
                policy_id = excluded.policy_id,
                priority = excluded.priority,
                label = excluded.label,
                stage = excluded.stage,
                tool_name_glob = excluded.tool_name_glob,
                skill_name_glob = excluded.skill_name_glob,
                verdict = excluded.verdict,
                config_json = excluded.config_json,
                updated_at = excluded.updated_at",
            params![
                row.id,
                row.policy_id,
                row.priority,
                row.label,
                row.stage,
                row.tool_name_glob,
                row.skill_name_glob,
                row.verdict,
                row.config_json,
                row.created_at,
                row.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_firewall_rule(&self, id: &str) -> Result<Option<FirewallRuleRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, policy_id, priority, label, stage, tool_name_glob,
                    skill_name_glob, verdict, config_json, created_at, updated_at
             FROM firewall_rules WHERE id = ?1",
            params![id],
            firewall_rule_from_row,
        )
        .optional()
    }

    pub fn list_firewall_rules_by_policy(
        &self,
        policy_id: &str,
    ) -> Result<Vec<FirewallRuleRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, policy_id, priority, label, stage, tool_name_glob,
                    skill_name_glob, verdict, config_json, created_at, updated_at
             FROM firewall_rules WHERE policy_id = ?1 ORDER BY priority, id",
        )?;
        let rows = stmt.query_map(params![policy_id], firewall_rule_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    /// Alias for `list_firewall_rules_by_policy`.
    pub fn list_firewall_rules(
        &self,
        policy_id: &str,
    ) -> Result<Vec<FirewallRuleRow>, rusqlite::Error> {
        self.list_firewall_rules_by_policy(policy_id)
    }

    pub fn delete_firewall_rule(&self, id: &str) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let deleted = conn.execute("DELETE FROM firewall_rules WHERE id = ?1", params![id])?;
        Ok(deleted > 0)
    }

    pub fn insert_firewall_event(&self, row: &FirewallEventRow) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO firewall_events (
                id, ts_ms, request_id, run_id, session_id, policy_id, rule_id,
                surface, tool_name, verdict, reason, metadata_json
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                row.id,
                row.ts_ms,
                row.request_id,
                row.run_id,
                row.session_id,
                row.policy_id,
                row.rule_id,
                row.surface,
                row.tool_name,
                row.verdict,
                row.reason,
                row.metadata_json,
            ],
        )?;
        Ok(())
    }

    pub fn list_firewall_events(
        &self,
        limit: usize,
        verdict: Option<&str>,
        surface: Option<&str>,
        tool_name: Option<&str>,
    ) -> Result<Vec<FirewallEventRow>, rusqlite::Error> {
        let mut sql = String::from(
            "SELECT id, ts_ms, request_id, run_id, session_id, policy_id, rule_id,
                    surface, tool_name, verdict, reason, metadata_json
             FROM firewall_events WHERE 1 = 1",
        );
        let mut args: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if let Some(v) = verdict {
            sql.push_str(" AND verdict = ?");
            args.push(Box::new(v.to_string()));
        }
        if let Some(v) = surface {
            sql.push_str(" AND surface = ?");
            args.push(Box::new(v.to_string()));
        }
        if let Some(v) = tool_name {
            sql.push_str(" AND tool_name = ?");
            args.push(Box::new(v.to_string()));
        }
        sql.push_str(" ORDER BY ts_ms DESC, rowid DESC LIMIT ?");
        let limit = if limit == 0 { 100 } else { limit };
        args.push(Box::new(limit as i64));

        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let params: Vec<&dyn rusqlite::ToSql> = args.iter().map(|b| b.as_ref()).collect();
        let rows = stmt.query_map(params.as_slice(), firewall_event_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn count_firewall_events_since(
        &self,
        since_ts_ms: i64,
        verdict: Option<&str>,
    ) -> Result<i64, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT COUNT(*) FROM firewall_events
             WHERE ts_ms >= ?1 AND (?2 IS NULL OR verdict = ?2)",
            params![since_ts_ms, verdict],
            |row| row.get(0),
        )
    }

    pub fn purge_firewall_events_older_than(&self, ts_ms: i64) -> Result<usize, rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "DELETE FROM firewall_events WHERE ts_ms < ?1",
            params![ts_ms],
        )
    }

    pub fn create_firewall_approval(
        &self,
        row: &FirewallApprovalRow,
    ) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO firewall_approvals (
                id, created_at, expires_at, status, tool_name, args_hash,
                rule_id, token_hash, resolved_by, resolved_at, note
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                row.id,
                row.created_at,
                row.expires_at,
                row.status,
                row.tool_name,
                row.args_hash,
                row.rule_id,
                row.token_hash,
                row.resolved_by,
                row.resolved_at,
                row.note,
            ],
        )?;
        Ok(())
    }

    /// Alias for `create_firewall_approval`.
    pub fn create_approval(&self, row: &FirewallApprovalRow) -> Result<(), rusqlite::Error> {
        self.create_firewall_approval(row)
    }

    pub fn get_firewall_approval(
        &self,
        id: &str,
    ) -> Result<Option<FirewallApprovalRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, created_at, expires_at, status, tool_name, args_hash,
                    rule_id, token_hash, resolved_by, resolved_at, note
             FROM firewall_approvals WHERE id = ?1",
            params![id],
            firewall_approval_from_row,
        )
        .optional()
    }

    /// Alias for `get_firewall_approval`.
    pub fn get_approval(&self, id: &str) -> Result<Option<FirewallApprovalRow>, rusqlite::Error> {
        self.get_firewall_approval(id)
    }

    pub fn list_firewall_approvals(
        &self,
        status: Option<&str>,
    ) -> Result<Vec<FirewallApprovalRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = match status {
            Some(_) => conn.prepare(
                "SELECT id, created_at, expires_at, status, tool_name, args_hash,
                        rule_id, token_hash, resolved_by, resolved_at, note
                 FROM firewall_approvals WHERE status = ?1
                 ORDER BY created_at DESC, rowid DESC",
            )?,
            None => conn.prepare(
                "SELECT id, created_at, expires_at, status, tool_name, args_hash,
                        rule_id, token_hash, resolved_by, resolved_at, note
                 FROM firewall_approvals
                 ORDER BY created_at DESC, rowid DESC",
            )?,
        };
        let rows = match status {
            Some(status) => stmt.query_map(params![status], firewall_approval_from_row)?,
            None => stmt.query_map([], firewall_approval_from_row)?,
        };
        rows.collect::<Result<Vec<_>, _>>()
    }

    /// Alias for `list_firewall_approvals`.
    pub fn list_approvals(
        &self,
        status: Option<&str>,
    ) -> Result<Vec<FirewallApprovalRow>, rusqlite::Error> {
        self.list_firewall_approvals(status)
    }

    /// Transition a pending approval to `status`, stamping `resolved_at`.
    /// Returns false when the approval is missing or no longer pending.
    pub fn resolve_firewall_approval(
        &self,
        id: &str,
        status: &str,
        resolved_by: Option<&str>,
        note: Option<&str>,
    ) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let updated = conn.execute(
            "UPDATE firewall_approvals
             SET status = ?2, resolved_by = ?3, resolved_at = ?4, note = ?5
             WHERE id = ?1 AND status = 'pending'",
            params![id, status, resolved_by, Self::now_secs(), note],
        )?;
        Ok(updated > 0)
    }

    /// Alias for `resolve_firewall_approval`.
    pub fn resolve_approval(
        &self,
        id: &str,
        status: &str,
        resolved_by: Option<&str>,
        note: Option<&str>,
    ) -> Result<bool, rusqlite::Error> {
        self.resolve_firewall_approval(id, status, resolved_by, note)
    }

    /// Mark pending approvals whose `expires_at` is at or before `now` expired.
    pub fn expire_old_firewall_approvals(&self, now: i64) -> Result<usize, rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "UPDATE firewall_approvals SET status = 'expired'
             WHERE status = 'pending' AND expires_at <= ?1",
            params![now],
        )
    }

    /// Alias for `expire_old_firewall_approvals`.
    pub fn expire_old_approvals(&self, now: i64) -> Result<usize, rusqlite::Error> {
        self.expire_old_firewall_approvals(now)
    }

    pub fn upsert_mcp_server(&self, row: &McpServerRow) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO mcp_servers (
                id, name, endpoint, auth_mode, auth_encrypted, enabled, status,
                last_checked_at, tools_json, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                endpoint = excluded.endpoint,
                auth_mode = excluded.auth_mode,
                auth_encrypted = excluded.auth_encrypted,
                enabled = excluded.enabled,
                status = excluded.status,
                last_checked_at = excluded.last_checked_at,
                tools_json = excluded.tools_json,
                updated_at = excluded.updated_at",
            params![
                row.id,
                row.name,
                row.endpoint,
                row.auth_mode,
                row.auth_encrypted,
                row.enabled as i64,
                row.status,
                row.last_checked_at,
                row.tools_json,
                row.created_at,
                row.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_mcp_server(&self, id: &str) -> Result<Option<McpServerRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, name, endpoint, auth_mode, auth_encrypted, enabled, status,
                    last_checked_at, tools_json, created_at, updated_at
             FROM mcp_servers WHERE id = ?1",
            params![id],
            mcp_server_from_row,
        )
        .optional()
    }

    pub fn list_mcp_servers(&self) -> Result<Vec<McpServerRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, name, endpoint, auth_mode, auth_encrypted, enabled, status,
                    last_checked_at, tools_json, created_at, updated_at
             FROM mcp_servers ORDER BY name",
        )?;
        let rows = stmt.query_map([], mcp_server_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn delete_mcp_server(&self, id: &str) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let deleted = conn.execute("DELETE FROM mcp_servers WHERE id = ?1", params![id])?;
        Ok(deleted > 0)
    }

    /// Record a health-check outcome: status plus advertised tools.
    /// Stamps `last_checked_at` and `updated_at` with the current time.
    pub fn update_mcp_server_status_and_tools(
        &self,
        id: &str,
        status: &str,
        tools_json: Option<&str>,
    ) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let now = Self::now_secs();
        let updated = conn.execute(
            "UPDATE mcp_servers
             SET status = ?2, tools_json = ?3, last_checked_at = ?4, updated_at = ?4
             WHERE id = ?1",
            params![id, status, tools_json, now],
        )?;
        Ok(updated > 0)
    }

    pub fn upsert_skill_manifest(&self, row: &SkillManifestRow) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO skill_manifests (
                id, name, kind, source, manifest_json, risk_score, risk_band,
                mode, findings_json, created_at, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                kind = excluded.kind,
                source = excluded.source,
                manifest_json = excluded.manifest_json,
                risk_score = excluded.risk_score,
                risk_band = excluded.risk_band,
                mode = excluded.mode,
                findings_json = excluded.findings_json,
                updated_at = excluded.updated_at",
            params![
                row.id,
                row.name,
                row.kind,
                row.source,
                row.manifest_json,
                row.risk_score,
                row.risk_band,
                row.mode,
                row.findings_json,
                row.created_at,
                row.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_skill_manifest(
        &self,
        id: &str,
    ) -> Result<Option<SkillManifestRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, name, kind, source, manifest_json, risk_score, risk_band,
                    mode, findings_json, created_at, updated_at
             FROM skill_manifests WHERE id = ?1",
            params![id],
            skill_manifest_from_row,
        )
        .optional()
    }

    pub fn list_skill_manifests(&self) -> Result<Vec<SkillManifestRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, name, kind, source, manifest_json, risk_score, risk_band,
                    mode, findings_json, created_at, updated_at
             FROM skill_manifests ORDER BY name",
        )?;
        let rows = stmt.query_map([], skill_manifest_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    pub fn delete_skill_manifest(&self, id: &str) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let deleted = conn.execute("DELETE FROM skill_manifests WHERE id = ?1", params![id])?;
        Ok(deleted > 0)
    }

    pub fn set_skill_manifest_mode(&self, id: &str, mode: &str) -> Result<bool, rusqlite::Error> {
        let conn = self.conn();
        let updated = conn.execute(
            "UPDATE skill_manifests SET mode = ?2, updated_at = ?3 WHERE id = ?1",
            params![id, mode, Self::now_secs()],
        )?;
        Ok(updated > 0)
    }

    pub fn insert_compliance_report(
        &self,
        row: &ComplianceReportRow,
    ) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        conn.execute(
            "INSERT INTO compliance_reports (
                id, framework, declared_region, period_start, period_end,
                sha256, signature_b64, payload_json, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                row.id,
                row.framework,
                row.declared_region,
                row.period_start,
                row.period_end,
                row.sha256,
                row.signature_b64,
                row.payload_json,
                row.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_compliance_report(
        &self,
        id: &str,
    ) -> Result<Option<ComplianceReportRow>, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT id, framework, declared_region, period_start, period_end,
                    sha256, signature_b64, payload_json, created_at
             FROM compliance_reports WHERE id = ?1",
            params![id],
            compliance_report_from_row,
        )
        .optional()
    }

    pub fn list_compliance_reports(
        &self,
        limit: usize,
    ) -> Result<Vec<ComplianceReportRow>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, framework, declared_region, period_start, period_end,
                    sha256, signature_b64, payload_json, created_at
             FROM compliance_reports ORDER BY created_at DESC, rowid DESC LIMIT ?1",
        )?;
        let limit = if limit == 0 { 100 } else { limit };
        let rows = stmt.query_map(params![limit as i64], compliance_report_from_row)?;
        rows.collect::<Result<Vec<_>, _>>()
    }
}

/// Usage metering persistence (see `usage.rs`).
#[allow(dead_code)]
impl Db {
    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }

    fn insert_usage_stmt(
        stmt: &mut rusqlite::Statement<'_>,
        ev: &UsageEvent,
    ) -> Result<(), rusqlite::Error> {
        stmt.execute(params![
            ev.id,
            ev.ts_ms as i64,
            ev.kind,
            ev.route,
            ev.model,
            ev.tenant_id,
            ev.user_id,
            ev.source,
            ev.prompt_tokens as i64,
            ev.completion_tokens as i64,
            ev.audio_seconds,
            ev.characters as i64,
            ev.images as i64,
            ev.estimated as i64,
            ev.metered_upstream as i64,
            ev.status as i64,
            ev.latency_ms as i64,
        ])?;
        Ok(())
    }

    const INSERT_USAGE_SQL: &'static str = "INSERT OR IGNORE INTO usage_events (
        id, ts_ms, kind, route, model, tenant_id, user_id, source,
        prompt_tokens, completion_tokens, audio_seconds, characters, images,
        estimated, metered_upstream, status, latency_ms, delivered
    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, 0)";

    /// Store one usage event as undelivered. Duplicate ids are ignored.
    pub fn insert_usage(&self, ev: &UsageEvent) -> Result<(), rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare_cached(Self::INSERT_USAGE_SQL)?;
        Self::insert_usage_stmt(&mut stmt, ev)
    }

    /// Store a batch of usage events in a single SQLite transaction.
    pub fn insert_usage_batch(&self, events: &[UsageEvent]) -> Result<(), rusqlite::Error> {
        if events.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare_cached(Self::INSERT_USAGE_SQL)?;
            for ev in events {
                Self::insert_usage_stmt(&mut stmt, ev)?;
            }
        }
        tx.commit()
    }

    /// Oldest undelivered events first, at most `limit`.
    pub fn undelivered_usage(&self, limit: usize) -> Result<Vec<UsageEvent>, rusqlite::Error> {
        let conn = self.conn();
        let mut stmt = conn.prepare(
            "SELECT id, ts_ms, kind, route, model, tenant_id, user_id, source,
                    prompt_tokens, completion_tokens, audio_seconds, characters, images,
                    estimated, metered_upstream, status, latency_ms
             FROM usage_events WHERE delivered = 0
             ORDER BY ts_ms, id LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok(UsageEvent {
                id: row.get(0)?,
                ts_ms: row.get::<_, i64>(1)? as u64,
                kind: row.get(2)?,
                route: row.get(3)?,
                model: row.get(4)?,
                tenant_id: row.get(5)?,
                user_id: row.get(6)?,
                source: row.get(7)?,
                prompt_tokens: row.get::<_, i64>(8)? as u64,
                completion_tokens: row.get::<_, i64>(9)? as u64,
                audio_seconds: row.get(10)?,
                characters: row.get::<_, i64>(11)? as u64,
                images: row.get::<_, i64>(12)? as u64,
                estimated: row.get::<_, i64>(13)? != 0,
                metered_upstream: row.get::<_, i64>(14)? != 0,
                status: row.get::<_, i64>(15)? as u16,
                latency_ms: row.get::<_, i64>(16)? as u64,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    /// Number of events not yet acknowledged by the billing webhook.
    pub fn pending_usage_count(&self) -> Result<i64, rusqlite::Error> {
        let conn = self.conn();
        conn.query_row(
            "SELECT COUNT(*) FROM usage_events WHERE delivered = 0",
            [],
            |row| row.get(0),
        )
    }

    /// Flag events as delivered in one transaction. Returns rows updated.
    pub fn mark_usage_delivered(&self, ids: &[String]) -> Result<usize, rusqlite::Error> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let mut updated = 0;
        {
            let mut stmt = tx.prepare("UPDATE usage_events SET delivered = 1 WHERE id = ?1")?;
            for id in ids {
                updated += stmt.execute(params![id])?;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    /// Aggregate usage since `since_ms` (epoch ms). `group_by` is one of
    /// `tenant | model | kind | source | day`. Each row carries `key` plus
    /// `count`, `prompt_tokens`, `completion_tokens`, `audio_seconds`,
    /// `characters`, `images`.
    pub fn usage_summary(
        &self,
        since_ms: u64,
        group_by: &str,
    ) -> Result<Vec<serde_json::Value>, rusqlite::Error> {
        let key_expr = match group_by {
            "tenant" => "COALESCE(tenant_id, '(none)')",
            "model" => "model",
            "kind" => "kind",
            "source" => "COALESCE(source, '(none)')",
            "day" => "strftime('%Y-%m-%d', ts_ms / 1000, 'unixepoch')",
            other => {
                return Err(rusqlite::Error::InvalidParameterName(format!(
                    "unknown group_by '{other}'"
                )))
            }
        };
        let sql = format!(
            "SELECT {key_expr} AS k,
                    COUNT(*),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(completion_tokens), 0),
                    COALESCE(SUM(audio_seconds), 0.0),
                    COALESCE(SUM(characters), 0),
                    COALESCE(SUM(images), 0)
             FROM usage_events WHERE ts_ms >= ?1
             GROUP BY k ORDER BY k"
        );
        let conn = self.conn();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params![since_ms as i64], |row| {
            Ok(serde_json::json!({
                "key": row.get::<_, String>(0)?,
                "count": row.get::<_, i64>(1)?,
                "prompt_tokens": row.get::<_, i64>(2)?,
                "completion_tokens": row.get::<_, i64>(3)?,
                "audio_seconds": row.get::<_, f64>(4)?,
                "characters": row.get::<_, i64>(5)?,
                "images": row.get::<_, i64>(6)?,
            }))
        })?;
        rows.collect::<Result<Vec<_>, _>>()
    }

    /// Delete DELIVERED events older than `retention_ms`. Undelivered rows are
    /// never removed here unless `include_undelivered` is true (used when no
    /// webhook is configured).
    pub fn cleanup_usage(
        &self,
        retention_ms: u64,
        include_undelivered: bool,
    ) -> Result<usize, rusqlite::Error> {
        let conn = self.conn();
        let cutoff = Self::now_ms().saturating_sub(retention_ms) as i64;
        let sql = if include_undelivered {
            "DELETE FROM usage_events WHERE ts_ms < ?1"
        } else {
            "DELETE FROM usage_events WHERE delivered = 1 AND ts_ms < ?1"
        };
        conn.execute(sql, params![cutoff])
    }

    /// Caps undelivered usage events by max age and max row count so an
    /// unreachable webhook cannot grow the SQLite file without bound.
    pub fn cap_undelivered_usage(
        &self,
        max_rows: usize,
        max_age_ms: Option<u64>,
    ) -> Result<usize, rusqlite::Error> {
        let mut conn = self.conn();
        let tx = conn.transaction()?;
        let mut deleted = 0usize;
        if let Some(age) = max_age_ms.filter(|&a| a > 0) {
            let cutoff = Self::now_ms().saturating_sub(age) as i64;
            deleted += tx.execute(
                "DELETE FROM usage_events WHERE delivered = 0 AND ts_ms < ?1",
                params![cutoff],
            )?;
        }
        let pending: i64 = tx.query_row(
            "SELECT COUNT(*) FROM usage_events WHERE delivered = 0",
            [],
            |row| row.get(0),
        )?;
        let cap = max_rows as i64;
        if pending > cap {
            let excess = pending - cap;
            deleted += tx.execute(
                "DELETE FROM usage_events WHERE id IN (
                    SELECT id FROM usage_events
                    WHERE delivered = 0
                    ORDER BY ts_ms ASC, id ASC
                    LIMIT ?1
                )",
                params![excess],
            )?;
        }
        tx.commit()?;
        Ok(deleted)
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    use crate::usage::UsageEvent;

    fn event(id: &str, ts_ms: u64, tenant: Option<&str>, model: &str, kind: &str) -> UsageEvent {
        UsageEvent {
            id: id.into(),
            ts_ms,
            kind: kind.into(),
            route: "inference".into(),
            model: model.into(),
            tenant_id: tenant.map(String::from),
            prompt_tokens: 10,
            completion_tokens: 5,
            audio_seconds: 1.5,
            characters: 20,
            images: 1,
            status: 200,
            ..Default::default()
        }
    }

    #[test]
    fn insert_and_summary_group_by_tenant_and_model() {
        let db = Db::new_in_memory().unwrap();
        db.insert_usage(&event("a", 1_000, Some("acme"), "m1", "chat"))
            .unwrap();
        db.insert_usage(&event("b", 2_000, Some("acme"), "m2", "chat"))
            .unwrap();
        db.insert_usage(&event("c", 3_000, None, "m1", "embeddings"))
            .unwrap();
        // Duplicate id is ignored.
        db.insert_usage(&event("a", 1_000, Some("acme"), "m1", "chat"))
            .unwrap();

        let rows = db.usage_summary(0, "tenant").unwrap();
        assert_eq!(rows.len(), 2);
        let acme = rows.iter().find(|r| r["key"] == "acme").unwrap();
        assert_eq!(acme["count"], 2);
        assert_eq!(acme["prompt_tokens"], 20);
        assert_eq!(acme["completion_tokens"], 10);
        assert_eq!(acme["audio_seconds"], 3.0);
        assert_eq!(acme["characters"], 40);
        assert_eq!(acme["images"], 2);
        let none = rows.iter().find(|r| r["key"] == "(none)").unwrap();
        assert_eq!(none["count"], 1);

        let by_model = db.usage_summary(0, "model").unwrap();
        assert_eq!(
            by_model.iter().find(|r| r["key"] == "m1").unwrap()["count"],
            2
        );

        let by_kind = db.usage_summary(0, "kind").unwrap();
        assert_eq!(
            by_kind.iter().find(|r| r["key"] == "chat").unwrap()["count"],
            2
        );

        // since filter excludes older rows.
        let recent = db.usage_summary(2_500, "tenant").unwrap();
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0]["count"], 1);

        assert!(db.usage_summary(0, "bogus").is_err());
    }

    #[test]
    fn undelivered_then_mark_delivered_then_cleanup() {
        let db = Db::new_in_memory().unwrap();
        db.insert_usage(&event("a", 1_000, Some("t"), "m", "chat"))
            .unwrap();
        db.insert_usage(&event("b", 2_000, Some("t"), "m", "chat"))
            .unwrap();
        db.insert_usage(&event("c", 3_000, Some("t"), "m", "chat"))
            .unwrap();
        assert_eq!(db.pending_usage_count().unwrap(), 3);

        let batch = db.undelivered_usage(2).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].id, "a");
        assert_eq!(batch[0], event("a", 1_000, Some("t"), "m", "chat"));

        let updated = db
            .mark_usage_delivered(&["a".to_string(), "b".to_string()])
            .unwrap();
        assert_eq!(updated, 2);
        assert_eq!(db.pending_usage_count().unwrap(), 1);

        let rest = db.undelivered_usage(10).unwrap();
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].id, "c");

        // Cleanup only removes delivered rows; retention of 0 ages out "a" and "b".
        let removed = db.cleanup_usage(0, false).unwrap();
        assert_eq!(removed, 2);
        assert_eq!(db.pending_usage_count().unwrap(), 1);
        assert_eq!(db.usage_summary(0, "tenant").unwrap()[0]["count"], 1);
    }

    #[test]
    fn insert_usage_batch_and_cap_undelivered_rows() {
        let db = Db::new_in_memory().unwrap();
        let now = Db::now_ms();
        let batch = vec![
            event("old-1", 1_000, Some("t"), "m", "chat"),
            event("recent-1", now.saturating_sub(100), Some("t"), "m", "chat"),
            event("recent-2", now.saturating_sub(50), Some("t"), "m", "chat"),
            event("recent-3", now, Some("t"), "m", "chat"),
            event("recent-3", now, Some("t"), "m", "chat"), // duplicate ignored
        ];
        db.insert_usage_batch(&batch).unwrap();
        assert_eq!(db.pending_usage_count().unwrap(), 4);

        // Age-based + max_rows cap trims oldest undelivered first.
        let removed = db.cap_undelivered_usage(2, Some(60_000)).unwrap();
        assert_eq!(removed, 2);
        let remaining = db.undelivered_usage(10).unwrap();
        assert_eq!(remaining.len(), 2);
        assert_eq!(remaining[0].id, "recent-2");
        assert_eq!(remaining[1].id, "recent-3");
    }

    #[test]
    fn file_db_enables_wal_and_busy_timeout_and_recovers_poisoned_lock() {
        let dir = std::env::temp_dir().join(format!(
            "cascade_db_test_{}_{}",
            std::process::id(),
            Db::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        let db = std::sync::Arc::new(Db::new(path.to_str().unwrap()).unwrap());

        {
            let conn = db.conn();
            let journal: String = conn
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .unwrap();
            assert_eq!(journal.to_ascii_lowercase(), "wal");
            let busy: i64 = conn
                .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
                .unwrap();
            assert_eq!(busy, 5000);
        }

        // Poison the mutex in a background thread and verify operations still succeed.
        let db_clone = db.clone();
        let handle = std::thread::spawn(move || {
            let _guard = db_clone.conn.lock().unwrap();
            panic!("intentional lock poison test");
        });
        assert!(handle.join().is_err());

        db.save_config("k", "v").unwrap();
        assert_eq!(db.load_config("k").unwrap().as_deref(), Some("v"));

        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredLocalLaunch {
    pub role: String,
    pub source_kind: String,
    pub source_ref: String,
    #[serde(default)]
    pub alias: Option<String>,
    #[serde(default)]
    pub ctx_size: Option<u32>,
    #[serde(default)]
    pub gpu_layers: Option<i32>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub mmproj_path: Option<String>,
    #[serde(default)]
    pub auto_start: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredUpstream {
    id: String,
    endpoint_url: String,
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    bearer_token: Option<String>,
    weight: u32,
    #[serde(default)]
    max_context_length: Option<u64>,
    active: bool,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    cost_per_hour: Option<f64>,
    #[serde(default)]
    health_url: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

impl From<&UpstreamNode> for StoredUpstream {
    fn from(node: &UpstreamNode) -> Self {
        Self {
            id: node.id.clone(),
            endpoint_url: node.endpoint_url.clone(),
            engine: node.engine.clone(),
            bearer_token: node.bearer_token.clone(),
            weight: node.weight,
            max_context_length: node.max_context_length,
            active: node.active,
            label: node.label.clone(),
            provider: node.provider.clone(),
            cost_per_hour: node.cost_per_hour,
            health_url: node.health_url.clone(),
            model: node.model.clone(),
        }
    }
}

impl StoredUpstream {
    fn into_request(self) -> RegisterUpstreamRequest {
        RegisterUpstreamRequest {
            endpoint_url: Some(self.endpoint_url),
            engine: self.engine,
            bearer_token: self.bearer_token,
            weight: Some(self.weight),
            max_context_length: self.max_context_length,
            id: Some(self.id),
            label: self.label,
            provider: self.provider,
            cost_per_hour: self.cost_per_hour,
            health_url: self.health_url,
            enabled: Some(self.active),
            model: self.model,
        }
    }
}

#[cfg(test)]
mod upstream_tests {
    use super::*;
    use crate::registry::UpstreamRegistry;

    #[test]
    fn upstreams_round_trip_with_engine_credentials_and_disabled_state() {
        let db = Db::new_in_memory().unwrap();
        let mut registry = UpstreamRegistry::default();
        let node = registry
            .upsert(
                "main",
                RegisterUpstreamRequest {
                    endpoint_url: Some(
                        "http://host.docker.internal:8080/v1/chat/completions".into(),
                    ),
                    engine: Some("vmlx".into()),
                    bearer_token: Some("secret-token".into()),
                    id: Some("mac-main".into()),
                    enabled: Some(false),
                    weight: Some(3),
                    ..Default::default()
                },
            )
            .node;
        db.save_upstreams(&[node]).unwrap();
        let rows = db.load_upstreams().unwrap();
        assert_eq!(rows.len(), 1);
        let (role, request) = &rows[0];
        assert_eq!(role, "main");
        assert_eq!(request.engine.as_deref(), Some("vmlx"));
        assert_eq!(
            request.endpoint_url.as_deref(),
            Some("http://host.docker.internal:8080/v1/chat/completions")
        );
        assert_eq!(request.bearer_token.as_deref(), Some("secret-token"));
        assert_eq!(request.enabled, Some(false));
        assert_eq!(request.weight, Some(3));
    }
}

#[cfg(test)]
mod governance_tests {
    use super::*;

    fn policy(id: &str, name: &str, is_default: bool) -> GuardrailPolicyRow {
        GuardrailPolicyRow {
            id: id.into(),
            name: name.into(),
            enabled: true,
            is_default,
            log_raw_content: false,
            config_json: "{}".into(),
            version: 1,
            created_at: 1_000,
            updated_at: 1_000,
        }
    }

    fn match_row(id: &str, ts_ms: i64, rule_type: &str, action: &str) -> GuardrailMatchRow {
        GuardrailMatchRow {
            id: id.into(),
            ts_ms,
            request_id: Some("req-1".into()),
            policy_id: Some("p1".into()),
            rule_id: Some("r1".into()),
            rule_type: rule_type.into(),
            stage: "input".into(),
            action: action.into(),
            detail: "matched".into(),
            matched_text: Some("secret".into()),
            false_positive: false,
            latency_ms: 3,
        }
    }

    #[test]
    fn init_tables_creates_all_governance_tables() {
        let db = Db::new_in_memory().unwrap();
        let conn = db.conn();
        let mut stmt = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
            .unwrap();
        let names: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();

        for table in [
            "guardrail_policies",
            "guardrail_versions",
            "guardrail_matches",
            "firewall_policies",
            "firewall_rules",
            "firewall_events",
            "firewall_approvals",
            "mcp_servers",
            "skill_manifests",
            "api_key_policies",
            "compliance_reports",
            "admin_audit_log",
        ] {
            assert!(names.iter().any(|n| n == table), "missing table {table}");
        }
    }

    #[test]
    fn db_path_reports_file_and_in_memory_origins() {
        assert!(Db::new_in_memory().unwrap().db_path().is_none());

        let dir = std::env::temp_dir().join(format!(
            "cascade_db_path_test_{}_{}",
            std::process::id(),
            Db::now_ms()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        let path_str = path.to_str().unwrap();
        let db = Db::new(path_str).unwrap();
        assert_eq!(db.db_path(), Some(path_str));

        drop(db);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn guardrail_policy_crud_and_default_switching() {
        let db = Db::new_in_memory().unwrap();
        db.upsert_guardrail_policy(&policy("p1", "Default", true))
            .unwrap();

        let by_id = db.get_guardrail_policy("p1").unwrap().unwrap();
        assert_eq!(by_id.name, "Default");
        assert!(by_id.is_default);
        assert_eq!(
            db.get_guardrail_policy_by_name("Default")
                .unwrap()
                .unwrap()
                .id,
            "p1"
        );
        assert_eq!(db.get_default_guardrail_policy().unwrap().unwrap().id, "p1");
        assert_eq!(db.list_guardrail_policies().unwrap().len(), 1);

        // A new default demotes the previous one atomically.
        db.upsert_guardrail_policy(&policy("p2", "Strict", true))
            .unwrap();
        assert_eq!(db.get_default_guardrail_policy().unwrap().unwrap().id, "p2");
        assert!(!db.get_guardrail_policy("p1").unwrap().unwrap().is_default);

        // Explicit switch back, then a non-existent id must leave p1 intact.
        assert!(db.set_default_guardrail_policy("p1").unwrap());
        assert_eq!(db.get_default_guardrail_policy().unwrap().unwrap().id, "p1");
        assert!(!db.set_default_guardrail_policy("missing").unwrap());
        assert_eq!(db.get_default_guardrail_policy().unwrap().unwrap().id, "p1");

        // A non-default upsert preserves the current default.
        let mut updated = policy("p2", "Strict", false);
        updated.version = 2;
        db.upsert_guardrail_policy(&updated).unwrap();
        assert_eq!(db.get_default_guardrail_policy().unwrap().unwrap().id, "p1");
        assert_eq!(db.get_guardrail_policy("p2").unwrap().unwrap().version, 2);

        assert!(db.delete_guardrail_policy("p2").unwrap());
        assert!(!db.delete_guardrail_policy("p2").unwrap());
        assert!(db.get_guardrail_policy("p2").unwrap().is_none());
    }

    #[test]
    fn guardrail_versions_insert_list_and_get() {
        let db = Db::new_in_memory().unwrap();
        db.insert_guardrail_version("p1", 2, "{\"v\":2}", Some("admin"))
            .unwrap();
        db.insert_guardrail_version("p1", 1, "{\"v\":1}", None)
            .unwrap();

        let versions = db.list_guardrail_versions("p1").unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[0].version, 1);
        assert_eq!(versions[1].version, 2);

        let v2 = db.get_guardrail_version("p1", 2).unwrap().unwrap();
        assert_eq!(v2.config_json, "{\"v\":2}");
        assert_eq!(v2.changed_by.as_deref(), Some("admin"));
        assert!(db.get_guardrail_version("p1", 99).unwrap().is_none());
    }

    #[test]
    fn guardrail_matches_log_filter_mark_and_stats() {
        let db = Db::new_in_memory().unwrap();
        db.insert_guardrail_match(&match_row("m1", 100, "pii", "redact"))
            .unwrap();
        db.insert_guardrail_match(&match_row("m2", 200, "pii", "redact"))
            .unwrap();
        db.insert_guardrail_match(&match_row("m3", 300, "secret", "audit"))
            .unwrap();

        let all = db
            .list_guardrail_matches(&GuardrailMatchFilter::default())
            .unwrap();
        assert_eq!(all.len(), 3);
        // Newest first.
        assert_eq!(all[0].id, "m3");

        let redactions = db
            .list_guardrail_matches(&GuardrailMatchFilter {
                action: Some("redact".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(redactions.len(), 2);
        assert!(redactions.iter().all(|m| m.action == "redact"));

        let recent = db
            .list_guardrail_matches(&GuardrailMatchFilter {
                since_ms: Some(200),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(recent.len(), 2);

        let unbounded = GuardrailMatchFilter {
            policy_id: Some("p1".into()),
            stage: Some("input".into()),
            rule_type: Some("pii".into()),
            limit: 1,
            ..Default::default()
        };
        assert_eq!(db.list_guardrail_matches(&unbounded).unwrap().len(), 1);

        assert!(db.mark_guardrail_match_fp("m1", true).unwrap());
        assert!(!db.mark_guardrail_match_fp("missing", true).unwrap());
        let marked = db
            .list_guardrail_matches(&GuardrailMatchFilter::default())
            .unwrap()
            .into_iter()
            .find(|m| m.id == "m1")
            .unwrap();
        assert!(marked.false_positive);

        let stats = db.guardrail_match_stats(0).unwrap();
        assert_eq!(stats["total"], 3);
        assert_eq!(stats["fp_count"], 1);
        assert_eq!(stats["by_action"]["redact"], 2);
        assert_eq!(stats["by_action"]["audit"], 1);
        assert_eq!(stats["by_rule_type"]["pii"], 2);
        assert_eq!(stats["by_rule_type"]["secret"], 1);
    }

    #[test]
    fn api_key_policy_crud() {
        let db = Db::new_in_memory().unwrap();
        let row = ApiKeyPolicyRow {
            key_hash: "abc".into(),
            label: Some("prod".into()),
            guardrail_id: Some("p1".into()),
            firewall_policy_id: Some("f1".into()),
            cloak_mode: "inherit".into(),
            allow_cloak_opt_out: false,
            allowed_models_json: Some("[\"m1\"]".into()),
            residency_region: Some("eu".into()),
            zdr_required: true,
            scope: "inference".into(),
            updated_at: 10,
        };
        db.upsert_api_key_policy(&row).unwrap();

        let fetched = db.get_api_key_policy("abc").unwrap().unwrap();
        assert_eq!(fetched.label.as_deref(), Some("prod"));
        assert!(fetched.zdr_required);

        let mut updated = fetched;
        updated.label = Some("prod-v2".into());
        updated.updated_at = 20;
        db.upsert_api_key_policy(&updated).unwrap();
        assert_eq!(
            db.get_api_key_policy("abc")
                .unwrap()
                .unwrap()
                .label
                .as_deref(),
            Some("prod-v2")
        );
        assert_eq!(db.list_api_key_policies().unwrap().len(), 1);

        assert!(db.delete_api_key_policy("abc").unwrap());
        assert!(!db.delete_api_key_policy("abc").unwrap());
        assert!(db.get_api_key_policy("abc").unwrap().is_none());
    }

    #[test]
    fn admin_audit_insert_get_and_list() {
        let db = Db::new_in_memory().unwrap();
        let mut first = AdminAuditRow {
            id: "a1".into(),
            ts_ms: 100,
            actor: "admin".into(),
            action: "policy.create".into(),
            target_type: "guardrail_policy".into(),
            target_id: Some("p1".into()),
            summary: Some("created".into()),
            snapshot_json: None,
        };
        let second = AdminAuditRow {
            id: "a2".into(),
            ts_ms: 200,
            target_id: None,
            snapshot_json: Some("{}".into()),
            ..first.clone()
        };
        db.insert_admin_audit(&first).unwrap();
        db.insert_admin_audit(&second).unwrap();

        let fetched = db.get_admin_audit("a1").unwrap().unwrap();
        assert_eq!(fetched.actor, "admin");
        assert_eq!(fetched.target_id.as_deref(), Some("p1"));

        let latest = db.list_admin_audit(1).unwrap();
        assert_eq!(latest.len(), 1);
        assert_eq!(latest[0].id, "a2");
        assert_eq!(db.list_admin_audit(10).unwrap().len(), 2);
        assert!(db.get_admin_audit("missing").unwrap().is_none());

        first.summary = None;
        assert!(first.summary.is_none());
    }

    fn fw_policy(id: &str, name: &str, is_default: bool) -> FirewallPolicyRow {
        FirewallPolicyRow {
            id: id.into(),
            name: name.into(),
            enabled: true,
            is_default,
            default_verdict: "audit".into(),
            shadow_mode: false,
            config_json: "{}".into(),
            created_at: 1_000,
            updated_at: 1_000,
        }
    }

    fn fw_rule(id: &str, policy_id: &str, priority: i64) -> FirewallRuleRow {
        FirewallRuleRow {
            id: id.into(),
            policy_id: policy_id.into(),
            priority,
            label: format!("rule-{id}"),
            stage: Some("tool_call".into()),
            tool_name_glob: "*".into(),
            skill_name_glob: None,
            verdict: "audit".into(),
            config_json: "{}".into(),
            created_at: 1_000,
            updated_at: 1_000,
        }
    }

    fn fw_event(
        id: &str,
        ts_ms: i64,
        verdict: &str,
        surface: &str,
        tool_name: &str,
    ) -> FirewallEventRow {
        FirewallEventRow {
            id: id.into(),
            ts_ms,
            request_id: Some("req-1".into()),
            run_id: None,
            session_id: None,
            policy_id: Some("fp1".into()),
            rule_id: None,
            surface: surface.into(),
            tool_name: tool_name.into(),
            verdict: verdict.into(),
            reason: None,
            metadata_json: None,
        }
    }

    fn fw_approval(
        id: &str,
        created_at: i64,
        expires_at: i64,
        status: &str,
    ) -> FirewallApprovalRow {
        FirewallApprovalRow {
            id: id.into(),
            created_at,
            expires_at,
            status: status.into(),
            tool_name: "fs.write".into(),
            args_hash: "abc123".into(),
            rule_id: Some("r1".into()),
            token_hash: None,
            resolved_by: None,
            resolved_at: None,
            note: None,
        }
    }

    fn mcp_row(id: &str, name: &str) -> McpServerRow {
        McpServerRow {
            id: id.into(),
            name: name.into(),
            endpoint: "https://mcp.example.com/rpc".into(),
            auth_mode: "bearer".into(),
            auth_encrypted: Some("enc-secret".into()),
            enabled: true,
            status: "ok".into(),
            last_checked_at: None,
            tools_json: None,
            created_at: 1_000,
            updated_at: 1_000,
        }
    }

    fn skill_row(id: &str, name: &str, mode: &str, risk_score: i64) -> SkillManifestRow {
        SkillManifestRow {
            id: id.into(),
            name: name.into(),
            kind: "skill".into(),
            source: "local".into(),
            manifest_json: "{}".into(),
            risk_score,
            risk_band: "high".into(),
            mode: mode.into(),
            findings_json: None,
            created_at: 1_000,
            updated_at: 1_000,
        }
    }

    fn compliance_row(id: &str, created_at: i64) -> ComplianceReportRow {
        ComplianceReportRow {
            id: id.into(),
            framework: "eu-ai-act".into(),
            declared_region: Some("eu".into()),
            period_start: 100,
            period_end: 200,
            sha256: format!("sha-{id}"),
            signature_b64: "c2ln".into(),
            payload_json: "{}".into(),
            created_at,
        }
    }

    #[test]
    fn firewall_policy_crud_default_switching_and_cascade_delete() {
        let db = Db::new_in_memory().unwrap();
        db.upsert_firewall_policy(&fw_policy("fp-z", "Zeta", true))
            .unwrap();
        db.upsert_firewall_policy(&fw_policy("fp-a", "Alpha", false))
            .unwrap();

        let by_id = db.get_firewall_policy("fp-z").unwrap().unwrap();
        assert_eq!(by_id.name, "Zeta");
        assert!(by_id.is_default);
        assert_eq!(by_id.default_verdict, "audit");
        assert!(!by_id.shadow_mode);
        // Policies list in name order, like guardrail policies.
        let names: Vec<String> = db
            .list_firewall_policies()
            .unwrap()
            .into_iter()
            .map(|p| p.name)
            .collect();
        assert_eq!(names, vec!["Alpha".to_string(), "Zeta".to_string()]);

        // A new default demotes the previous one atomically.
        db.upsert_firewall_policy(&fw_policy("fp-a", "Alpha", true))
            .unwrap();
        assert!(db.get_firewall_policy("fp-a").unwrap().unwrap().is_default);
        assert!(!db.get_firewall_policy("fp-z").unwrap().unwrap().is_default);

        // Upsert on the same id updates in place.
        let mut updated = fw_policy("fp-z", "Zeta", false);
        updated.default_verdict = "deny".into();
        updated.shadow_mode = true;
        db.upsert_firewall_policy(&updated).unwrap();
        let fetched = db.get_firewall_policy("fp-z").unwrap().unwrap();
        assert_eq!(fetched.default_verdict, "deny");
        assert!(fetched.shadow_mode);
        assert_eq!(db.list_firewall_policies().unwrap().len(), 2);

        // Deleting a policy cascades to its rules only.
        db.upsert_firewall_rule(&fw_rule("r1", "fp-z", 10)).unwrap();
        db.upsert_firewall_rule(&fw_rule("r2", "fp-z", 20)).unwrap();
        db.upsert_firewall_rule(&fw_rule("r3", "fp-a", 10)).unwrap();
        assert!(db.delete_firewall_policy("fp-z").unwrap());
        assert!(!db.delete_firewall_policy("fp-z").unwrap());
        assert!(db.get_firewall_policy("fp-z").unwrap().is_none());
        assert!(db.list_firewall_rules_by_policy("fp-z").unwrap().is_empty());
        assert_eq!(db.list_firewall_rules_by_policy("fp-a").unwrap().len(), 1);
    }

    #[test]
    fn firewall_rules_upsert_priority_ordering_and_delete() {
        let db = Db::new_in_memory().unwrap();
        db.upsert_firewall_policy(&fw_policy("fp1", "Main", true))
            .unwrap();
        // Inserted out of order; ties on priority break by id.
        db.upsert_firewall_rule(&fw_rule("r-b", "fp1", 20)).unwrap();
        db.upsert_firewall_rule(&fw_rule("r-a", "fp1", 10)).unwrap();
        db.upsert_firewall_rule(&fw_rule("r-c", "fp1", 10)).unwrap();
        db.upsert_firewall_rule(&fw_rule("r-other", "fp2", 1))
            .unwrap();

        let ids: Vec<String> = db
            .list_firewall_rules_by_policy("fp1")
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(
            ids,
            vec!["r-a".to_string(), "r-c".to_string(), "r-b".to_string()]
        );
        // Alias agrees.
        assert_eq!(db.list_firewall_rules("fp1").unwrap().len(), 3);

        // Upsert updates priority/verdict and moves the rule in ordering.
        let mut moved = fw_rule("r-b", "fp1", 5);
        moved.verdict = "deny".into();
        moved.updated_at = 2_000;
        db.upsert_firewall_rule(&moved).unwrap();
        let fetched = db.get_firewall_rule("r-b").unwrap().unwrap();
        assert_eq!(fetched.verdict, "deny");
        assert_eq!(fetched.priority, 5);
        assert_eq!(
            db.list_firewall_rules_by_policy("fp1").unwrap()[0].id,
            "r-b"
        );

        assert!(db.delete_firewall_rule("r-a").unwrap());
        assert!(!db.delete_firewall_rule("r-a").unwrap());
        assert!(db.get_firewall_rule("r-a").unwrap().is_none());
        assert_eq!(db.list_firewall_rules_by_policy("fp1").unwrap().len(), 2);
    }

    #[test]
    fn firewall_events_ordering_filters_count_and_purge() {
        let db = Db::new_in_memory().unwrap();
        db.insert_firewall_event(&fw_event("e1", 100, "allow", "mcp", "fs.read"))
            .unwrap();
        db.insert_firewall_event(&fw_event("e2", 200, "deny", "mcp", "fs.write"))
            .unwrap();
        // Same ts_ms as e2: rowid DESC puts the later insert first.
        db.insert_firewall_event(&fw_event("e3", 200, "allow", "skill", "scan"))
            .unwrap();
        db.insert_firewall_event(&fw_event("e4", 300, "deny", "mcp", "fs.read"))
            .unwrap();

        let ids = |rows: Vec<FirewallEventRow>| rows.into_iter().map(|e| e.id).collect::<Vec<_>>();
        let all = db.list_firewall_events(0, None, None, None).unwrap();
        assert_eq!(
            ids(all),
            vec![
                "e4".to_string(),
                "e3".to_string(),
                "e2".to_string(),
                "e1".to_string()
            ]
        );
        assert_eq!(
            db.list_firewall_events(2, None, None, None).unwrap().len(),
            2
        );

        let denied = db
            .list_firewall_events(100, Some("deny"), None, None)
            .unwrap();
        assert_eq!(ids(denied), vec!["e4".to_string(), "e2".to_string()]);
        let skill = db
            .list_firewall_events(100, None, Some("skill"), None)
            .unwrap();
        assert_eq!(ids(skill), vec!["e3".to_string()]);
        let writes = db
            .list_firewall_events(100, None, None, Some("fs.write"))
            .unwrap();
        assert_eq!(ids(writes), vec!["e2".to_string()]);
        let combined = db
            .list_firewall_events(100, Some("allow"), Some("mcp"), None)
            .unwrap();
        assert_eq!(ids(combined), vec!["e1".to_string()]);

        assert_eq!(db.count_firewall_events_since(200, None).unwrap(), 3);
        assert_eq!(
            db.count_firewall_events_since(200, Some("deny")).unwrap(),
            2
        );
        assert_eq!(db.count_firewall_events_since(0, Some("allow")).unwrap(), 2);
        assert_eq!(db.count_firewall_events_since(301, None).unwrap(), 0);

        // Purge is strict: ts_ms < cutoff (e1 only), then nothing left to purge.
        assert_eq!(db.purge_firewall_events_older_than(200).unwrap(), 1);
        assert_eq!(db.purge_firewall_events_older_than(200).unwrap(), 0);
        assert_eq!(db.count_firewall_events_since(0, None).unwrap(), 3);
    }

    #[test]
    fn firewall_approvals_lifecycle_expire_and_aliases() {
        let db = Db::new_in_memory().unwrap();
        db.create_approval(&fw_approval("a1", 100, 500, "pending"))
            .unwrap();
        db.create_firewall_approval(&fw_approval("a2", 200, 5_000, "pending"))
            .unwrap();
        db.create_firewall_approval(&fw_approval("a3", 300, 500, "approved"))
            .unwrap();
        db.create_firewall_approval(&fw_approval("a4", 400, 500, "pending"))
            .unwrap();

        // Newest first by created_at.
        let ids: Vec<String> = db
            .list_firewall_approvals(None)
            .unwrap()
            .into_iter()
            .map(|a| a.id)
            .collect();
        assert_eq!(
            ids,
            vec![
                "a4".to_string(),
                "a3".to_string(),
                "a2".to_string(),
                "a1".to_string()
            ]
        );
        let pending: Vec<String> = db
            .list_approvals(Some("pending"))
            .unwrap()
            .into_iter()
            .map(|a| a.id)
            .collect();
        assert_eq!(
            pending,
            vec!["a4".to_string(), "a2".to_string(), "a1".to_string()]
        );

        // Resolve stamps resolver fields; missing ids report false.
        assert!(db
            .resolve_firewall_approval("a1", "approved", Some("admin"), Some("ok"))
            .unwrap());
        let resolved = db.get_approval("a1").unwrap().unwrap();
        assert_eq!(resolved.status, "approved");
        assert_eq!(resolved.resolved_by.as_deref(), Some("admin"));
        assert_eq!(resolved.note.as_deref(), Some("ok"));
        assert!(resolved.resolved_at.is_some());
        assert!(db
            .resolve_approval("a2", "denied", Some("admin"), None)
            .unwrap());
        assert!(!db
            .resolve_firewall_approval("missing", "approved", None, None)
            .unwrap());

        // Expiry at now=1000: only pending a4 (expires 500) flips; the
        // terminal approved a3/a1 keep their status despite past expiry.
        assert_eq!(db.expire_old_firewall_approvals(1_000).unwrap(), 1);
        assert_eq!(
            db.get_firewall_approval("a4").unwrap().unwrap().status,
            "expired"
        );
        assert_eq!(
            db.get_firewall_approval("a3").unwrap().unwrap().status,
            "approved"
        );
        assert_eq!(db.expire_old_approvals(1_000).unwrap(), 0);
        assert!(db.get_firewall_approval("missing").unwrap().is_none());
    }

    #[test]
    fn mcp_servers_crud_status_update_and_auth_not_serialized() {
        let db = Db::new_in_memory().unwrap();
        db.upsert_mcp_server(&mcp_row("s1", "zeta")).unwrap();
        db.upsert_mcp_server(&mcp_row("s2", "alpha")).unwrap();

        let fetched = db.get_mcp_server("s1").unwrap().unwrap();
        assert_eq!(fetched.endpoint, "https://mcp.example.com/rpc");
        assert!(fetched.enabled);
        // Opaque ciphertext is readable server-side but never serialized out.
        assert_eq!(fetched.auth_encrypted.as_deref(), Some("enc-secret"));
        let json = serde_json::to_string(&fetched).unwrap();
        assert!(!json.contains("enc-secret"), "auth leaked in JSON: {json}");
        assert!(!json.contains("auth_encrypted"), "auth key in JSON: {json}");

        // Listed by name.
        let names: Vec<String> = db
            .list_mcp_servers()
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(names, vec!["alpha".to_string(), "zeta".to_string()]);

        // Upsert updates in place.
        let mut updated = mcp_row("s1", "zeta");
        updated.endpoint = "https://mcp2.example.com/rpc".into();
        updated.updated_at = 2_000;
        db.upsert_mcp_server(&updated).unwrap();
        assert_eq!(db.list_mcp_servers().unwrap().len(), 2);
        assert_eq!(
            db.get_mcp_server("s1").unwrap().unwrap().endpoint,
            "https://mcp2.example.com/rpc"
        );

        // Status/tools probe update stamps last_checked_at.
        assert!(db
            .update_mcp_server_status_and_tools("s1", "degraded", Some("[\"fs.read\"]"))
            .unwrap());
        let probed = db.get_mcp_server("s1").unwrap().unwrap();
        assert_eq!(probed.status, "degraded");
        assert_eq!(probed.tools_json.as_deref(), Some("[\"fs.read\"]"));
        assert!(probed.last_checked_at.is_some());
        assert!(!db
            .update_mcp_server_status_and_tools("missing", "ok", None)
            .unwrap());

        assert!(db.delete_mcp_server("s1").unwrap());
        assert!(!db.delete_mcp_server("s1").unwrap());
        assert!(db.get_mcp_server("s1").unwrap().is_none());
    }

    #[test]
    fn skill_manifests_crud_and_set_mode() {
        let db = Db::new_in_memory().unwrap();
        db.upsert_skill_manifest(&skill_row("sk1", "zeta", "allow", 80))
            .unwrap();
        db.upsert_skill_manifest(&skill_row("sk2", "alpha", "allow", 10))
            .unwrap();

        let fetched = db.get_skill_manifest("sk1").unwrap().unwrap();
        assert_eq!(fetched.risk_score, 80);
        assert_eq!(fetched.risk_band, "high");
        assert_eq!(fetched.mode, "allow");

        let names: Vec<String> = db
            .list_skill_manifests()
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(names, vec!["alpha".to_string(), "zeta".to_string()]);

        assert!(db.set_skill_manifest_mode("sk1", "quarantine").unwrap());
        assert_eq!(
            db.get_skill_manifest("sk1").unwrap().unwrap().mode,
            "quarantine"
        );
        assert!(!db.set_skill_manifest_mode("missing", "allow").unwrap());

        // Upsert can refresh manifest/risk fields.
        let mut updated = skill_row("sk1", "zeta", "quarantine", 95);
        updated.manifest_json = "{\"name\":\"zeta\",\"v\":2}".into();
        db.upsert_skill_manifest(&updated).unwrap();
        let refreshed = db.get_skill_manifest("sk1").unwrap().unwrap();
        assert_eq!(refreshed.risk_score, 95);
        assert_eq!(db.list_skill_manifests().unwrap().len(), 2);

        assert!(db.delete_skill_manifest("sk2").unwrap());
        assert!(!db.delete_skill_manifest("sk2").unwrap());
        assert!(db.get_skill_manifest("sk2").unwrap().is_none());
    }

    #[test]
    fn compliance_reports_insert_list_ordering_and_get() {
        let db = Db::new_in_memory().unwrap();
        db.insert_compliance_report(&compliance_row("r1", 100))
            .unwrap();
        db.insert_compliance_report(&compliance_row("r2", 300))
            .unwrap();
        db.insert_compliance_report(&compliance_row("r3", 200))
            .unwrap();

        let fetched = db.get_compliance_report("r2").unwrap().unwrap();
        assert_eq!(fetched.framework, "eu-ai-act");
        assert_eq!(fetched.declared_region.as_deref(), Some("eu"));
        assert_eq!(fetched.sha256, "sha-r2");
        assert!(db.get_compliance_report("missing").unwrap().is_none());

        // Newest first by created_at; limit caps, 0 falls back to 100.
        let ids: Vec<String> = db
            .list_compliance_reports(10)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(
            ids,
            vec!["r2".to_string(), "r3".to_string(), "r1".to_string()]
        );
        let capped: Vec<String> = db
            .list_compliance_reports(2)
            .unwrap()
            .into_iter()
            .map(|r| r.id)
            .collect();
        assert_eq!(capped, vec!["r2".to_string(), "r3".to_string()]);
        assert_eq!(db.list_compliance_reports(0).unwrap().len(), 3);
    }
}

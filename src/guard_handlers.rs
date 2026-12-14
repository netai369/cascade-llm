//! Sovereign-governance HTTP handlers: guard utility endpoints (PII
//! detect/redact, classify, filter) and the admin governance API
//! (settings, autonomy, guardrail policies, matches, PII settings,
//! per-key policies, audit log).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{HeaderValue, StatusCode},
    response::Response,
    Json,
};
use serde_json::{json, Value};

use crate::db::{
    AdminAuditRow, ApiKeyPolicyRow, GuardrailMatchFilter, GuardrailMatchRow, GuardrailPolicyRow,
};
use crate::governance::{AutonomyLevel, GovernanceSettings};
use crate::guardrails::{
    bundled_eval_corpus, classify_text_compat, filter_text_compat,
    list_presets as guardrail_presets, run_eval, test_policy_sandbox, validate_policy_config,
    EvalSample, GuardrailPolicyConfig, RuleStage,
};
use crate::pii::{
    canonical_entity, detect_tier1, is_gdpr_compliant, merge_spans, redact_with_spans,
    PiiDetectorConfig, PiiSpan, PlaceholderStyle, SpanSource, ALL_ENTITY_METADATA,
    GDPR_REQUIRED_ENTITIES,
};
use crate::state::{default_active_pii_entities, pii_detector_config_from_db, GatewayState};

static AUDIT_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn new_audit_id() -> String {
    let n = AUDIT_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("aud-{nanos}-{n}")
}

fn json_response(body: Value, status: StatusCode) -> Response {
    let mut resp = Response::new(Body::from(body.to_string()));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static("application/json"));
    resp
}

fn err(status: StatusCode, message: impl Into<String>) -> Response {
    json_response(
        json!({"error": {"message": message.into(), "type": "governance_error", "code": status.as_u16()}}),
        status,
    )
}

fn bad_request(message: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, message)
}

fn db_error() -> Response {
    err(
        StatusCode::INTERNAL_SERVER_ERROR,
        "governance storage error",
    )
}

fn audit(
    state: &GatewayState,
    action: &str,
    target_type: &str,
    target_id: Option<String>,
    summary: Option<String>,
    snapshot: Option<Value>,
) {
    let _ = state.db.insert_admin_audit(&AdminAuditRow {
        id: new_audit_id(),
        ts_ms: now_ms(),
        actor: "admin".to_string(),
        action: action.to_string(),
        target_type: target_type.to_string(),
        target_id,
        summary,
        snapshot_json: snapshot.map(|v| v.to_string()),
    });
}

fn span_to_json(text: &str, span: &PiiSpan) -> Value {
    let mut byte_start = span.start.min(text.len());
    while byte_start > 0 && !text.is_char_boundary(byte_start) {
        byte_start -= 1;
    }
    let mut byte_end = span.end.min(text.len());
    while byte_end > 0 && !text.is_char_boundary(byte_end) {
        byte_end -= 1;
    }
    if byte_end < byte_start {
        byte_end = byte_start;
    }
    let char_start = text[..byte_start].chars().count();
    let char_end = text[..byte_end].chars().count();
    json!({
        "entity_type": span.entity_type,
        "start": char_start,
        "end": char_end,
        "score": span.score,
        "text": span.text,
        "source": match span.source {
            SpanSource::Tier1 => "tier1",
            SpanSource::Tier2Ner => "tier2_ner",
            SpanSource::Custom => "custom",
        },
    })
}

fn record_match(
    state: &GatewayState,
    request_id: Option<String>,
    policy_id: Option<String>,
    rule_type: &str,
    stage: &str,
    action: &str,
    detail: String,
) {
    // Metadata-only audit: never persist the matched raw text.
    let _ = state.db.insert_guardrail_match(&GuardrailMatchRow {
        id: new_audit_id(),
        ts_ms: now_ms(),
        request_id,
        policy_id,
        rule_id: None,
        rule_type: rule_type.to_string(),
        stage: stage.to_string(),
        action: action.to_string(),
        detail,
        matched_text: None,
        false_positive: false,
        latency_ms: 0,
    });
}

fn entities_filter(body: &Value) -> Option<Vec<String>> {
    body.get("entities").and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str())
            .map(canonical_entity)
            .collect::<Vec<_>>()
    })
}

async fn detect_spans(
    state: &Arc<GatewayState>,
    text: &str,
    entities: Option<Vec<String>>,
) -> (Vec<PiiSpan>, PiiDetectorConfig, bool) {
    let mut cfg = pii_detector_config_from_db(&state.db);
    if let Some(list) = entities {
        cfg.enabled_entities = Some(list);
    }
    let mut spans = detect_tier1(text, &cfg);
    let tier2_configured = state.has_tier2_ner_configured().await;
    if tier2_configured {
        if let Ok(tier2) = state.detect_tier2_ner(text).await {
            spans.extend(tier2);
        }
    }
    let merged = merge_spans(text, spans, &cfg.allowlist, &cfg.require_person_context);
    (merged, cfg, tier2_configured)
}

fn active_entities(cfg: &PiiDetectorConfig) -> Vec<String> {
    cfg.enabled_entities
        .clone()
        .unwrap_or_else(default_active_pii_entities)
}

fn text_field<'a>(body: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(s) = body.get(*key).and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn active_policy(state: &GatewayState) -> Option<GuardrailPolicyConfig> {
    if let Ok(Some(row)) = state.db.get_default_guardrail_policy() {
        if let Ok(cfg) = serde_json::from_str::<GuardrailPolicyConfig>(&row.config_json) {
            return Some(cfg);
        }
    }
    if let Ok(rows) = state.db.list_guardrail_policies() {
        for row in rows {
            if !row.enabled {
                continue;
            }
            let hay = format!("{} {}", row.id, row.name).to_ascii_lowercase();
            if hay.contains("security-guard") || hay.contains("security") {
                if let Ok(cfg) = serde_json::from_str::<GuardrailPolicyConfig>(&row.config_json) {
                    return Some(cfg);
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Guard utility endpoints (inference routes)
// ---------------------------------------------------------------------------

pub async fn pii_detect(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(text) = text_field(&body, &["text", "prompt"]) else {
        return bad_request("missing or empty 'text'");
    };
    let (spans, cfg, tier2_configured) = detect_spans(&state, text, entities_filter(&body)).await;
    let request_id = crate::state::new_governance_request_id();
    for span in &spans {
        state.metrics.record_pii_detection(&span.entity_type);
        record_match(
            &state,
            Some(request_id.clone()),
            None,
            "pii",
            "input",
            "flag",
            span.entity_type.clone(),
        );
    }
    json_response(
        json!({
            "entities": spans
                .iter()
                .map(|span| span_to_json(text, span))
                .collect::<Vec<_>>(),
            "count": spans.len(),
            "gdpr_compliant": is_gdpr_compliant(&active_entities(&cfg)),
            "engine": if tier2_configured { "hybrid" } else { "rust" },
        }),
        StatusCode::OK,
    )
}

pub async fn pii_redact(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(text) = text_field(&body, &["text", "prompt"]) else {
        return bad_request("missing or empty 'text'");
    };
    let style = match body.get("placeholder_style") {
        None | Some(Value::Null) => PlaceholderStyle::NetAiRedacted,
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "" | "netai_redacted" | "netai-redacted" | "redacted" => {
                PlaceholderStyle::NetAiRedacted
            }
            "typed" => PlaceholderStyle::Typed,
            "uniform" => PlaceholderStyle::Uniform("[REDACTED]".to_string()),
            _ => {
                return bad_request(
                    "placeholder_style must be 'typed', 'uniform' or 'netai_redacted'",
                )
            }
        },
        Some(Value::Object(map)) => {
            if let Some(u) = map.get("uniform").and_then(|v| v.as_str()) {
                PlaceholderStyle::Uniform(u.to_string())
            } else if map.contains_key("typed") {
                PlaceholderStyle::Typed
            } else {
                PlaceholderStyle::NetAiRedacted
            }
        }
        Some(_) => return bad_request("placeholder_style must be a string or object"),
    };
    let (spans, cfg, _) = detect_spans(&state, text, entities_filter(&body)).await;
    let custom_masks = cfg.custom_masks();
    let redacted_text = redact_with_spans(text, &spans, &style, &custom_masks);
    let request_id = crate::state::new_governance_request_id();
    for span in &spans {
        state.metrics.record_pii_detection(&span.entity_type);
        record_match(
            &state,
            Some(request_id.clone()),
            None,
            "pii",
            "input",
            "flag",
            span.entity_type.clone(),
        );
    }
    json_response(
        json!({
            "redacted_text": redacted_text,
            "detected_entities": spans
                .iter()
                .map(|span| span_to_json(text, span))
                .collect::<Vec<_>>(),
            "redaction_count": spans.len(),
            "gdpr_compliant": is_gdpr_compliant(&active_entities(&cfg)),
        }),
        StatusCode::OK,
    )
}

fn compat_max_chars(policy: &Option<GuardrailPolicyConfig>) -> usize {
    policy
        .as_ref()
        .and_then(|p| p.max_chars)
        .unwrap_or(20000)
        .max(1)
}

pub async fn guard_classify(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(text) = text_field(&body, &["prompt", "text"]) else {
        return bad_request("missing or empty 'prompt'/'text'");
    };
    let policy = active_policy(&state);
    let max_chars = compat_max_chars(&policy);
    let value = classify_text_compat(text, policy.as_ref(), max_chars);
    let should_block = value
        .get("should_block")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let request_id = crate::state::new_governance_request_id();
    if let Some(cats) = value.get("triggered_categories").and_then(|v| v.as_array()) {
        for cat in cats {
            if let Some(cat) = cat.as_str() {
                record_match(
                    &state,
                    Some(request_id.clone()),
                    None,
                    "classify",
                    "input",
                    if should_block { "block" } else { "flag" },
                    cat.to_string(),
                );
            }
        }
    }
    json_response(value, StatusCode::OK)
}

pub async fn guard_filter(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(text) = text_field(&body, &["prompt", "text"]) else {
        return bad_request("missing or empty 'prompt'/'text'");
    };
    let policy = active_policy(&state);
    let max_chars = compat_max_chars(&policy);
    let (code, value) = filter_text_compat(text, policy.as_ref(), max_chars);
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::OK);
    json_response(value, status)
}

// ---------------------------------------------------------------------------
// Admin: governance settings + autonomy
// ---------------------------------------------------------------------------

pub async fn get_governance_settings(State(state): State<Arc<GatewayState>>) -> Response {
    json_response(
        serde_json::to_value(state.governance.get_settings()).unwrap_or_else(|_| json!({})),
        StatusCode::OK,
    )
}

pub async fn put_governance_settings(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    // Partial updates merge into the current settings so omitted fields are
    // preserved; explicit `null` values still clear optional fields.
    let merged = if let Some(obj) = body.as_object() {
        let current =
            serde_json::to_value(state.governance.get_settings()).unwrap_or_else(|_| json!({}));
        let mut merged_obj = current.as_object().cloned().unwrap_or_default();
        for (key, value) in obj {
            merged_obj.insert(key.clone(), value.clone());
        }
        Value::Object(merged_obj)
    } else {
        body.clone()
    };
    if let Some(level) = merged.get("autonomy_level").and_then(|v| v.as_str()) {
        if !level.trim().is_empty() && AutonomyLevel::parse(level).is_none() {
            return bad_request("invalid autonomy_level");
        }
    }
    if let Some(region) = merged.get("declared_region").and_then(|v| v.as_str()) {
        let region = region.trim().to_ascii_lowercase();
        if !region.is_empty() && !GovernanceSettings::VALID_REGIONS.contains(&region.as_str()) {
            return bad_request("invalid declared_region");
        }
    }
    let settings: GovernanceSettings = match serde_json::from_value(merged) {
        Ok(s) => s,
        Err(e) => return bad_request(format!("invalid governance settings: {e}")),
    };
    match state.governance.set_settings(settings) {
        Ok(saved) => {
            audit(
                &state,
                "update_governance_settings",
                "governance",
                None,
                Some("governance settings updated".to_string()),
                Some(json!({"settings": saved})),
            );
            json_response(
                serde_json::to_value(&saved).unwrap_or_else(|_| json!({})),
                StatusCode::OK,
            )
        }
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

fn parse_level(body: &Value) -> Result<AutonomyLevel, Box<Response>> {
    let raw = body.get("level").and_then(|v| v.as_str()).unwrap_or("");
    AutonomyLevel::parse(raw).ok_or_else(|| {
        Box::new(bad_request(
            "level must be 'tight', 'balanced' or 'permissive'",
        ))
    })
}

pub async fn post_autonomy(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let level = match parse_level(&body) {
        Ok(l) => l,
        Err(r) => return *r,
    };
    match state.governance.apply_autonomy("admin", level) {
        Ok(audit_id) => json_response(
            json!({
                "audit_id": audit_id,
                "level": level.as_str(),
                "settings": state.governance.get_settings(),
            }),
            StatusCode::OK,
        ),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

pub async fn simulate_autonomy(
    State(state): State<Arc<GatewayState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let raw = q.get("level").map(|s| s.as_str()).unwrap_or("");
    let Some(level) = AutonomyLevel::parse(raw) else {
        return bad_request("level must be 'tight', 'balanced' or 'permissive'");
    };
    json_response(state.governance.simulate_autonomy(level), StatusCode::OK)
}

pub async fn undo_autonomy(
    State(state): State<Arc<GatewayState>>,
    Path(audit_id): Path<String>,
) -> Response {
    match state.governance.undo_autonomy("admin", &audit_id) {
        Ok(()) => json_response(
            json!({"ok": true, "settings": state.governance.get_settings()}),
            StatusCode::OK,
        ),
        Err(e) => bad_request(e),
    }
}

// ---------------------------------------------------------------------------
// Admin: guardrail policies
// ---------------------------------------------------------------------------

pub async fn list_presets() -> Response {
    json_response(json!({"presets": list_presets_vec()}), StatusCode::OK)
}

fn list_presets_vec() -> Value {
    serde_json::to_value(guardrail_presets()).unwrap_or_else(|_| json!([]))
}

fn policy_row_json(row: &GuardrailPolicyRow) -> Value {
    serde_json::to_value(row).unwrap_or_else(|_| json!({}))
}

pub async fn list_guardrails(State(state): State<Arc<GatewayState>>) -> Response {
    match state.db.list_guardrail_policies() {
        Ok(rows) => {
            let values: Vec<Value> = rows.iter().map(policy_row_json).collect();
            json_response(
                json!({"guardrails": values.clone(), "policies": values, "count": rows.len()}),
                StatusCode::OK,
            )
        }
        Err(_) => db_error(),
    }
}

fn extract_policy_config(body: &Value) -> Result<(GuardrailPolicyConfig, String), Box<Response>> {
    // Accept: {"policy": {...}}, {"config": {...}}, {"config_json": "..."},
    // or a bare GuardrailPolicyConfig object.
    let config_value: Value = if let Some(p) = body.get("policy") {
        p.clone()
    } else if let Some(c) = body.get("config") {
        c.clone()
    } else if let Some(cj) = body.get("config_json").and_then(|v| v.as_str()) {
        match serde_json::from_str::<Value>(cj) {
            Ok(v) => v,
            Err(e) => return Err(Box::new(bad_request(format!("invalid config_json: {e}")))),
        }
    } else {
        body.clone()
    };
    let cfg: GuardrailPolicyConfig = match serde_json::from_value(config_value) {
        Ok(c) => c,
        Err(e) => {
            return Err(Box::new(bad_request(format!(
                "invalid guardrail policy: {e}"
            ))))
        }
    };
    if let Err(e) = validate_policy_config(&cfg) {
        return Err(Box::new(bad_request(e)));
    }
    let config_json = serde_json::to_string(&cfg)
        .map_err(|e| Box::new(err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())))?;
    Ok((cfg, config_json))
}

fn body_bool(body: &Value, key: &str, default: bool) -> bool {
    body.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

pub async fn create_guardrail(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let (_cfg, config_json) = match extract_policy_config(&body) {
        Ok(v) => v,
        Err(r) => return *r,
    };
    let now = now_ms();
    let id = body
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("grp-{}", now));
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| id.clone());
    let row = GuardrailPolicyRow {
        id: id.clone(),
        name: name.clone(),
        enabled: body_bool(&body, "enabled", true),
        is_default: body_bool(&body, "is_default", false),
        log_raw_content: body_bool(&body, "log_raw_content", false),
        config_json: config_json.clone(),
        version: 1,
        created_at: now,
        updated_at: now,
    };
    if state.db.upsert_guardrail_policy(&row).is_err() {
        return db_error();
    }
    let _ = state
        .db
        .insert_guardrail_version(&id, 1, &config_json, Some("admin"));
    audit(
        &state,
        "create_guardrail",
        "guardrail_policy",
        Some(id.clone()),
        Some(format!("guardrail policy '{name}' created")),
        Some(policy_row_json(&row)),
    );
    json_response(policy_row_json(&row), StatusCode::CREATED)
}

pub async fn get_guardrail(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
) -> Response {
    match state.db.get_guardrail_policy(&id) {
        Ok(Some(row)) => json_response(policy_row_json(&row), StatusCode::OK),
        Ok(None) => err(StatusCode::NOT_FOUND, "guardrail policy not found"),
        Err(_) => db_error(),
    }
}

pub async fn update_guardrail(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    let existing = match state.db.get_guardrail_policy(&id) {
        Ok(Some(r)) => r,
        Ok(None) => return err(StatusCode::NOT_FOUND, "guardrail policy not found"),
        Err(_) => return db_error(),
    };
    // Config is optional on update; validate only when supplied.
    let has_config = body.get("policy").is_some()
        || body.get("config").is_some()
        || body.get("config_json").is_some()
        || body.get("rules").is_some();
    let (config_json, new_version) = if has_config {
        match extract_policy_config(&body) {
            Ok((_, cj)) => (cj, existing.version + 1),
            Err(r) => return *r,
        }
    } else {
        (existing.config_json.clone(), existing.version + 1)
    };
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| existing.name.clone());
    let mut row = existing.clone();
    row.name = name.clone();
    row.enabled = body_bool(&body, "enabled", existing.enabled);
    row.is_default = body_bool(&body, "is_default", existing.is_default);
    row.log_raw_content = body_bool(&body, "log_raw_content", existing.log_raw_content);
    row.config_json = config_json.clone();
    row.version = new_version;
    row.updated_at = now_ms();
    if state.db.upsert_guardrail_policy(&row).is_err() {
        return db_error();
    }
    let _ = state
        .db
        .insert_guardrail_version(&id, new_version, &config_json, Some("admin"));
    audit(
        &state,
        "update_guardrail",
        "guardrail_policy",
        Some(id.clone()),
        Some(format!(
            "guardrail policy '{name}' updated to version {new_version}"
        )),
        Some(policy_row_json(&row)),
    );
    json_response(policy_row_json(&row), StatusCode::OK)
}

pub async fn delete_guardrail(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
) -> Response {
    match state.db.delete_guardrail_policy(&id) {
        Ok(true) => {
            audit(
                &state,
                "delete_guardrail",
                "guardrail_policy",
                Some(id.clone()),
                Some(format!("guardrail policy '{id}' deleted")),
                None,
            );
            json_response(json!({"deleted": true, "id": id}), StatusCode::OK)
        }
        Ok(false) => err(StatusCode::NOT_FOUND, "guardrail policy not found"),
        Err(_) => db_error(),
    }
}

pub async fn guardrail_history(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
) -> Response {
    match state.db.list_guardrail_versions(&id) {
        Ok(rows) => {
            let values: Vec<Value> = rows
                .iter()
                .map(|r| serde_json::to_value(r).unwrap_or_else(|_| json!({})))
                .collect();
            json_response(
                json!({"versions": values.clone(), "history": values, "count": rows.len()}),
                StatusCode::OK,
            )
        }
        Err(_) => db_error(),
    }
}

pub async fn revert_guardrail(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    let Some(version) = body.get("version").and_then(|v| v.as_i64()) else {
        return bad_request("missing 'version'");
    };
    let existing = match state.db.get_guardrail_policy(&id) {
        Ok(Some(r)) => r,
        Ok(None) => return err(StatusCode::NOT_FOUND, "guardrail policy not found"),
        Err(_) => return db_error(),
    };
    let ver = match state.db.get_guardrail_version(&id, version) {
        Ok(Some(v)) => v,
        Ok(None) => return err(StatusCode::NOT_FOUND, "guardrail version not found"),
        Err(_) => return db_error(),
    };
    let cfg: GuardrailPolicyConfig = match serde_json::from_str(&ver.config_json) {
        Ok(c) => c,
        Err(e) => return bad_request(format!("stored version is invalid: {e}")),
    };
    if let Err(e) = validate_policy_config(&cfg) {
        return bad_request(e);
    }
    let config_json = serde_json::to_string(&cfg).unwrap_or_else(|_| ver.config_json.clone());
    let new_version = existing.version + 1;
    let mut row = existing.clone();
    row.config_json = config_json.clone();
    row.version = new_version;
    row.updated_at = now_ms();
    if state.db.upsert_guardrail_policy(&row).is_err() {
        return db_error();
    }
    let _ = state
        .db
        .insert_guardrail_version(&id, new_version, &config_json, Some("admin"));
    audit(
        &state,
        "revert_guardrail",
        "guardrail_policy",
        Some(id.clone()),
        Some(format!(
            "guardrail policy '{id}' reverted to version {version} as {new_version}"
        )),
        Some(policy_row_json(&row)),
    );
    json_response(policy_row_json(&row), StatusCode::OK)
}

fn parse_stage(raw: &str) -> Option<RuleStage> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "input" => Some(RuleStage::Input),
        "output" => Some(RuleStage::Output),
        "both" => Some(RuleStage::Both),
        _ => None,
    }
}

pub async fn test_guardrail(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(text) = text_field(&body, &["text", "prompt"]) else {
        return bad_request("missing or empty 'text'");
    };
    let stage_raw = body
        .get("stage")
        .and_then(|v| v.as_str())
        .unwrap_or("input");
    let Some(stage) = parse_stage(stage_raw) else {
        return bad_request("stage must be 'input', 'output' or 'both'");
    };
    let policy: GuardrailPolicyConfig = if body.get("policy").is_some() {
        match extract_policy_config(
            &json!({"policy": body.get("policy").cloned().unwrap_or(Value::Null)}),
        ) {
            Ok((cfg, _)) => cfg,
            Err(r) => return *r,
        }
    } else if let Some(pid) = body.get("policy_id").and_then(|v| v.as_str()) {
        match state.db.get_guardrail_policy(pid) {
            Ok(Some(row)) => {
                match serde_json::from_str::<GuardrailPolicyConfig>(&row.config_json) {
                    Ok(c) => c,
                    Err(e) => return bad_request(format!("stored policy is invalid: {e}")),
                }
            }
            Ok(None) => return err(StatusCode::NOT_FOUND, "guardrail policy not found"),
            Err(_) => return db_error(),
        }
    } else {
        active_policy(&state).unwrap_or_default()
    };
    let observe = state.governance.get_settings().observe_mode;
    let decision = test_policy_sandbox(
        &policy,
        stage,
        text,
        &crate::pii::DEFAULT_ALLOWLIST,
        observe,
    );
    json_response(
        serde_json::to_value(&decision).unwrap_or_else(|_| json!({})),
        StatusCode::OK,
    )
}

pub async fn eval_guardrail(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    let row = match state.db.get_guardrail_policy(&id) {
        Ok(Some(r)) => r,
        Ok(None) => return err(StatusCode::NOT_FOUND, "guardrail policy not found"),
        Err(_) => return db_error(),
    };
    let cfg: GuardrailPolicyConfig = match serde_json::from_str(&row.config_json) {
        Ok(c) => c,
        Err(e) => return bad_request(format!("stored policy is invalid: {e}")),
    };
    let submitted_value = body
        .get("samples")
        .or_else(|| body.get("corpus"))
        .or_else(|| body.get("jsonl"));
    let submitted: Option<Vec<EvalSample>> = match submitted_value {
        Some(Value::String(text)) => {
            let mut parsed = Vec::new();
            for line in text.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<EvalSample>(line) {
                    Ok(sample) => parsed.push(sample),
                    Err(e) => return bad_request(format!("invalid eval samples: {e}")),
                }
            }
            Some(parsed)
        }
        Some(value) => match serde_json::from_value::<Vec<EvalSample>>(value.clone()) {
            Ok(samples) => Some(samples),
            Err(_) => return bad_request("invalid eval samples"),
        },
        None => None,
    };
    let samples: &[EvalSample] = match &submitted {
        Some(s) => s.as_slice(),
        None => bundled_eval_corpus(),
    };
    let report = run_eval(&cfg, samples, &crate::pii::DEFAULT_ALLOWLIST);
    json_response(
        serde_json::to_value(&report).unwrap_or_else(|_| json!({})),
        StatusCode::OK,
    )
}

// ---------------------------------------------------------------------------
// Admin: guardrail matches
// ---------------------------------------------------------------------------

fn parse_query_i64(q: &HashMap<String, String>, key: &str) -> Option<i64> {
    q.get(key).and_then(|s| s.trim().parse::<i64>().ok())
}

fn match_filter_from_query(q: &HashMap<String, String>, limit: usize) -> GuardrailMatchFilter {
    GuardrailMatchFilter {
        policy_id: q.get("policy_id").cloned().filter(|s| !s.is_empty()),
        rule_type: q.get("rule_type").cloned().filter(|s| !s.is_empty()),
        action: q.get("action").cloned().filter(|s| !s.is_empty()),
        stage: q.get("stage").cloned().filter(|s| !s.is_empty()),
        since_ms: parse_query_i64(q, "since_ms"),
        limit,
    }
}

fn match_row_json(row: &GuardrailMatchRow) -> Value {
    serde_json::to_value(row).unwrap_or_else(|_| json!({}))
}

pub async fn list_matches(
    State(state): State<Arc<GatewayState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let limit = parse_query_i64(&q, "limit")
        .filter(|n| *n > 0)
        .map(|n| (n as usize).min(1000))
        .unwrap_or(100);
    let filter = match_filter_from_query(&q, limit);
    match state.db.list_guardrail_matches(&filter) {
        Ok(rows) => {
            let values: Vec<Value> = rows.iter().map(match_row_json).collect();
            json_response(
                json!({"matches": values, "count": rows.len()}),
                StatusCode::OK,
            )
        }
        Err(_) => db_error(),
    }
}

pub async fn match_stats(
    State(state): State<Arc<GatewayState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let since = parse_query_i64(&q, "since_ms").unwrap_or(0);
    match state.db.guardrail_match_stats(since) {
        Ok(mut stats) => {
            let nested = stats.clone();
            if let Some(obj) = stats.as_object_mut() {
                obj.insert("stats".to_string(), nested);
            }
            json_response(stats, StatusCode::OK)
        }
        Err(_) => db_error(),
    }
}

fn csv_escape(cell: &str) -> String {
    let mut out = String::new();
    // Neutralize spreadsheet formula injection.
    if cell.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        out.push('\'');
    }
    out.push_str(cell);
    if out.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", out.replace('"', "\"\""))
    } else {
        out
    }
}

pub async fn export_matches(
    State(state): State<Arc<GatewayState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let filter = match_filter_from_query(&q, 10000);
    let rows = match state.db.list_guardrail_matches(&filter) {
        Ok(r) => r,
        Err(_) => return db_error(),
    };
    let mut csv = String::from(
        "id,ts_ms,request_id,policy_id,rule_id,rule_type,stage,action,detail,matched_text,false_positive,latency_ms\n",
    );
    for row in &rows {
        let cells = [
            row.id.clone(),
            row.ts_ms.to_string(),
            row.request_id.clone().unwrap_or_default(),
            row.policy_id.clone().unwrap_or_default(),
            row.rule_id.clone().unwrap_or_default(),
            row.rule_type.clone(),
            row.stage.clone(),
            row.action.clone(),
            row.detail.clone(),
            row.matched_text.clone().unwrap_or_default(),
            row.false_positive.to_string(),
            row.latency_ms.to_string(),
        ];
        let line: Vec<String> = cells.iter().map(|c| csv_escape(c)).collect();
        csv.push_str(&line.join(","));
        csv.push('\n');
    }
    let mut resp = Response::new(Body::from(csv));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut()
        .insert("content-type", HeaderValue::from_static("text/csv"));
    resp
}

pub async fn mark_match_fp(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
) -> Response {
    match state.db.mark_guardrail_match_fp(&id, true) {
        Ok(true) => json_response(json!({"id": id, "false_positive": true}), StatusCode::OK),
        Ok(false) => err(StatusCode::NOT_FOUND, "guardrail match not found"),
        Err(_) => db_error(),
    }
}

pub async fn unmark_match_fp(
    State(state): State<Arc<GatewayState>>,
    Path(id): Path<String>,
) -> Response {
    match state.db.mark_guardrail_match_fp(&id, false) {
        Ok(true) => json_response(json!({"id": id, "false_positive": false}), StatusCode::OK),
        Ok(false) => err(StatusCode::NOT_FOUND, "guardrail match not found"),
        Err(_) => db_error(),
    }
}

// ---------------------------------------------------------------------------
// Admin: PII settings
// ---------------------------------------------------------------------------

fn pii_settings_value(state: &GatewayState) -> Value {
    let cfg = pii_detector_config_from_db(&state.db);
    let active = active_entities(&cfg);
    let active_set: std::collections::HashSet<&str> = active.iter().map(|s| s.as_str()).collect();
    let entities: Vec<Value> = ALL_ENTITY_METADATA
        .iter()
        .map(|(id, name, group, description, gdpr_required)| {
            json!({
                "id": id,
                "name": name,
                "group": group,
                "description": description,
                "gdpr_required": gdpr_required,
                "active": active_set.contains(id),
            })
        })
        .collect();
    json!({
        "enabled_entities": active,
        "active_entities": active,
        "entities": entities,
        "all_entities": ALL_ENTITY_METADATA.iter().map(|(id, ..)| *id).collect::<Vec<_>>(),
        "gdpr_compliant": is_gdpr_compliant(&cfg.enabled_entities.clone().unwrap_or_else(default_active_pii_entities)),
        "gdpr_required_entities": GDPR_REQUIRED_ENTITIES,
        "require_person_context": cfg.require_person_context,
        "allowlist_count": cfg.allowlist.custom_phrases.len(),
        "allowlist": cfg.allowlist.custom_phrases,
    })
}

pub async fn get_pii_settings(State(state): State<Arc<GatewayState>>) -> Response {
    json_response(pii_settings_value(&state), StatusCode::OK)
}

fn parse_string_array(body: &Value, key: &str) -> Result<Option<Vec<String>>, Box<Response>> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => Ok(Some(
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect(),
        )),
        Some(_) => Err(Box::new(bad_request(format!(
            "'{key}' must be an array of strings"
        )))),
    }
}

pub async fn put_pii_settings(
    State(state): State<Arc<GatewayState>>,
    Json(body): Json<Value>,
) -> Response {
    let enabled = match parse_string_array(&body, "enabled_entities") {
        Ok(v) => v,
        Err(r) => return *r,
    };
    let mut canonical_enabled: Vec<String> = Vec::new();
    if let Some(list) = &enabled {
        for name in list {
            let canon = canonical_entity(name);
            if !ALL_ENTITY_METADATA.iter().any(|(id, ..)| *id == canon) {
                return bad_request(format!("unknown PII entity '{name}'"));
            }
            canonical_enabled.push(canon);
        }
    }
    let require_ctx = match parse_string_array(&body, "require_person_context") {
        Ok(v) => v.unwrap_or_default(),
        Err(r) => return *r,
    }
    .iter()
    .map(|s| canonical_entity(s))
    .collect::<Vec<_>>();
    let allowlist = match parse_string_array(&body, "allowlist")
        .or_else(|_| parse_string_array(&body, "allowlist_phrases"))
    {
        Ok(v) => v.unwrap_or_default(),
        Err(r) => return *r,
    };
    let mut stored = json!({
        "require_person_context": require_ctx,
        "allowlist": allowlist,
    });
    if enabled.is_some() {
        stored["enabled_entities"] = json!(canonical_enabled);
    }
    let raw = stored.to_string();
    if state.db.save_config("pii_settings", &raw).is_err() {
        return db_error();
    }
    audit(
        &state,
        "update_pii_settings",
        "pii_settings",
        None,
        Some("PII detector settings updated".to_string()),
        Some(stored),
    );
    json_response(pii_settings_value(&state), StatusCode::OK)
}

// ---------------------------------------------------------------------------
// Admin: per-key policies
// ---------------------------------------------------------------------------

fn key_policy_json(row: &ApiKeyPolicyRow) -> Value {
    serde_json::to_value(row).unwrap_or_else(|_| json!({}))
}

pub async fn list_key_policies(State(state): State<Arc<GatewayState>>) -> Response {
    match state.db.list_api_key_policies() {
        Ok(rows) => {
            let values: Vec<Value> = rows.iter().map(key_policy_json).collect();
            json_response(
                json!({"key_policies": values.clone(), "key-policies": values, "count": rows.len()}),
                StatusCode::OK,
            )
        }
        Err(_) => db_error(),
    }
}

pub async fn get_key_policy(
    State(state): State<Arc<GatewayState>>,
    Path(key_hash): Path<String>,
) -> Response {
    match state.db.get_api_key_policy(&key_hash) {
        Ok(Some(row)) => json_response(key_policy_json(&row), StatusCode::OK),
        Ok(None) => err(StatusCode::NOT_FOUND, "api key policy not found"),
        Err(_) => db_error(),
    }
}

pub async fn put_key_policy(
    State(state): State<Arc<GatewayState>>,
    Path(key_hash): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    let existing = state.db.get_api_key_policy(&key_hash).ok().flatten();
    let cloak_mode_raw = body
        .get("cloak_mode")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_else(|| {
            existing
                .as_ref()
                .map(|r| r.cloak_mode.clone())
                .unwrap_or_else(|| "inherit".to_string())
        });
    if !matches!(cloak_mode_raw.as_str(), "inherit" | "on" | "off") {
        return bad_request("cloak_mode must be 'inherit', 'on' or 'off'");
    }
    if let Some(region) = body.get("residency_region").and_then(|v| v.as_str()) {
        let region = region.trim().to_ascii_lowercase();
        if !region.is_empty() && !GovernanceSettings::VALID_REGIONS.contains(&region.as_str()) {
            return bad_request("invalid residency_region");
        }
    }
    let allowed_models_json: Option<String> = if let Some(v) = body.get("allowed_models") {
        match v {
            Value::Array(_) => Some(v.to_string()),
            Value::String(s) => Some(s.clone()),
            _ => return bad_request("allowed_models must be an array"),
        }
    } else if let Some(s) = body.get("allowed_models_json").and_then(|v| v.as_str()) {
        Some(s.to_string())
    } else {
        existing
            .as_ref()
            .and_then(|r| r.allowed_models_json.clone())
    };
    let opt_str = |key: &str, existing: &Option<String>| -> Option<String> {
        match body.get(key) {
            Some(Value::Null) => None,
            Some(v) => v
                .as_str()
                .map(|s| s.to_string())
                .or_else(|| existing.clone()),
            None => existing.clone(),
        }
    };
    let row = ApiKeyPolicyRow {
        key_hash: key_hash.clone(),
        label: opt_str("label", &existing.as_ref().and_then(|r| r.label.clone())),
        guardrail_id: opt_str(
            "guardrail_id",
            &existing.as_ref().and_then(|r| r.guardrail_id.clone()),
        ),
        firewall_policy_id: opt_str(
            "firewall_policy_id",
            &existing.as_ref().and_then(|r| r.firewall_policy_id.clone()),
        ),
        cloak_mode: cloak_mode_raw,
        allow_cloak_opt_out: body_bool(
            &body,
            "allow_cloak_opt_out",
            existing
                .as_ref()
                .map(|r| r.allow_cloak_opt_out)
                .unwrap_or(false),
        ),
        allowed_models_json,
        residency_region: opt_str(
            "residency_region",
            &existing.as_ref().and_then(|r| r.residency_region.clone()),
        ),
        zdr_required: body_bool(
            &body,
            "zdr_required",
            existing.as_ref().map(|r| r.zdr_required).unwrap_or(false),
        ),
        scope: body
            .get("scope")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| existing.as_ref().map(|r| r.scope.clone()))
            .unwrap_or_else(|| "inference".to_string()),
        updated_at: now_ms(),
    };
    if state.db.upsert_api_key_policy(&row).is_err() {
        return db_error();
    }
    audit(
        &state,
        "upsert_key_policy",
        "api_key_policy",
        Some(key_hash.clone()),
        Some(format!("api key policy for '{key_hash}' updated")),
        Some(key_policy_json(&row)),
    );
    json_response(key_policy_json(&row), StatusCode::OK)
}

pub async fn delete_key_policy(
    State(state): State<Arc<GatewayState>>,
    Path(key_hash): Path<String>,
) -> Response {
    match state.db.delete_api_key_policy(&key_hash) {
        Ok(true) => {
            audit(
                &state,
                "delete_key_policy",
                "api_key_policy",
                Some(key_hash.clone()),
                Some(format!("api key policy for '{key_hash}' deleted")),
                None,
            );
            json_response(
                json!({"deleted": true, "key_hash": key_hash}),
                StatusCode::OK,
            )
        }
        Ok(false) => err(StatusCode::NOT_FOUND, "api key policy not found"),
        Err(_) => db_error(),
    }
}

// ---------------------------------------------------------------------------
// Admin: audit log
// ---------------------------------------------------------------------------

pub async fn list_audit(
    State(state): State<Arc<GatewayState>>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let limit = parse_query_i64(&q, "limit")
        .filter(|n| *n > 0)
        .map(|n| (n as usize).min(1000))
        .unwrap_or(100);
    match state.db.list_admin_audit(limit) {
        Ok(rows) => {
            let values: Vec<Value> = rows
                .iter()
                .map(|r| serde_json::to_value(r).unwrap_or_else(|_| json!({})))
                .collect();
            json_response(
                json!({"audit": values.clone(), "entries": values, "count": rows.len()}),
                StatusCode::OK,
            )
        }
        Err(_) => db_error(),
    }
}

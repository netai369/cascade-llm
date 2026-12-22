//! Pure, DB-free agent-firewall engine: rule/sequence evaluation, anomaly
//! tracking and OpenAI tool-call extraction/stripping.

use std::collections::{HashMap, VecDeque};

use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::crypto::sha256_hex;

const HISTORY_CAP: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    Inbound,
    Response,
    Mcp,
    Egress,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Allow,
    Audit,
    Block,
    Redact,
    RequireApproval,
    CapCost,
}

/// Sequence rule verdict (subset kept for API compatibility);
/// `SequenceRule::verdict` itself uses the full [`Verdict`] type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SequenceVerdict {
    Allow,
    Block,
    Redact,
    RequireApproval,
}

impl From<SequenceVerdict> for Verdict {
    fn from(v: SequenceVerdict) -> Self {
        match v {
            SequenceVerdict::Allow => Verdict::Allow,
            SequenceVerdict::Block => Verdict::Block,
            SequenceVerdict::Redact => Verdict::Redact,
            SequenceVerdict::RequireApproval => Verdict::RequireApproval,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewallRule {
    pub id: String,
    pub priority: i32,
    pub label: String,
    #[serde(default)]
    pub surface: Option<Surface>,
    pub tool_glob: String,
    #[serde(default)]
    pub skill_glob: Option<String>,
    pub verdict: Verdict,
    #[serde(default)]
    pub arg_regex: Option<String>,
    #[serde(default)]
    pub max_cost_usd: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceRule {
    pub id: String,
    pub label: String,
    pub steps: Vec<String>,
    pub window_secs: u64,
    pub verdict: Verdict,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewallPolicy {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub default_verdict: Verdict,
    #[serde(default)]
    pub shadow_mode: bool,
    #[serde(default)]
    pub rules: Vec<FirewallRule>,
    #[serde(default)]
    pub sequence_rules: Vec<SequenceRule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub skill: Option<String>,
    #[serde(default)]
    pub args_json: Value,
}

/// Recent tool names with timestamps (ms), oldest first, capped.
#[derive(Debug, Clone)]
pub struct SessionHistory {
    cap: usize,
    entries: VecDeque<(String, u64)>,
}

impl Default for SessionHistory {
    fn default() -> Self {
        Self {
            cap: HISTORY_CAP,
            entries: VecDeque::new(),
        }
    }
}

impl SessionHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            cap: if cap == 0 { HISTORY_CAP } else { cap },
            entries: VecDeque::new(),
        }
    }

    pub fn push(&mut self, tool: impl Into<String>, ts_ms: u64) {
        while self.cap > 0 && self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back((tool.into(), ts_ms));
    }

    pub fn newest_ts(&self, tool: &str) -> Option<u64> {
        self.entries
            .iter()
            .rev()
            .find(|(n, _)| n == tool)
            .map(|(_, ts)| *ts)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub verdict: Verdict,
    pub rule_id: Option<String>,
    pub reason: String,
    pub shadow: bool,
    pub effective_verdict: Verdict,
}

/// Case-insensitive glob: `*` any run, `?` one char.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_lowercase().chars().collect();
    let t: Vec<char> = text.to_lowercase().chars().collect();
    let (mut pi, mut ti) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn canonical(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push(':');
                canonical(&m[k], out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical(x, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// sha256 over key-sorted canonical JSON of the call arguments.
pub fn args_hash(call: &ToolCall) -> String {
    let mut s = String::new();
    canonical(&call.args_json, &mut s);
    sha256_hex(s.as_bytes())
}

fn rule_matches(rule: &FirewallRule, surface: Surface, call: &ToolCall) -> bool {
    if rule.surface.is_some_and(|s| s != surface) || !glob_match(&rule.tool_glob, &call.name) {
        return false;
    }
    if let Some(g) = &rule.skill_glob {
        if !call.skill.as_deref().is_some_and(|s| glob_match(g, s)) {
            return false;
        }
    }
    if let Some(re) = &rule.arg_regex {
        // Invalid regex never matches (fail-safe against rule corruption is the validator's job).
        let Ok(re) = RegexBuilder::new(re).case_insensitive(true).build() else {
            return false;
        };
        if !re.is_match(&call.args_json.to_string()) {
            return false;
        }
    }
    if let Some(max) = rule.max_cost_usd {
        let cost = call
            .args_json
            .get("cost_usd")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if rule.verdict == Verdict::CapCost && cost <= max {
            return false;
        }
    }
    true
}

fn sequence_matches(
    seq: &SequenceRule,
    call: &ToolCall,
    hist: &SessionHistory,
    now_ms: u64,
) -> bool {
    let Some((last, earlier)) = seq.steps.split_last() else {
        return false;
    };
    if !glob_match(last, &call.name) {
        return false;
    }
    let cutoff = now_ms.saturating_sub(seq.window_secs.saturating_mul(1000));
    let mut idx = 0;
    for (name, ts) in &hist.entries {
        if *ts < cutoff {
            continue;
        }
        if idx < earlier.len() && glob_match(&earlier[idx], name) {
            idx += 1;
        }
    }
    idx == earlier.len()
}

fn finish(
    policy: &FirewallPolicy,
    verdict: Verdict,
    rule_id: Option<String>,
    reason: String,
) -> Decision {
    Decision {
        verdict,
        rule_id,
        reason,
        shadow: policy.shadow_mode,
        effective_verdict: if policy.shadow_mode {
            Verdict::Allow
        } else {
            verdict
        },
    }
}

pub fn evaluate(
    policy: &FirewallPolicy,
    surface: Surface,
    call: &ToolCall,
    history: &SessionHistory,
    now_ms: u64,
) -> Decision {
    if !policy.enabled {
        return Decision {
            verdict: Verdict::Allow,
            rule_id: None,
            reason: "policy disabled".into(),
            shadow: false,
            effective_verdict: Verdict::Allow,
        };
    }
    let mut rules: Vec<&FirewallRule> = policy.rules.iter().collect();
    rules.sort_by_key(|r| r.priority);
    if let Some(r) = rules.into_iter().find(|r| rule_matches(r, surface, call)) {
        return finish(
            policy,
            r.verdict,
            Some(r.id.clone()),
            format!("rule: {}", r.label),
        );
    }
    if let Some(s) = policy
        .sequence_rules
        .iter()
        .find(|s| sequence_matches(s, call, history, now_ms))
    {
        return finish(
            policy,
            s.verdict,
            Some(s.id.clone()),
            format!("sequence: {}", s.label),
        );
    }
    finish(
        policy,
        policy.default_verdict,
        None,
        "default verdict".into(),
    )
}

/// Counts calls per tool inside a fixed window; flags when count exceeds threshold.
#[derive(Debug, Clone)]
pub struct AnomalyTracker {
    window_ms: u64,
    threshold: usize,
    calls: HashMap<String, VecDeque<u64>>,
}

impl AnomalyTracker {
    pub fn new(window_secs: u64, threshold: usize) -> Self {
        Self {
            window_ms: window_secs.saturating_mul(1000),
            threshold,
            calls: HashMap::new(),
        }
    }

    /// Records a call; true when calls in the window now exceed the threshold.
    pub fn record(&mut self, tool: &str, now_ms: u64) -> bool {
        let q = self.calls.entry(tool.to_lowercase()).or_default();
        let cutoff = now_ms.saturating_sub(self.window_ms);
        while q.front().is_some_and(|t| *t < cutoff) {
            q.pop_front();
        }
        q.push_back(now_ms);
        q.len() > self.threshold
    }
}

fn calls_from_array(arr: &[Value], out: &mut Vec<ToolCall>) {
    for tc in arr {
        let Some(f) = tc.get("function") else {
            continue;
        };
        let Some(name) = f.get("name").and_then(Value::as_str) else {
            continue;
        };
        let args = match f.get("arguments") {
            Some(Value::String(s)) => {
                serde_json::from_str(s).unwrap_or_else(|_| json!({ "_raw": s }))
            }
            Some(v) => v.clone(),
            None => Value::Null,
        };
        out.push(ToolCall {
            name: name.to_string(),
            skill: None,
            args_json: args,
        });
    }
}

/// Collects tool calls from request messages and from response choices.
pub fn extract_tool_calls_from_openai_request(v: &Value) -> Vec<ToolCall> {
    let mut out = Vec::new();
    if let Some(msgs) = v.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(a) = m.get("tool_calls").and_then(Value::as_array) {
                calls_from_array(a, &mut out);
            }
        }
    }
    if let Some(choices) = v.get("choices").and_then(Value::as_array) {
        for c in choices {
            if let Some(a) = c.pointer("/message/tool_calls").and_then(Value::as_array) {
                calls_from_array(a, &mut out);
            }
        }
    }
    out
}

/// Removes tool calls whose function name is in `blocked`; returns removed count.
pub fn strip_tool_calls_from_response(v: &mut Value, blocked: &[String]) -> usize {
    let mut removed = 0;
    let Some(choices) = v.get_mut("choices").and_then(Value::as_array_mut) else {
        return 0;
    };
    for c in choices {
        let Some(arr) = c
            .pointer_mut("/message/tool_calls")
            .and_then(Value::as_array_mut)
        else {
            continue;
        };
        let before = arr.len();
        arr.retain(|tc| {
            let n = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or("");
            !blocked.iter().any(|b| b.eq_ignore_ascii_case(n))
        });
        removed += before - arr.len();
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            name: name.into(),
            skill: None,
            args_json: args,
        }
    }

    fn rule(id: &str, prio: i32, glob: &str, verdict: Verdict) -> FirewallRule {
        FirewallRule {
            id: id.into(),
            priority: prio,
            label: id.into(),
            surface: None,
            tool_glob: glob.into(),
            skill_glob: None,
            verdict,
            arg_regex: None,
            max_cost_usd: None,
        }
    }

    fn policy(rules: Vec<FirewallRule>) -> FirewallPolicy {
        FirewallPolicy {
            id: "p".into(),
            name: "p".into(),
            enabled: true,
            default_verdict: Verdict::Allow,
            shadow_mode: false,
            rules,
            sequence_rules: vec![],
        }
    }

    #[test]
    fn glob_basics() {
        assert!(glob_match("*", "anything"));
        assert!(glob_match("read_*", "READ_secret"));
        assert!(glob_match("a?c", "abc"));
        assert!(!glob_match("a?c", "ac"));
        assert!(glob_match("*post*", "http_post_json"));
        assert!(!glob_match("read_*", "write_file"));
        assert!(glob_match("", ""));
        assert!(!glob_match("", "x"));
    }

    #[test]
    fn serde_snake_case() {
        assert_eq!(
            serde_json::to_string(&Verdict::RequireApproval).unwrap(),
            "\"require_approval\""
        );
        assert_eq!(serde_json::to_string(&Surface::Mcp).unwrap(), "\"mcp\"");
        let v: Verdict = serde_json::from_str("\"cap_cost\"").unwrap();
        assert_eq!(v, Verdict::CapCost);
    }

    #[test]
    fn default_verdict_when_no_match() {
        let mut p = policy(vec![rule("r", 1, "rm", Verdict::Block)]);
        p.default_verdict = Verdict::Audit;
        let d = evaluate(
            &p,
            Surface::Mcp,
            &call("ls", Value::Null),
            &SessionHistory::new(),
            0,
        );
        assert_eq!(d.verdict, Verdict::Audit);
        assert!(d.rule_id.is_none());
    }

    #[test]
    fn priority_ascending_first_match_wins() {
        let p = policy(vec![
            rule("late", 10, "*", Verdict::Allow),
            rule("early", 1, "shell*", Verdict::Block),
        ]);
        let d = evaluate(
            &p,
            Surface::Mcp,
            &call("shell_exec", Value::Null),
            &SessionHistory::new(),
            0,
        );
        assert_eq!(d.verdict, Verdict::Block);
        assert_eq!(d.rule_id.as_deref(), Some("early"));
    }

    #[test]
    fn surface_filter() {
        let mut r = rule("r", 1, "*", Verdict::Block);
        r.surface = Some(Surface::Egress);
        let p = policy(vec![r]);
        let h = SessionHistory::new();
        let c = call("x", Value::Null);
        assert_eq!(
            evaluate(&p, Surface::Mcp, &c, &h, 0).verdict,
            Verdict::Allow
        );
        assert_eq!(
            evaluate(&p, Surface::Egress, &c, &h, 0).verdict,
            Verdict::Block
        );
    }

    #[test]
    fn skill_glob_requires_skill() {
        let mut r = rule("r", 1, "*", Verdict::Block);
        r.skill_glob = Some("untrusted-*".into());
        let p = policy(vec![r]);
        let h = SessionHistory::new();
        let mut c = call("x", Value::Null);
        assert_eq!(
            evaluate(&p, Surface::Mcp, &c, &h, 0).verdict,
            Verdict::Allow
        );
        c.skill = Some("Untrusted-pdf".into());
        assert_eq!(
            evaluate(&p, Surface::Mcp, &c, &h, 0).verdict,
            Verdict::Block
        );
    }

    #[test]
    fn arg_regex_match_and_invalid_regex() {
        let mut r = rule("r", 1, "*", Verdict::Redact);
        r.arg_regex = Some(r"AKIA[0-9A-Z]{4}".into());
        let p = policy(vec![r.clone()]);
        let h = SessionHistory::new();
        let hit = call("t", json!({"k": "akiaABCD"}));
        let miss = call("t", json!({"k": "nothing"}));
        assert_eq!(
            evaluate(&p, Surface::Inbound, &hit, &h, 0).verdict,
            Verdict::Redact
        );
        assert_eq!(
            evaluate(&p, Surface::Inbound, &miss, &h, 0).verdict,
            Verdict::Allow
        );
        r.arg_regex = Some("(".into());
        let p = policy(vec![r]);
        assert_eq!(
            evaluate(&p, Surface::Inbound, &hit, &h, 0).verdict,
            Verdict::Allow
        );
    }

    #[test]
    fn cap_cost_only_over_limit() {
        let mut r = rule("r", 1, "*", Verdict::CapCost);
        r.max_cost_usd = Some(1.0);
        let p = policy(vec![r]);
        let h = SessionHistory::new();
        assert_eq!(
            evaluate(
                &p,
                Surface::Mcp,
                &call("t", json!({"cost_usd": 0.5})),
                &h,
                0
            )
            .verdict,
            Verdict::Allow
        );
        assert_eq!(
            evaluate(
                &p,
                Surface::Mcp,
                &call("t", json!({"cost_usd": 2.0})),
                &h,
                0
            )
            .verdict,
            Verdict::CapCost
        );
    }

    #[test]
    fn shadow_mode_records_but_allows() {
        let mut p = policy(vec![rule("r", 1, "*", Verdict::Block)]);
        p.shadow_mode = true;
        let d = evaluate(
            &p,
            Surface::Mcp,
            &call("t", Value::Null),
            &SessionHistory::new(),
            0,
        );
        assert_eq!(d.verdict, Verdict::Block);
        assert_eq!(d.effective_verdict, Verdict::Allow);
        assert!(d.shadow);
    }

    #[test]
    fn disabled_policy_allows() {
        let mut p = policy(vec![rule("r", 1, "*", Verdict::Block)]);
        p.enabled = false;
        let d = evaluate(
            &p,
            Surface::Mcp,
            &call("t", Value::Null),
            &SessionHistory::new(),
            0,
        );
        assert_eq!(d.effective_verdict, Verdict::Allow);
    }

    fn seq_policy() -> FirewallPolicy {
        let mut p = policy(vec![]);
        p.sequence_rules.push(SequenceRule {
            id: "exfil".into(),
            label: "secret then post".into(),
            steps: vec!["read_secret".into(), "http_post".into()],
            window_secs: 60,
            verdict: Verdict::Block,
        });
        p
    }

    #[test]
    fn sequence_rule_triggers_in_window() {
        let p = seq_policy();
        let mut h = SessionHistory::new();
        h.push("read_secret", 10_000);
        let d = evaluate(
            &p,
            Surface::Mcp,
            &call("http_post", Value::Null),
            &h,
            30_000,
        );
        assert_eq!(d.verdict, Verdict::Block);
        assert_eq!(d.rule_id.as_deref(), Some("exfil"));
    }

    #[test]
    fn sequence_rule_expired_or_missing_step() {
        let p = seq_policy();
        let mut h = SessionHistory::new();
        let c = call("http_post", Value::Null);
        assert_eq!(
            evaluate(&p, Surface::Mcp, &c, &h, 0).verdict,
            Verdict::Allow
        );
        h.push("read_secret", 0);
        assert_eq!(
            evaluate(&p, Surface::Mcp, &c, &h, 120_000).verdict,
            Verdict::Allow
        );
    }

    #[test]
    fn history_is_capped() {
        let mut h = SessionHistory::new();
        for i in 0..(HISTORY_CAP + 50) {
            h.push("t", i as u64);
        }
        assert_eq!(h.len(), HISTORY_CAP);
        assert!(!h.is_empty());
    }

    #[test]
    fn args_hash_is_key_order_independent() {
        let a = call("t", json!({"a": 1, "b": {"x": 1, "y": 2}}));
        let b = call(
            "t",
            serde_json::from_str(r#"{"b":{"y":2,"x":1},"a":1}"#).unwrap(),
        );
        assert_eq!(args_hash(&a), args_hash(&b));
        assert_ne!(args_hash(&a), args_hash(&call("t", json!({"a": 2}))));
        assert_eq!(args_hash(&a).len(), 64);
    }

    #[test]
    fn anomaly_flags_over_threshold_and_window_slides() {
        let mut t = AnomalyTracker::new(10, 3);
        assert!(!t.record("x", 0));
        assert!(!t.record("x", 1000));
        assert!(!t.record("x", 2000));
        assert!(t.record("x", 3000));
        assert!(!t.record("y", 3000));
        assert!(!t.record("x", 60_000));
    }

    #[test]
    fn extract_from_request_and_response() {
        let v = json!({
            "messages": [{"role":"assistant","tool_calls":[
                {"id":"1","function":{"name":"a","arguments":"{\"k\":1}"}},
                {"id":"2","function":{"name":"b","arguments":"not json"}}]}],
            "choices": [{"message":{"tool_calls":[{"function":{"name":"c","arguments":"{}"}}]}}]
        });
        let calls = extract_tool_calls_from_openai_request(&v);
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c"]);
        assert_eq!(calls[0].args_json, json!({"k": 1}));
        assert_eq!(calls[1].args_json, json!({"_raw": "not json"}));
        assert!(extract_tool_calls_from_openai_request(&json!({})).is_empty());
    }

    #[test]
    fn strip_blocked_tool_calls() {
        let mut v = json!({"choices":[{"message":{"tool_calls":[
            {"function":{"name":"rm"}},{"function":{"name":"ls"}},{"function":{"name":"RM"}}]}}]});
        let n = strip_tool_calls_from_response(&mut v, &["rm".to_string()]);
        assert_eq!(n, 1 + 1);
        let left = v
            .pointer("/choices/0/message/tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(
            strip_tool_calls_from_response(&mut json!({}), &["rm".into()]),
            0
        );
    }
}

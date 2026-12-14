//! Session-consistent PII cloaking: Tier-1/Tier-2 spans are replaced with
//! format-valid synthetic stand-ins before a request leaves the gateway, and
//! model responses are restored with the reverse mapping. Session mappings
//! live only in memory (`moka`), never on disk.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use axum::http::{HeaderMap, StatusCode};
use rand::RngCore;
use serde_json::Value;

use crate::governance::CloakCoverage;
use crate::pii::{
    canonical_entity, detect_tier1, is_secret_entity, merge_spans, PiiDetectorConfig, PiiSpan,
};
use crate::types::{ChatCompletionRequest, MessageContent, MessageContentPart};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CloakError {
    SecretBlocked(String),
    NonRewritablePii(String),
    ExtractorUnavailable(String),
}

impl CloakError {
    pub fn status_code(&self) -> StatusCode {
        match self {
            CloakError::SecretBlocked(_) | CloakError::NonRewritablePii(_) => {
                StatusCode::BAD_REQUEST
            }
            CloakError::ExtractorUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    pub fn error_code(&self) -> &'static str {
        match self {
            CloakError::SecretBlocked(_) | CloakError::NonRewritablePii(_) => "guardrail_blocked",
            CloakError::ExtractorUnavailable(_) => "cloak_unavailable",
        }
    }
}

impl std::fmt::Display for CloakError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CloakError::SecretBlocked(entity) => {
                write!(f, "secret-like entity blocked from cloaking: {entity}")
            }
            CloakError::NonRewritablePii(entity) => {
                write!(f, "non-rewritable PII entity in payload: {entity}")
            }
            CloakError::ExtractorUnavailable(detail) => {
                write!(f, "PII extractor unavailable: {detail}")
            }
        }
    }
}

impl std::error::Error for CloakError {}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Trim and collapse every whitespace run to a single ASCII space.
fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

fn group4(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(4)
        .map(|chunk| chunk.iter().collect::<String>())
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// Synthetic stand-ins
// ---------------------------------------------------------------------------

const PERSON_POOL: [&str; 8] = [
    "Alex Weber",
    "Samira Klein",
    "Jonas Lindner",
    "Elena Richter",
    "Lukas Novak",
    "Maya Hoffmann",
    "Noah Becker",
    "Hannah Fischer",
];

pub fn luhn_passes(num: &str) -> bool {
    let mut digits: Vec<u32> = Vec::new();
    for c in num.chars() {
        if c.is_ascii_digit() {
            digits.push(c.to_digit(10).unwrap_or(0));
        } else if c == ' ' || c == '-' {
            continue;
        } else {
            return false;
        }
    }
    if digits.is_empty() {
        return false;
    }
    let mut sum: u32 = 0;
    for (idx_from_right, digit) in digits.iter().rev().enumerate() {
        let mut d = *digit;
        if idx_from_right % 2 == 1 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    sum.is_multiple_of(10)
}

fn luhn_check_digit(first15: &str) -> u32 {
    let with_zero = format!("{first15}0");
    let mut sum: u32 = 0;
    for (idx_from_right, c) in with_zero.chars().rev().enumerate() {
        let mut d = c.to_digit(10).unwrap_or(0);
        if idx_from_right % 2 == 1 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    (10 - (sum % 10)) % 10
}

fn synthetic_email(real: &str, serial: u64) -> String {
    let local = real.split('@').next().unwrap_or("");
    let tokens: Vec<String> = local
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| truncate_chars(&t.to_ascii_lowercase(), 12))
        .collect();
    let first = tokens
        .first()
        .cloned()
        .unwrap_or_else(|| "user".to_string());
    match tokens.get(1) {
        Some(last) => format!("{first}.{last}{serial}@example.com"),
        None => format!("{first}{serial}@example.com"),
    }
}

fn synthetic_phone(real: &str, serial: u64) -> String {
    let xx = serial % 100;
    let trimmed = real.trim();
    if trimmed.starts_with("+49") {
        format!("+49 30 55501{xx:02}")
    } else if trimmed.starts_with('+') {
        format!("+1 555-01{xx:02}")
    } else if trimmed.starts_with('0') {
        format!("030 55501{xx:02}")
    } else {
        format!("555-01{xx:02}")
    }
}

fn synthetic_credit_card(real: &str, serial: u64) -> String {
    let seed = format!("{:09}", serial % 1_000_000_000);
    let first15 = format!("411111{seed}");
    let full = format!("{}{}", first15, luhn_check_digit(&first15));
    if real.contains('-') {
        group4(&full).replace(' ', "-")
    } else if real.contains(' ') {
        group4(&full)
    } else {
        full
    }
}

fn synthetic_iban(real: &str, serial: u64) -> String {
    let clean: String = real
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_uppercase();
    let country: String =
        if clean.len() >= 2 && clean.chars().take(2).all(|c| c.is_ascii_alphabetic()) {
            clean.chars().take(2).collect()
        } else {
            "DE".to_string()
        };
    let mut bban_len = if clean.len() > 4 {
        clean.len() - 4
    } else if country == "DE" {
        18
    } else {
        12
    };
    if bban_len < 12 {
        bban_len = 12;
    }
    let seed: Vec<char> = format!("{:09}", serial % 1_000_000_000).chars().collect();
    let bban: String = (0..bban_len).map(|i| seed[i % seed.len()]).collect();
    let rearranged = format!("{bban}{country}00");
    let mut rem: u32 = 0;
    for c in rearranged.chars() {
        if let Some(d) = c.to_digit(10) {
            rem = (rem * 10 + d) % 97;
        } else {
            let val = c as u32 - 'A' as u32 + 10;
            rem = (rem * 100 + val) % 97;
        }
    }
    let check = 98 - rem;
    let raw = format!("{country}{check:02}{bban}");
    if real.contains(' ') {
        group4(&raw)
    } else {
        raw
    }
}

fn synthetic_standin(canonical: &str, real: &str, serial: u64) -> String {
    match canonical {
        "EMAIL_ADDRESS" => synthetic_email(real, serial),
        "PHONE_NUMBER" => synthetic_phone(real, serial),
        "CREDIT_CARD" => synthetic_credit_card(real, serial),
        "IBAN_CODE" => synthetic_iban(real, serial),
        "IP_ADDRESS" => {
            let oct = ((serial.saturating_sub(1)) % 254) + 1;
            if serial.is_multiple_of(2) {
                format!("203.0.113.{oct}")
            } else {
                format!("198.51.100.{oct}")
            }
        }
        "MAC_ADDRESS" => format!("02:00:5E:10:00:{:02X}", serial % 256),
        "PERSON" => {
            let idx = (serial.saturating_sub(1)) as usize;
            let base = PERSON_POOL[idx % PERSON_POOL.len()];
            let cycle = idx / PERSON_POOL.len();
            if cycle == 0 {
                base.to_string()
            } else {
                format!("{base}{}", cycle + 1)
            }
        }
        "DE_TAX_ID" => format!("999999990{:02}", serial % 100),
        "SSN" => format!("900-00-{:04}", serial % 10_000),
        "PASSPORT" => format!("TEST-PASSPORT-{serial}"),
        "NRP" => format!("XX0000000{serial}"),
        "CRYPTO" => format!("1ExTestWallet{serial}"),
        "ORGANIZATION" => format!("Example Org {serial}"),
        "LOCATION" => format!("[CITY-{serial}]"),
        _ => format!("[ENTITY-{serial}]"),
    }
}

// ---------------------------------------------------------------------------
// Session mapping + vault
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct SessionMapping {
    real_to_fake: HashMap<String, String>,
    fake_to_real: HashMap<String, String>,
    counter: u64,
    max_fake_len: usize,
}

impl SessionMapping {
    fn fake_for(&mut self, canonical: &str, real: &str) -> String {
        let key = normalize_ws(real);
        if let Some(existing) = self.real_to_fake.get(&key).cloned() {
            if existing != real {
                return existing;
            }
            // Existing fake happens to equal this exact real spelling: drop it
            // so a fresh stand-in is minted below.
            self.real_to_fake.remove(&key);
            self.fake_to_real.remove(&existing);
        }

        for _ in 0..10_000 {
            self.counter += 1;
            let fake = synthetic_standin(canonical, real, self.counter);
            if fake == real || self.fake_to_real.contains_key(&fake) {
                continue;
            }
            self.max_fake_len = self.max_fake_len.max(fake.len());
            self.real_to_fake.insert(key, fake.clone());
            self.fake_to_real.insert(fake.clone(), real.to_string());
            return fake;
        }
        // Pattern space exhausted for this entity kind: fall back to a unique
        // synthetic token rather than looping forever.
        loop {
            self.counter += 1;
            let fake = format!("[ENTITY-{}]", self.counter);
            if fake == real || self.fake_to_real.contains_key(&fake) {
                continue;
            }
            self.max_fake_len = self.max_fake_len.max(fake.len());
            self.real_to_fake.insert(key, fake.clone());
            self.fake_to_real.insert(fake.clone(), real.to_string());
            return fake;
        }
    }

    fn context(&self) -> CloakContext {
        let mut pairs: Vec<(String, String)> = self
            .fake_to_real
            .iter()
            .filter(|(fake, _)| !fake.is_empty())
            .map(|(fake, real)| (fake.clone(), real.clone()))
            .collect();
        pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        CloakContext {
            fake_to_real: pairs,
            max_fake_len: self.max_fake_len,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CloakSessionVault {
    cache: moka::sync::Cache<String, Arc<Mutex<SessionMapping>>>,
}

impl Default for CloakSessionVault {
    fn default() -> Self {
        Self::new()
    }
}

impl CloakSessionVault {
    pub fn new() -> Self {
        Self {
            cache: moka::sync::Cache::builder()
                .max_capacity(10_000)
                .time_to_live(std::time::Duration::from_secs(3600))
                .build(),
        }
    }

    fn mapping(&self, session_key: &str) -> Arc<Mutex<SessionMapping>> {
        if let Some(existing) = self.cache.get(session_key) {
            return existing;
        }
        let created = Arc::new(Mutex::new(SessionMapping::default()));
        self.cache.insert(session_key.to_string(), created.clone());
        created
    }

    fn context_snapshot(&self, session_key: &str) -> CloakContext {
        let mapping = self.mapping(session_key);
        let context = lock(&mapping).context();
        context
    }

    pub fn session_key_from_headers(headers: &HeaderMap) -> (String, bool) {
        const SESSION_HEADERS: [&str; 4] = [
            "x-cascade-session-id",
            "x-librechat-conversation-id",
            "x-conversation-id",
            "x-session-id",
        ];
        for name in SESSION_HEADERS {
            if let Some(value) = headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|v| !v.is_empty())
            {
                return (value.to_string(), true);
            }
        }
        let mut bytes = [0u8; 16];
        rand::thread_rng().fill_bytes(&mut bytes);
        let id: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        (format!("ephemeral-{id}"), false)
    }
}

pub fn session_key_from_headers(headers: &HeaderMap) -> (String, bool) {
    CloakSessionVault::session_key_from_headers(headers)
}

// ---------------------------------------------------------------------------
// Fenced code blocks
// ---------------------------------------------------------------------------

pub fn find_fenced_code_ranges(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut in_fence = false;
    let mut fence_start = 0usize;
    let mut fence_len = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let run_start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            let run_len = i - run_start;
            if run_len >= 3 {
                if !in_fence {
                    in_fence = true;
                    fence_start = run_start;
                    fence_len = run_len;
                } else if run_len >= fence_len {
                    ranges.push((fence_start, i));
                    in_fence = false;
                    fence_len = 0;
                }
            }
        } else {
            i += 1;
        }
    }
    if in_fence {
        ranges.push((fence_start, text.len()));
    }
    ranges
}

pub fn is_inside_fenced_code(pos: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(start, end)| pos >= start && pos < end)
}

fn overlaps_fenced(span: &PiiSpan, ranges: &[(usize, usize)]) -> bool {
    ranges
        .iter()
        .any(|&(rs, re)| span.start < re && span.end > rs)
}

fn valid_spans(text: &str, spans: Vec<PiiSpan>) -> Vec<PiiSpan> {
    spans
        .into_iter()
        .filter(|s| {
            s.start <= s.end
                && s.end <= text.len()
                && text.is_char_boundary(s.start)
                && text.is_char_boundary(s.end)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Cloaking pipeline
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct CloakResult {
    pub cloaked_count: usize,
    pub context: CloakContext,
}

fn remap_spans_for_part(part_text: &str, cum_start: usize, spans: &[PiiSpan]) -> Vec<PiiSpan> {
    let mut out = Vec::new();
    for span in spans {
        let mut chosen: Option<(usize, usize)> = None;
        // Cumulative (concatenated-message) offsets first.
        if span.start >= cum_start && span.end <= cum_start + part_text.len() {
            let local = (span.start - cum_start, span.end - cum_start);
            if let Some(slice) = part_text.get(local.0..local.1) {
                if slice == span.text.as_str() || span.text.is_empty() {
                    chosen = Some(local);
                }
            }
        }
        // Otherwise treat offsets as local to this part.
        if chosen.is_none() {
            if let Some(slice) = part_text.get(span.start..span.end) {
                if slice == span.text.as_str() || span.text.is_empty() {
                    chosen = Some((span.start, span.end));
                }
            }
        }
        if let Some((start, end)) = chosen {
            let mut span = span.clone();
            span.start = start;
            span.end = end;
            span.text = part_text[start..end].to_string();
            out.push(span);
        }
    }
    out
}

impl CloakSessionVault {
    pub fn cloak_text(
        &self,
        session_key: &str,
        text: &str,
        tier2_spans: &[PiiSpan],
        detector_cfg: &PiiDetectorConfig,
    ) -> Result<(String, usize, CloakContext), CloakError> {
        let ranges = find_fenced_code_ranges(text);
        let mut combined = detect_tier1(text, detector_cfg);
        combined.extend(tier2_spans.iter().cloned());
        let combined = valid_spans(text, combined)
            .into_iter()
            .filter(|s| !overlaps_fenced(s, &ranges))
            .collect();
        let merged = merge_spans(
            text,
            combined,
            &detector_cfg.allowlist,
            &detector_cfg.require_person_context,
        );
        let mut survivors: Vec<PiiSpan> = merged
            .into_iter()
            .filter(|s| !overlaps_fenced(s, &ranges))
            .collect();
        survivors.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.end.cmp(&b.end)));

        if let Some(secret) = survivors.iter().find(|s| is_secret_entity(&s.entity_type)) {
            return Err(CloakError::SecretBlocked(secret.entity_type.clone()));
        }

        let mapping = self.mapping(session_key);
        let mut guard = lock(&mapping);
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;
        let mut count = 0usize;
        for span in &survivors {
            if span.start < cursor || span.start >= span.end {
                continue;
            }
            let Some(real) = text.get(span.start..span.end) else {
                continue;
            };
            out.push_str(&text[cursor..span.start]);
            let canonical = canonical_entity(&span.entity_type);
            let fake = guard.fake_for(&canonical, real);
            out.push_str(&fake);
            cursor = span.end;
            count += 1;
        }
        out.push_str(&text[cursor..]);
        let context = guard.context();
        drop(guard);
        Ok((out, count, context))
    }

    fn cloak_part_text(
        &self,
        session_key: &str,
        original: &str,
        tier2_spans: &[PiiSpan],
        detector_cfg: &PiiDetectorConfig,
    ) -> Result<(String, usize), CloakError> {
        let (cloaked, count, _) =
            self.cloak_text(session_key, original, tier2_spans, detector_cfg)?;
        Ok((cloaked, count))
    }

    #[allow(clippy::type_complexity)]
    pub fn cloak_chat_request(
        &self,
        payload: &mut ChatCompletionRequest,
        session_key: &str,
        coverage: CloakCoverage,
        detector_cfg: &PiiDetectorConfig,
        tier2_spans: Option<Result<Vec<(usize, Vec<PiiSpan>)>, String>>,
    ) -> Result<CloakResult, CloakError> {
        let tier2_by_message: HashMap<usize, Vec<PiiSpan>> = match &tier2_spans {
            Some(Err(err)) => {
                if coverage == CloakCoverage::Strict {
                    return Err(CloakError::ExtractorUnavailable(err.clone()));
                }
                HashMap::new()
            }
            Some(Ok(groups)) => {
                let mut map: HashMap<usize, Vec<PiiSpan>> = HashMap::new();
                for (idx, spans) in groups {
                    map.entry(*idx).or_default().extend(spans.iter().cloned());
                }
                map
            }
            None => HashMap::new(),
        };

        // Work on a clone so a mid-request error leaves the caller's payload
        // untouched.
        let mut work = payload.clone();
        let mut total = 0usize;

        for (idx, message) in work.messages.iter_mut().enumerate() {
            let role = message.role.as_str();
            if (role == "system" || role == "developer") && coverage != CloakCoverage::Strict {
                continue;
            }
            let empty: Vec<PiiSpan> = Vec::new();
            let msg_spans = tier2_by_message.get(&idx).unwrap_or(&empty);
            match message.content.as_mut() {
                Some(MessageContent::Text(text)) => {
                    let (cloaked, count) =
                        self.cloak_part_text(session_key, text, msg_spans, detector_cfg)?;
                    *text = cloaked;
                    total += count;
                }
                Some(MessageContent::Parts(parts)) => {
                    let mut cum_start = 0usize;
                    for part in parts.iter_mut() {
                        match part {
                            MessageContentPart::Text { text } => {
                                let orig_len = text.len();
                                let spans = remap_spans_for_part(text, cum_start, msg_spans);
                                let (cloaked, count) =
                                    self.cloak_part_text(session_key, text, &spans, detector_cfg)?;
                                *text = cloaked;
                                total += count;
                                cum_start += orig_len;
                            }
                            MessageContentPart::Other(value) => {
                                let is_text_part = value
                                    .as_object()
                                    .and_then(|obj| obj.get("type"))
                                    .and_then(Value::as_str)
                                    == Some("text");
                                if is_text_part {
                                    if let Some(obj) = value.as_object_mut() {
                                        if let Some(Value::String(text)) = obj.get_mut("text") {
                                            let orig_len = text.len();
                                            let spans =
                                                remap_spans_for_part(text, cum_start, msg_spans);
                                            let (cloaked, count) = self.cloak_part_text(
                                                session_key,
                                                text,
                                                &spans,
                                                detector_cfg,
                                            )?;
                                            *text = cloaked;
                                            total += count;
                                            cum_start += orig_len;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                None => {}
            }
        }

        if let Some(tools) = work.tools.as_mut() {
            total += self.cloak_json_descriptions(tools, session_key, detector_cfg)?;
        }
        if let Some(functions) = work.functions.as_mut() {
            total += self.cloak_json_descriptions(functions, session_key, detector_cfg)?;
        }

        let context = self.context_snapshot(session_key);
        *payload = work;
        Ok(CloakResult {
            cloaked_count: total,
            context,
        })
    }

    fn cloak_json_descriptions(
        &self,
        value: &mut Value,
        session_key: &str,
        detector_cfg: &PiiDetectorConfig,
    ) -> Result<usize, CloakError> {
        let mut total = 0usize;
        match value {
            Value::Object(map) => {
                for (key, val) in map.iter_mut() {
                    if key == "description" {
                        if let Value::String(text) = val {
                            let (cloaked, count) =
                                self.cloak_part_text(session_key, text, &[], detector_cfg)?;
                            *text = cloaked;
                            total += count;
                            continue;
                        }
                    }
                    total += self.cloak_json_descriptions(val, session_key, detector_cfg)?;
                }
            }
            Value::Array(items) => {
                for item in items.iter_mut() {
                    total += self.cloak_json_descriptions(item, session_key, detector_cfg)?;
                }
            }
            _ => {}
        }
        Ok(total)
    }
}

// ---------------------------------------------------------------------------
// Restoration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct CloakContext {
    pub fake_to_real: Vec<(String, String)>,
    pub max_fake_len: usize,
}

impl CloakContext {
    fn sorted_replacements(&self) -> Vec<(String, String)> {
        let mut pairs: Vec<(String, String)> = self
            .fake_to_real
            .iter()
            .filter(|(fake, _)| !fake.is_empty())
            .cloned()
            .collect();
        pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        pairs
    }

    pub fn restore_text(&self, text: &str) -> (String, usize) {
        let replacements = self.sorted_replacements();
        if replacements.is_empty() {
            return (text.to_string(), 0);
        }
        let mut out = String::with_capacity(text.len());
        let mut count = 0usize;
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            if let Some((fake, real)) = replacements
                .iter()
                .find(|(fake, _)| rest.starts_with(fake.as_str()))
            {
                out.push_str(real);
                pos += fake.len();
                count += 1;
            } else {
                let ch = rest.chars().next().unwrap_or('\0');
                out.push(ch);
                pos += ch.len_utf8();
            }
        }
        (out, count)
    }

    fn restore_all_strings(&self, val: &mut Value) -> usize {
        match val {
            Value::String(s) => {
                let (restored, count) = self.restore_text(s);
                *s = restored;
                count
            }
            Value::Array(items) => items.iter_mut().map(|v| self.restore_all_strings(v)).sum(),
            Value::Object(map) => map.values_mut().map(|v| self.restore_all_strings(v)).sum(),
            _ => 0,
        }
    }

    fn restore_message_content(&self, content: &mut Value) -> usize {
        match content {
            Value::String(_) => self.restore_all_strings(content),
            Value::Array(parts) => {
                let mut total = 0;
                for part in parts.iter_mut() {
                    total += match part {
                        Value::String(_) => self.restore_all_strings(part),
                        Value::Object(map) => {
                            let mut n = 0;
                            for key in ["text", "content", "input_text"] {
                                if let Some(Value::String(s)) = map.get_mut(key) {
                                    let (restored, count) = self.restore_text(s);
                                    *s = restored;
                                    n += count;
                                }
                            }
                            n
                        }
                        _ => 0,
                    };
                }
                total
            }
            Value::Object(map) => {
                let mut total = 0;
                for key in ["text", "content", "input_text"] {
                    if let Some(Value::String(s)) = map.get_mut(key) {
                        let (restored, count) = self.restore_text(s);
                        *s = restored;
                        total += count;
                    }
                }
                total
            }
            _ => 0,
        }
    }

    fn restore_anthropic_block(&self, block: &mut Value) -> usize {
        match block {
            Value::String(_) => self.restore_all_strings(block),
            Value::Object(map) => {
                let mut total = 0;
                if let Some(Value::String(s)) = map.get_mut("text") {
                    let (restored, count) = self.restore_text(s);
                    *s = restored;
                    total += count;
                }
                if let Some(input) = map.get_mut("input") {
                    total += self.restore_all_strings(input);
                }
                if let Some(content) = map.get_mut("content") {
                    total += self.restore_anthropic_content(content);
                }
                total
            }
            _ => 0,
        }
    }

    fn restore_anthropic_content(&self, content: &mut Value) -> usize {
        match content {
            Value::String(_) => self.restore_all_strings(content),
            Value::Array(blocks) => blocks
                .iter_mut()
                .map(|b| self.restore_anthropic_block(b))
                .sum(),
            Value::Object(_) => self.restore_anthropic_block(content),
            _ => 0,
        }
    }

    fn restore_choice(&self, choice: &mut Value) -> usize {
        let Some(map) = choice.as_object_mut() else {
            return self.restore_json_inner(choice);
        };
        let mut total = 0;
        if let Some(message) = map.get_mut("message") {
            if let Some(message_map) = message.as_object_mut() {
                if let Some(content) = message_map.get_mut("content") {
                    total += self.restore_message_content(content);
                }
                if let Some(calls) = message_map
                    .get_mut("tool_calls")
                    .and_then(Value::as_array_mut)
                {
                    for call in calls.iter_mut() {
                        if let Some(function) = call
                            .as_object_mut()
                            .and_then(|c| c.get_mut("function"))
                            .and_then(Value::as_object_mut)
                        {
                            if let Some(Value::String(args)) = function.get_mut("arguments") {
                                let (restored, count) = self.restore_text(args);
                                *args = restored;
                                total += count;
                            }
                        }
                    }
                }
            }
        }
        if let Some(delta) = map.get_mut("delta") {
            total += self.restore_all_strings(delta);
        }
        if let Some(Value::String(s)) = map.get_mut("text") {
            let (restored, count) = self.restore_text(s);
            *s = restored;
            total += count;
        }
        total
    }

    fn restore_json_inner(&self, val: &mut Value) -> usize {
        match val {
            Value::Object(map) => {
                let mut total = 0;
                if let Some(choices) = map.get_mut("choices") {
                    if let Some(arr) = choices.as_array_mut() {
                        for choice in arr.iter_mut() {
                            total += self.restore_choice(choice);
                        }
                    }
                }
                for (key, value) in map.iter_mut() {
                    match key.as_str() {
                        "choices" => {}
                        "content" => total += self.restore_anthropic_content(value),
                        "delta" => total += self.restore_all_strings(value),
                        _ => total += self.restore_json_inner(value),
                    }
                }
                total
            }
            Value::Array(items) => items.iter_mut().map(|v| self.restore_json_inner(v)).sum(),
            _ => 0,
        }
    }

    pub fn restore_json_value(&self, val: &mut Value) -> usize {
        self.restore_json_inner(val)
    }

    pub fn new_stream_restorer(&self) -> StreamCloakRestorer {
        let replacements = self.sorted_replacements();
        let max_fake_len = replacements
            .iter()
            .map(|(fake, _)| fake.len())
            .max()
            .unwrap_or(0)
            .min(128);
        StreamCloakRestorer {
            replacements,
            buffer: String::new(),
            max_fake_len,
            restored_count: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StreamCloakRestorer {
    replacements: Vec<(String, String)>,
    buffer: String,
    max_fake_len: usize,
    pub restored_count: usize,
}

impl StreamCloakRestorer {
    pub fn push(&mut self, chunk: &str) -> String {
        if self.replacements.is_empty() {
            return chunk.to_string();
        }
        self.buffer.push_str(chunk);
        let mut out = String::new();
        let mut pos = 0usize;
        while pos < self.buffer.len() {
            let rest = &self.buffer[pos..];
            let is_prefix = rest.len() <= self.max_fake_len
                && self
                    .replacements
                    .iter()
                    .any(|(fake, _)| fake.len() > rest.len() && fake.starts_with(rest));
            if is_prefix {
                break;
            }
            let matched = self
                .replacements
                .iter()
                .find(|(fake, _)| rest.starts_with(fake.as_str()))
                .map(|(fake, real)| (fake.len(), real.clone()));
            if let Some((fake_len, real)) = matched {
                out.push_str(&real);
                self.restored_count += 1;
                pos += fake_len;
            } else {
                let ch = rest.chars().next().unwrap_or('\0');
                out.push(ch);
                pos += ch.len_utf8();
            }
        }
        self.buffer.drain(..pos);
        out
    }

    pub fn flush(&mut self) -> String {
        if self.replacements.is_empty() {
            self.buffer.clear();
            return String::new();
        }
        let context = CloakContext {
            fake_to_real: self.replacements.clone(),
            max_fake_len: self.max_fake_len,
        };
        let (restored, count) = context.restore_text(&self.buffer);
        self.restored_count += count;
        self.buffer.clear();
        restored
    }
}

// ---------------------------------------------------------------------------
// Non-rewritable payload guard
// ---------------------------------------------------------------------------

pub fn check_non_rewritable_payload(
    text: &str,
    detector_cfg: &PiiDetectorConfig,
) -> Result<(), CloakError> {
    let ranges = find_fenced_code_ranges(text);
    let tier1 = valid_spans(text, detect_tier1(text, detector_cfg))
        .into_iter()
        .filter(|s| !overlaps_fenced(s, &ranges))
        .collect();
    let merged = merge_spans(
        text,
        tier1,
        &detector_cfg.allowlist,
        &detector_cfg.require_person_context,
    );
    let survivors: Vec<PiiSpan> = merged
        .into_iter()
        .filter(|s| !overlaps_fenced(s, &ranges))
        .collect();
    if let Some(secret) = survivors.iter().find(|s| is_secret_entity(&s.entity_type)) {
        return Err(CloakError::SecretBlocked(secret.entity_type.clone()));
    }
    if let Some(pii) = survivors.first() {
        return Err(CloakError::NonRewritablePii(pii.entity_type.clone()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pii::SpanSource;
    use crate::types::{ChatCompletionRequest, ChatMessage};

    fn cfg() -> PiiDetectorConfig {
        PiiDetectorConfig::default()
    }

    fn span(entity_type: &str, full: &str, needle: &str) -> PiiSpan {
        let start = full.find(needle).expect("needle in text");
        PiiSpan {
            entity_type: entity_type.to_string(),
            start,
            end: start + needle.len(),
            score: 0.99,
            text: needle.to_string(),
            source: SpanSource::Tier2Ner,
        }
    }

    fn msg(role: &str, text: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(MessageContent::Text(text.to_string())),
            ..Default::default()
        }
    }

    fn request(messages: Vec<ChatMessage>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            messages,
            ..Default::default()
        }
    }

    fn fake_for(ctx: &CloakContext, real: &str) -> String {
        ctx.fake_to_real
            .iter()
            .find(|(_, r)| r == real)
            .map(|(f, _)| f.clone())
            .expect("fake for real")
    }

    fn text_of(message: &ChatMessage) -> String {
        match &message.content {
            Some(MessageContent::Text(t)) => t.clone(),
            _ => panic!("expected text content"),
        }
    }

    #[test]
    fn multi_turn_consistency_and_restore() {
        let vault = CloakSessionVault::new();
        let text = "Mail alice.smith@corp.com please";
        let (first, count1, ctx1) = vault.cloak_text("s1", text, &[], &cfg()).unwrap();
        let (second, count2, _) = vault.cloak_text("s1", text, &[], &cfg()).unwrap();
        assert_eq!(count1, 1);
        assert_eq!(count2, 1);
        assert_eq!(first, second);
        assert!(first.contains("alice.smith1@example.com"), "{first}");
        assert!(!first.contains("corp.com"));
        let (restored, restored_count) = ctx1.restore_text(&first);
        assert_eq!(restored, text);
        assert_eq!(restored_count, 1);
    }

    #[test]
    fn session_isolation() {
        let vault = CloakSessionVault::new();
        let text_a = "Mail alice.smith@corp.com";
        let (cloaked_a, _, ctx_a) = vault.cloak_text("session-a", text_a, &[], &cfg()).unwrap();
        let text_b = "Mail bob.jones@corp.com";
        let (cloaked_b, _, ctx_b) = vault.cloak_text("session-b", text_b, &[], &cfg()).unwrap();
        assert_eq!(ctx_a.restore_text(&cloaked_a).0, text_a);
        assert_eq!(ctx_b.restore_text(&cloaked_b).0, text_b);
        // Session B never learned session A's mapping.
        assert_eq!(ctx_b.restore_text(&cloaked_a).0, cloaked_a);
        assert_ne!(
            fake_for(&ctx_a, "alice.smith@corp.com"),
            fake_for(&ctx_b, "bob.jones@corp.com")
        );
    }

    #[test]
    fn whitespace_normalized_consistency() {
        let vault = CloakSessionVault::new();
        let first = "Dear Alice  Smith ok";
        let s1 = span("PERSON", first, "Alice  Smith");
        let (cloaked1, _, _) = vault.cloak_text("s", first, &[s1], &cfg()).unwrap();
        let second = "Dear Alice Smith ok";
        let s2 = span("PERSON", second, "Alice Smith");
        let (cloaked2, _, ctx2) = vault.cloak_text("s", second, &[s2], &cfg()).unwrap();
        assert_eq!(cloaked1, cloaked2);
        // Stored real is the exact first spelling.
        assert_eq!(ctx2.restore_text(&cloaked2).0, first);
        assert!(ctx2.restore_text(&cloaked2).0.contains("Alice  Smith"));
    }

    #[test]
    fn luhn_and_grouping() {
        assert!(luhn_passes("4111111111111111"));
        assert!(luhn_passes("4111 1111 1111 1111"));
        assert!(!luhn_passes("4111111111111112"));
        let vault = CloakSessionVault::new();
        let spaced = "card 4111 1111 1111 1111 end";
        let (cloaked, count, ctx) = vault.cloak_text("s", spaced, &[], &cfg()).unwrap();
        assert_eq!(count, 1, "{cloaked}");
        let token = cloaked.trim_start_matches("card ").trim_end_matches(" end");
        assert!(token.contains(' '), "{token}");
        assert!(token.replace(' ', "").starts_with("411111"), "{token}");
        assert!(luhn_passes(token), "{token}");
        assert_eq!(ctx.restore_text(&cloaked).0, spaced);

        let dashed = "card 4111-1111-1111-1111 end";
        let (cloaked, _, _) = vault.cloak_text("s2", dashed, &[], &cfg()).unwrap();
        let token = cloaked.trim_start_matches("card ").trim_end_matches(" end");
        assert_eq!(token.split('-').count(), 4, "{token}");
        assert!(luhn_passes(token), "{token}");
    }

    #[test]
    fn iban_mod97_and_email_rfc2606() {
        let fake_iban = synthetic_iban("DE89370400440532013000", 7);
        assert!(crate::pii::iban_mod97_check(&fake_iban), "{fake_iban}");
        assert!(fake_iban.starts_with("DE"), "{fake_iban}");

        let vault = CloakSessionVault::new();
        let text = "IBAN DE89370400440532013000 email alice.smith@corp.com";
        let (cloaked, count, ctx) = vault.cloak_text("s", text, &[], &cfg()).unwrap();
        assert_eq!(count, 2, "{cloaked}");
        assert!(cloaked.contains("@example.com"), "{cloaked}");
        assert!(!cloaked.contains("corp.com"));
        assert!(!cloaked.contains("DE89370400440532013000"));
        assert_eq!(ctx.restore_text(&cloaked).0, text);
    }

    #[test]
    fn synthetic_formats() {
        assert_eq!(synthetic_standin("PERSON", "Jane Doe", 1), "Alex Weber");
        assert!(synthetic_standin("PHONE_NUMBER", "+49 30 123456", 3).starts_with("+49 30 55501"));
        assert!(synthetic_standin("PHONE_NUMBER", "030 123456", 3).starts_with("030 55501"));
        assert!(synthetic_standin("PHONE_NUMBER", "+1 555 0100", 3).starts_with("+1 555-01"));
        let ip = synthetic_standin("IP_ADDRESS", "192.168.1.1", 1);
        assert!(
            ip.starts_with("198.51.100.") || ip.starts_with("203.0.113."),
            "{ip}"
        );
        assert_eq!(
            synthetic_standin("MAC_ADDRESS", "aa:bb:cc:dd:ee:ff", 255),
            "02:00:5E:10:00:FF"
        );
        assert_eq!(
            synthetic_standin("DE_TAX_ID", "12345678901", 5),
            "99999999005"
        );
        assert_eq!(synthetic_standin("SSN", "123-45-6789", 42), "900-00-0042");
        assert_eq!(synthetic_standin("PASSPORT", "X123", 3), "TEST-PASSPORT-3");
        assert!(synthetic_standin("CRYPTO", "1Boat", 2).starts_with("1ExTestWallet"));
        assert_eq!(
            synthetic_standin("ORGANIZATION", "Acme", 4),
            "Example Org 4"
        );
        assert_eq!(synthetic_standin("LOCATION", "Berlin", 4), "[CITY-4]");
        assert_eq!(synthetic_standin("WHATEVER", "x", 4), "[ENTITY-4]");
    }

    #[test]
    fn secrets_blocked() {
        let vault = CloakSessionVault::new();
        let text = "key sk-test-secret-value end";
        let s = span("API_KEY_OPENAI", text, "sk-test-secret-value");
        let err = vault.cloak_text("s", text, &[s], &cfg()).unwrap_err();
        assert_eq!(err, CloakError::SecretBlocked("API_KEY_OPENAI".to_string()));
        assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);
        assert_eq!(err.error_code(), "guardrail_blocked");
    }

    #[test]
    fn fenced_code_preserved() {
        let text = "mail alice@corp.com\n```\nalice@corp.com\n```\nagain alice@corp.com";
        let ranges = find_fenced_code_ranges(text);
        assert_eq!(ranges.len(), 1);
        assert!(is_inside_fenced_code(
            text.find("```\nalice").unwrap() + 4,
            &ranges
        ));
        assert!(!is_inside_fenced_code(0, &ranges));
        let vault = CloakSessionVault::new();
        let (cloaked, count, ctx) = vault.cloak_text("s", text, &[], &cfg()).unwrap();
        assert_eq!(count, 2, "{cloaked}");
        assert!(cloaked.contains("```\nalice@corp.com\n```"), "{cloaked}");
        assert_eq!(ctx.restore_text(&cloaked).0, text);
    }

    #[test]
    fn system_developer_coverage_rules() {
        let vault = CloakSessionVault::new();
        let mut payload = request(vec![
            msg("system", "sys@corp.com"),
            msg("developer", "dev@corp.com"),
            msg("user", "user@corp.com"),
        ]);
        let result = vault
            .cloak_chat_request(&mut payload, "s", CloakCoverage::Essentials, &cfg(), None)
            .unwrap();
        assert_eq!(result.cloaked_count, 1);
        assert_eq!(text_of(&payload.messages[0]), "sys@corp.com");
        assert_eq!(text_of(&payload.messages[1]), "dev@corp.com");
        assert!(text_of(&payload.messages[2]).contains("@example.com"));

        let mut strict = request(vec![
            msg("system", "sys@corp.com"),
            msg("developer", "dev@corp.com"),
            msg("user", "user@corp.com"),
        ]);
        let result = vault
            .cloak_chat_request(&mut strict, "s2", CloakCoverage::Strict, &cfg(), None)
            .unwrap();
        assert_eq!(result.cloaked_count, 3);
        for m in &strict.messages {
            assert!(text_of(m).contains("@example.com"), "{m:?}");
            assert!(!text_of(m).contains("corp.com"));
        }
    }

    #[test]
    fn strict_fail_closed_only_on_some_err() {
        let vault = CloakSessionVault::new();
        let original = request(vec![msg("user", "alice@corp.com")]);

        let mut strict = original.clone();
        let err = vault
            .cloak_chat_request(
                &mut strict,
                "s",
                CloakCoverage::Strict,
                &cfg(),
                Some(Err("ner down".to_string())),
            )
            .unwrap_err();
        assert_eq!(
            err,
            CloakError::ExtractorUnavailable("ner down".to_string())
        );
        assert_eq!(err.status_code(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(err.error_code(), "cloak_unavailable");
        assert_eq!(text_of(&strict.messages[0]), "alice@corp.com");

        let mut essentials = original.clone();
        let ok = vault
            .cloak_chat_request(
                &mut essentials,
                "s",
                CloakCoverage::Essentials,
                &cfg(),
                Some(Err("ner down".to_string())),
            )
            .unwrap();
        assert_eq!(ok.cloaked_count, 1);

        let mut none_strict = original.clone();
        let ok = vault
            .cloak_chat_request(&mut none_strict, "s", CloakCoverage::Strict, &cfg(), None)
            .unwrap();
        assert_eq!(ok.cloaked_count, 1);

        let mut ok_strict = original;
        let ok = vault
            .cloak_chat_request(
                &mut ok_strict,
                "s",
                CloakCoverage::Strict,
                &cfg(),
                Some(Ok(Vec::new())),
            )
            .unwrap();
        assert_eq!(ok.cloaked_count, 1);
    }

    #[test]
    fn check_non_rewritable_payload_cases() {
        assert!(check_non_rewritable_payload("hello world", &cfg()).is_ok());
        let err = check_non_rewritable_payload("mail alice@corp.com", &cfg()).unwrap_err();
        assert_eq!(
            err,
            CloakError::NonRewritablePii("EMAIL_ADDRESS".to_string())
        );
        assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);
        assert_eq!(err.error_code(), "guardrail_blocked");
        let fenced = "```\nalice@corp.com\n```";
        assert!(check_non_rewritable_payload(fenced, &cfg()).is_ok());
    }

    #[test]
    fn streaming_one_char_at_a_time() {
        let vault = CloakSessionVault::new();
        let original = "mail alice.smith@corp.com iban DE89370400440532013000";
        let (cloaked, _, ctx) = vault.cloak_text("s", original, &[], &cfg()).unwrap();
        let mut restorer = ctx.new_stream_restorer();
        let mut restored = String::new();
        for ch in cloaked.chars() {
            let mut buf = [0u8; 4];
            restored.push_str(&restorer.push(ch.encode_utf8(&mut buf)));
        }
        restored.push_str(&restorer.flush());
        assert_eq!(restored, original);
        assert!(restorer.restored_count >= 2, "{}", restorer.restored_count);
    }

    #[test]
    fn restore_json_openai_and_anthropic() {
        let vault = CloakSessionVault::new();
        let original = "mail alice.smith@corp.com iban DE89370400440532013000";
        let (_, _, ctx) = vault.cloak_text("s", original, &[], &cfg()).unwrap();
        let fake_email = fake_for(&ctx, "alice.smith@corp.com");
        let fake_iban = fake_for(&ctx, "DE89370400440532013000");

        let mut openai = serde_json::json!({
            "choices": [{
                "message": {
                    "content": format!("mail {fake_email}"),
                    "tool_calls": [{"function": {"arguments": format!("{{\"to\":\"{fake_email}\"}}")}}]
                },
                "delta": {"content": fake_iban.clone()}
            }]
        });
        let n = ctx.restore_json_value(&mut openai);
        assert!(n >= 3, "n={n} {openai}");
        assert_eq!(
            openai["choices"][0]["message"]["content"],
            "mail alice.smith@corp.com"
        );
        assert!(
            openai["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap()
                .contains("alice.smith@corp.com")
        );
        assert_eq!(
            openai["choices"][0]["delta"]["content"],
            "DE89370400440532013000"
        );

        let mut anthropic = serde_json::json!({
            "content": [
                {"type": "text", "text": format!("mail {fake_email}")},
                {"type": "tool_use", "input": {"email": fake_email.clone(), "nested": {"iban": fake_iban.clone()}}}
            ]
        });
        let n = ctx.restore_json_value(&mut anthropic);
        assert!(n >= 3, "n={n} {anthropic}");
        assert_eq!(anthropic["content"][0]["text"], "mail alice.smith@corp.com");
        assert_eq!(
            anthropic["content"][1]["input"]["email"],
            "alice.smith@corp.com"
        );
        assert_eq!(
            anthropic["content"][1]["input"]["nested"]["iban"],
            "DE89370400440532013000"
        );
    }

    #[test]
    fn tools_description_cloaking_preserves_name_and_schema() {
        let vault = CloakSessionVault::new();
        let mut payload = request(vec![msg("user", "hi")]);
        payload.tools = Some(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "send_mail",
                "description": "Send mail to alice.smith@corp.com",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string", "description": "Recipient alice.smith@corp.com"}
                    }
                }
            }
        }]));
        let result = vault
            .cloak_chat_request(&mut payload, "s", CloakCoverage::Essentials, &cfg(), None)
            .unwrap();
        assert_eq!(result.cloaked_count, 2);
        let tools = payload.tools.clone().unwrap();
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "send_mail");
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
        assert_eq!(
            tools[0]["function"]["parameters"]["properties"]["to"]["type"],
            "string"
        );
        let desc = tools[0]["function"]["description"].as_str().unwrap();
        let prop_desc = tools[0]["function"]["parameters"]["properties"]["to"]["description"]
            .as_str()
            .unwrap();
        assert!(
            desc.contains("@example.com") && !desc.contains("corp.com"),
            "{desc}"
        );
        assert!(prop_desc.contains("@example.com"), "{prop_desc}");
        assert_eq!(
            result.context.restore_text(desc).0,
            "Send mail to alice.smith@corp.com"
        );
        // Schema property keys untouched.
        let props = tools[0]["function"]["parameters"]["properties"]
            .as_object()
            .unwrap();
        assert!(props.contains_key("to"));
        assert_eq!(props.len(), 1);
    }

    #[test]
    fn session_key_header_parsing() {
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::HeaderName::from_static("x-cascade-session-id"),
            axum::http::HeaderValue::from_static("  abc  "),
        );
        assert_eq!(
            CloakSessionVault::session_key_from_headers(&headers),
            ("abc".to_string(), true)
        );
        let (id, present) = CloakSessionVault::session_key_from_headers(&HeaderMap::new());
        assert!(!present);
        assert!(!id.is_empty());
    }

    #[test]
    fn parts_text_and_other_text_cloaked() {
        let vault = CloakSessionVault::new();
        let mut payload = request(vec![ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContent::Parts(vec![
                MessageContentPart::Text {
                    text: "alice@corp.com".to_string(),
                },
                MessageContentPart::Other(
                    serde_json::json!({"type": "text", "text": "bob@corp.com"}),
                ),
            ])),
            ..Default::default()
        }]);
        let result = vault
            .cloak_chat_request(&mut payload, "s", CloakCoverage::Essentials, &cfg(), None)
            .unwrap();
        assert_eq!(result.cloaked_count, 2, "{payload:?}");
    }
}

//! PII detection and redaction engine.
//!
//! Tier-1 regex-based PII detectors with allowlist support and GDPR compliance checking.

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// Embedded Default Allowlist
// ---------------------------------------------------------------------------

/// Embedded default allowlist YAML (`assets/pii/default_allowlist.yaml`).
pub const DEFAULT_ALLOWLIST_YAML: &str = include_str!("../assets/pii/default_allowlist.yaml");

/// Lazily parsed default allowlist config (parsed once at first use).
pub static DEFAULT_ALLOWLIST: Lazy<AllowlistConfig> = Lazy::new(AllowlistConfig::from_default_yaml);

// ---------------------------------------------------------------------------
// Canonical Entity Mapping
// ---------------------------------------------------------------------------

/// Normalizes across OrcaRouter names and NetAI-Stack `pii-guard` names.
/// Returns canonical uppercase IDs, or `trimmed.to_ascii_uppercase()` for custom entities.
pub fn canonical_entity(name: &str) -> String {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "email" => "EMAIL_ADDRESS".to_string(),
        "phone" => "PHONE_NUMBER".to_string(),
        "credit_card" => "CREDIT_CARD".to_string(),
        "ssn" => "SSN".to_string(),
        "iban" => "IBAN_CODE".to_string(),
        "mac_address" => "MAC_ADDRESS".to_string(),
        "api_key_openai" => "API_KEY_OPENAI".to_string(),
        "api_key_anthropic" => "API_KEY_ANTHROPIC".to_string(),
        "aws_access_key" => "AWS_ACCESS_KEY".to_string(),
        "aws_secret_key" => "AWS_SECRET_KEY".to_string(),
        "github_token" => "GITHUB_TOKEN".to_string(),
        "jwt" => "JWT".to_string(),
        "private_key_pem" => "PRIVATE_KEY_PEM".to_string(),
        "bitcoin_address" | "ethereum_address" | "crypto" => "CRYPTO".to_string(),
        "person" => "PERSON".to_string(),
        "location" => "LOCATION".to_string(),
        "organization" => "ORGANIZATION".to_string(),
        "url" => "URL".to_string(),
        "date_time" => "DATE_TIME".to_string(),
        "bearer_token" => "BEARER_TOKEN".to_string(),
        "de_tax_id" => "DE_TAX_ID".to_string(),
        "nrp" => "NRP".to_string(),
        "passport" => "PASSPORT".to_string(),
        "secret" => "SECRET".to_string(),
        "ip" => "IP_ADDRESS".to_string(),
        _ => name.trim().to_ascii_uppercase(),
    }
}

/// Returns `true` if the canonical entity type is a secret/api-key type.
/// Normalizes input via `canonical_entity` first.
pub fn is_secret_entity(canonical: &str) -> bool {
    matches!(
        canonical_entity(canonical).as_str(),
        "API_KEY_OPENAI"
            | "API_KEY_ANTHROPIC"
            | "AWS_ACCESS_KEY"
            | "AWS_SECRET_KEY"
            | "GITHUB_TOKEN"
            | "JWT"
            | "PRIVATE_KEY_PEM"
            | "BEARER_TOKEN"
            | "SECRET"
    )
}

// ---------------------------------------------------------------------------
// Regex Patterns
// ---------------------------------------------------------------------------

/// URL pattern. Used BOTH as a URL span protector (so URLs like
/// `https://example.com/user@foo` and `http://127.0.0.1:8080` are NEVER falsely
/// redacted as emails/phones/names/IPs) AND for `URL` detection when enabled.
pub static URL_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b((?:https?://|www\.)[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*(?:/[^\s]*)?)").unwrap()
});

/// Email address pattern. URL overlaps are dropped in `merge_spans`.
pub static EMAIL_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]{2,}").unwrap());

/// Credit card pattern: 13-19 digits with optional spaces/dashes, Luhn-validated.
pub static CREDIT_CARD_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b(?:\d[ -]?){12,18}\d\b").unwrap());

/// IBAN pattern (grouped or compact), Mod-97 validated.
pub static IBAN_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b").unwrap()
});

/// German Steuer-ID pattern, ISO 7064 Mod 11,10 validated.
pub static STEUER_ID_PATTERN: Lazy<Regex> = Lazy::new(|| Regex::new(r"\b[1-9]\d{10}\b").unwrap());

/// National ID (NRP) pattern. IBAN overlaps are skipped during detection.
pub static NRP_PATTERN: Lazy<Regex> = Lazy::new(|| Regex::new(r"\b[A-Z]{2}\d{9}\b").unwrap());

/// Passport: labeled form captures the number in group 1; standalone `C...` form matches whole.
pub static PASSPORT_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i:\b(?:Reisepass|Pass(?:nummer)?|Passport(?:\s*(?:No|Nr|#))?))\s*[:#]?\s*([A-Z0-9]{6,12})\b|\bC[CFGHJKLMNPRTVWXYZ0-9]{8}\b",
    )
    .unwrap()
});

/// SSN: US form in groups 1-3, labeled German SVNR number in group 4.
pub static SSN_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"\b(\d{3})-(\d{2})-(\d{4})\b|(?i:\b(?:Rentenversicherung|RVNR|SVNR|Sozialversicherungsnummer))\s*[:#]?\s*(\d{2}\s*\d{6}\s*[A-Z]\s*\d{3})\b",
    )
    .unwrap()
});

/// Phone: international (`+`/`00` prefix) or DACH (`0...`) form.
pub static PHONE_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?:\+|00)\d[\d /()-]{7,18}\d|\b0\d{2,4}[ /-]\d{4,10}\b").unwrap());

/// IPv4 pattern; adjacent chars must not be `.`.
pub static IPV4_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")
        .unwrap()
});

/// IPv6 candidate pattern; validated via `Ipv6Addr` parsing.
pub static IPV6_PATTERN: Lazy<Regex> = Lazy::new(|| Regex::new(r"[0-9a-fA-F:]{2,39}").unwrap());

/// MAC address pattern.
pub static MAC_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b").unwrap());

/// Bitcoin address pattern.
pub static BITCOIN_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:bc1[ac-hj-np-z02-9]{25,59}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b").unwrap()
});

/// Ethereum address pattern.
pub static ETHEREUM_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b0x[a-fA-F0-9]{40}\b").unwrap());

/// Person cue pattern; group 1 is the name span only (not the cue).
pub static PERSON_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i:\b(?:Name|Vorname|Nachname|Herr|Frau|Dr\.|Prof\.)[ \t]*:?[ \t]*)+([A-ZÄÖÜ][a-zäöüß-]+(?:[ \t]+[A-ZÄÖÜ][a-zäöüß-]+){1,2})",
    )
    .unwrap()
});

/// OpenAI API key pattern (`sk-ant-...` matches are skipped during detection).
pub static API_KEY_OPENAI_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b").unwrap());

/// Anthropic API key pattern.
pub static API_KEY_ANTHROPIC_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b").unwrap());

/// AWS access key ID pattern.
pub static AWS_ACCESS_KEY_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b").unwrap());

/// AWS secret access key pattern (labeled assignment with a 40-char value).
pub static AWS_SECRET_KEY_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r#"(?i)aws_secret_access_key\s*[:=]\s*['"]?[A-Za-z0-9/+=]{40}['"]?"#).unwrap()
});

/// GitHub token pattern.
pub static GITHUB_TOKEN_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")
        .unwrap()
});

/// JSON Web Token pattern.
pub static JWT_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b").unwrap()
});

/// PEM private key block pattern.
pub static PRIVATE_KEY_PEM_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")
        .unwrap()
});

/// Bearer token pattern.
pub static BEARER_TOKEN_PATTERN: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{20,}=*").unwrap());

/// Crypto wallet pattern (Bitcoin or Ethereum).
pub static CRYPTO_PATTERN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"\b(?:(?:bc1[ac-hj-np-z02-9]{25,59}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})|0x[a-fA-F0-9]{40})\b",
    )
    .unwrap()
});

// ---------------------------------------------------------------------------
// Allowlist configuration
// ---------------------------------------------------------------------------

/// Match modes for allowlist matching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MatchMode {
    Substring,
    Word,
    Regex,
}

/// Building tokens: a `PERSON` span containing one of these words is a false positive.
pub const BUILDING_ENTITY_TOKENS: &[&str] = &[
    "palais", "schloss", "burg", "kirche", "dom", "grotte", "pavillon", "tempel", "kapelle",
    "residenz", "hof", "haus", "bau", "gebäude", "palast", "villa", "castle", "palace",
];

/// Royal/court title tokens used by the `PERSON` false-positive suppression.
pub const ROYAL_TITLE_PERSON_TOKENS: &[&str] = &[
    "kaiser",
    "kaiserin",
    "könig",
    "königin",
    "herzog",
    "herzogin",
    "fürst",
    "fürstin",
    "graf",
    "gräfin",
    "kurfürst",
    "kurfürstin",
];

/// Building context words: when one appears near a royal-title `PERSON` span, suppress it.
pub const BUILDING_CONTEXT_WORDS: &[&str] = &[
    "palais", "schloss", "burg", "kirche", "dom", "grotte", "pavillon", "tempel", "kapelle",
    "residenz", "hof", "haus", "bau", "gebäude", "palast", "villa", "castle", "palace",
];

/// Allowlist configuration parsed from YAML.
#[derive(Debug, Clone)]
pub struct AllowlistConfig {
    /// Phrases keyed by category, then language.
    pub phrases: HashMap<String, HashMap<String, HashSet<String>>>,
    /// Whether matching is case-sensitive.
    pub case_sensitive: bool,
    /// Match mode: substring, word, or regex.
    pub match_mode: MatchMode,
    /// If non-empty, only entities whose canonical type is in this set are suppressed.
    pub apply_to_entities: HashSet<String>,
    /// Building entity tokens (from the YAML `building` category).
    pub building_entity_tokens: HashSet<String>,
    /// Royal title tokens (from the YAML `title` category).
    pub royal_title_person_tokens: HashSet<String>,
    /// Building context words (static list plus YAML `place` phrases).
    pub building_context_words: HashSet<String>,
    /// Phrases added at runtime via `add_phrase`.
    pub custom_phrases: Vec<String>,
}

impl Default for AllowlistConfig {
    fn default() -> Self {
        Self::empty()
    }
}

impl AllowlistConfig {
    /// Create an empty allowlist config (no phrases, no entity restriction).
    pub fn empty() -> Self {
        Self {
            phrases: HashMap::new(),
            case_sensitive: false,
            match_mode: MatchMode::Substring,
            apply_to_entities: HashSet::new(),
            building_entity_tokens: HashSet::new(),
            royal_title_person_tokens: HashSet::new(),
            building_context_words: HashSet::new(),
            custom_phrases: Vec::new(),
        }
    }

    /// Parse an allowlist config from YAML text.
    pub fn from_yaml(yaml: &str) -> Result<Self, String> {
        let value: serde_yaml::Value =
            serde_yaml::from_str(yaml).map_err(|e| format!("invalid allowlist YAML: {e}"))?;
        let mut cfg = Self::empty();

        if let Some(categories) = value
            .get("allowlist")
            .and_then(serde_yaml::Value::as_mapping)
        {
            for (category_value, languages_value) in categories {
                let Some(category) = category_value.as_str() else {
                    continue;
                };
                let Some(languages) = languages_value.as_mapping() else {
                    continue;
                };
                let mut language_map = HashMap::new();
                for (lang_value, phrases_value) in languages {
                    let Some(lang) = lang_value.as_str() else {
                        continue;
                    };
                    let Some(phrase_values) = phrases_value.as_sequence() else {
                        continue;
                    };
                    let phrases: HashSet<String> = phrase_values
                        .iter()
                        .filter_map(serde_yaml::Value::as_str)
                        .map(|phrase| phrase.replace("kur Kurfürst", "kurfürst"))
                        .collect();
                    match category {
                        "building" => cfg.building_entity_tokens.extend(phrases.iter().cloned()),
                        "title" => cfg
                            .royal_title_person_tokens
                            .extend(phrases.iter().cloned()),
                        "place" => cfg.building_context_words.extend(phrases.iter().cloned()),
                        _ => {}
                    }
                    language_map.insert(lang.to_string(), phrases);
                }
                cfg.phrases.insert(category.to_string(), language_map);
            }
        }

        cfg.building_entity_tokens
            .extend(BUILDING_ENTITY_TOKENS.iter().map(|s| (*s).to_string()));
        cfg.royal_title_person_tokens
            .extend(ROYAL_TITLE_PERSON_TOKENS.iter().map(|s| (*s).to_string()));
        cfg.building_context_words
            .extend(BUILDING_CONTEXT_WORDS.iter().map(|s| (*s).to_string()));

        if let Some(settings) = value.get("settings") {
            if let Some(case_sensitive) = settings.get("case_sensitive").and_then(|v| v.as_bool()) {
                cfg.case_sensitive = case_sensitive;
            }
            if let Some(mode) = settings.get("match_mode").and_then(|v| v.as_str()) {
                cfg.match_mode = if mode.eq_ignore_ascii_case("word") {
                    MatchMode::Word
                } else if mode.eq_ignore_ascii_case("regex") {
                    MatchMode::Regex
                } else {
                    MatchMode::Substring
                };
            }
            if let Some(entities) = settings
                .get("apply_to_entities")
                .and_then(|v| v.as_sequence())
            {
                cfg.apply_to_entities = entities
                    .iter()
                    .filter_map(serde_yaml::Value::as_str)
                    .map(canonical_entity)
                    .collect();
            }
        }
        Ok(cfg)
    }

    /// Parse the embedded default allowlist YAML.
    pub fn from_default_yaml() -> Self {
        Self::from_yaml(DEFAULT_ALLOWLIST_YAML).unwrap_or_else(|_| Self::empty())
    }

    /// Add a phrase to the allowlist (matched according to `match_mode`).
    pub fn add_phrase(&mut self, phrase: &str) {
        if !phrase.is_empty() && !self.custom_phrases.iter().any(|p| p == phrase) {
            self.custom_phrases.push(phrase.to_string());
        }
    }

    fn normalize(&self, text: &str) -> String {
        if self.case_sensitive {
            text.to_string()
        } else {
            text.to_lowercase()
        }
    }

    fn all_phrases(&self) -> impl Iterator<Item = &String> {
        self.phrases
            .values()
            .flat_map(|languages| languages.values())
            .flatten()
            .chain(self.custom_phrases.iter())
    }

    fn matches_allowlist(&self, entity_text: &str) -> bool {
        let et = self.normalize(entity_text);
        match self.match_mode {
            MatchMode::Substring => {
                for phrase in self.all_phrases() {
                    let p = self.normalize(phrase);
                    if !p.is_empty() && (et == p || et.contains(&p)) {
                        return true;
                    }
                }
                self.building_entity_tokens.contains(&et)
                    || self.royal_title_person_tokens.contains(&et)
                    || self.building_context_words.contains(&et)
            }
            MatchMode::Word => {
                let word_in = |needle: &str| -> bool {
                    let pattern = format!(r"\b{}\b", regex::escape(needle));
                    Regex::new(&pattern).is_ok_and(|re| re.is_match(&et))
                };
                for phrase in self.all_phrases() {
                    let p = self.normalize(phrase);
                    if !p.is_empty() && (et == p || word_in(&p)) {
                        return true;
                    }
                }
                self.building_entity_tokens
                    .iter()
                    .chain(self.royal_title_person_tokens.iter())
                    .chain(self.building_context_words.iter())
                    .any(|token| {
                        let t = self.normalize(token);
                        et == t || word_in(&t)
                    })
            }
            MatchMode::Regex => self.all_phrases().any(|phrase| {
                let pattern = if self.case_sensitive {
                    phrase.clone()
                } else {
                    format!("(?i){phrase}")
                };
                Regex::new(&pattern).is_ok_and(|re| re.is_match(entity_text))
            }),
        }
    }

    /// Check whether `entity_text` matches the allowlist (no entity-type restriction).
    pub fn is_allowlisted(&self, entity_text: &str) -> bool {
        self.matches_allowlist(entity_text)
    }

    /// Check whether a span of type `entity_type` with text `entity_text` is allowlisted.
    /// Returns `false` when `apply_to_entities` is non-empty and does not contain
    /// the canonical entity type.
    pub fn is_allowlisted_for(&self, entity_type: &str, entity_text: &str) -> bool {
        self.should_apply(entity_type) && self.matches_allowlist(entity_text)
    }

    /// Check if allowlist suppression applies to `canonical` (normalized first).
    pub fn should_apply(&self, canonical: &str) -> bool {
        self.apply_to_entities.is_empty()
            || self
                .apply_to_entities
                .contains(&canonical_entity(canonical))
    }

    /// Whether the `PERSON` span at `(start, end)` in `text` is a building/royal-title
    /// false positive: the span contains a building token, or it starts with a royal
    /// title and a building context word appears within +/-40 chars of the span.
    pub fn is_person_false_positive(&self, text: &str, start: usize, end: usize) -> bool {
        let safe_start = ceil_char_boundary(text, start.min(text.len()));
        let safe_end = floor_char_boundary(text, end.min(text.len()));
        if safe_start >= safe_end {
            return false;
        }
        let span_lower = text[safe_start..safe_end].to_lowercase();
        let has_word = |token: &str| {
            span_lower
                .split(|c: char| !c.is_alphanumeric())
                .any(|word| word == token)
        };
        if self
            .building_entity_tokens
            .iter()
            .any(|token| has_word(&token.to_lowercase()))
            || BUILDING_ENTITY_TOKENS.iter().any(|token| has_word(token))
        {
            return true;
        }
        let first_word = span_lower.split_whitespace().next().unwrap_or("");
        let is_royal = self
            .royal_title_person_tokens
            .iter()
            .any(|t| t.to_lowercase() == first_word)
            || ROYAL_TITLE_PERSON_TOKENS.contains(&first_word);
        if !is_royal {
            return false;
        }
        let (win_start, win_end) = window_bounds(text, safe_start, safe_end, 40);
        if win_start >= win_end {
            return false;
        }
        let window_lower = text[win_start..win_end].to_lowercase();
        self.building_context_words
            .iter()
            .any(|word| window_lower.contains(&word.to_lowercase()))
            || BUILDING_CONTEXT_WORDS
                .iter()
                .any(|word| window_lower.contains(word))
    }
}

// ---------------------------------------------------------------------------
// Custom entity definitions
// ---------------------------------------------------------------------------

/// Custom entity definition supplied by the caller.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomEntityDef {
    pub name: String,
    pub pattern: String,
    pub checksum: Option<ChecksumKind>,
    pub mask_with: Option<String>,
}

/// Optional checksum validation for custom entities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChecksumKind {
    Luhn,
    IbanMod97,
}

/// Maximum number of custom entity definitions.
pub const MAX_CUSTOM_ENTITIES: usize = 25;

/// Validate custom entity definitions: at most 25 entries, each name matching
/// `^[a-z][a-z0-9_]{0,63}$`, and each pattern compiling as a regex.
pub fn validate_custom_entities(defs: &[CustomEntityDef]) -> Result<(), String> {
    if defs.len() > MAX_CUSTOM_ENTITIES {
        return Err(format!(
            "Too many custom entities: {} (max {})",
            defs.len(),
            MAX_CUSTOM_ENTITIES
        ));
    }
    for def in defs {
        let valid_name = !def.name.is_empty()
            && def.name.len() <= 64
            && def
                .name
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_lowercase())
            && def
                .name
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        if !valid_name {
            return Err(format!(
                "Invalid custom entity name '{}': must match ^[a-z][a-z0-9_]{{0,63}}$",
                def.name
            ));
        }
        if let Err(e) = Regex::new(&def.pattern) {
            return Err(format!("Invalid custom entity pattern '{}': {e}", def.name));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Actions, placeholders, spans, detector config
// ---------------------------------------------------------------------------

/// Action to take when PII is detected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PiiAction {
    Block,
    Mask,
    Cloak,
    Flag,
}

/// Style of placeholder used when redacting a span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PlaceholderStyle {
    Typed,
    NetAiRedacted,
    Uniform(String),
}

/// Origin of a detected span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SpanSource {
    Tier1,
    Tier2Ner,
    Custom,
}

/// A detected PII span (byte offsets into the original text).
#[derive(Debug, Clone, PartialEq)]
pub struct PiiSpan {
    pub entity_type: String,
    pub start: usize,
    pub end: usize,
    pub score: f64,
    pub text: String,
    pub source: SpanSource,
}

/// PII detector configuration.
#[derive(Debug, Clone)]
pub struct PiiDetectorConfig {
    /// Enabled entities. `None` enables all Tier-1 detectors except `URL` and
    /// `DATE_TIME`. `Some(list)` is normalized via `canonical_entity`; if
    /// `"SECRET"` is in the list, all secret entity types are enabled too.
    pub enabled_entities: Option<Vec<String>>,
    /// Custom entity definitions (see `validate_custom_entities`).
    pub custom_entities: Vec<CustomEntityDef>,
    /// Allowlist configuration.
    pub allowlist: AllowlistConfig,
    /// Entity types kept only when a `PERSON` span shares their sentence.
    pub require_person_context: Vec<String>,
    /// Minimum confidence for a span to survive (0.0-1.0).
    pub confidence_threshold: f64,
}

impl Default for PiiDetectorConfig {
    fn default() -> Self {
        Self {
            enabled_entities: None,
            custom_entities: Vec::new(),
            allowlist: AllowlistConfig::from_default_yaml(),
            require_person_context: Vec::new(),
            confidence_threshold: 0.5,
        }
    }
}

impl PiiDetectorConfig {
    /// Custom replacement masks from `CustomEntityDef::mask_with`, keyed by the
    /// lowercase definition name, the definition name, and its canonical form.
    pub fn custom_masks(&self) -> HashMap<String, String> {
        let mut masks = HashMap::new();
        for def in &self.custom_entities {
            if let Some(mask) = &def.mask_with {
                masks.insert(def.name.trim().to_lowercase(), mask.clone());
                masks.insert(def.name.clone(), mask.clone());
                masks.insert(canonical_entity(&def.name), mask.clone());
            }
        }
        masks
    }
}

// ---------------------------------------------------------------------------
// Entity metadata and GDPR baseline
// ---------------------------------------------------------------------------

/// All entity metadata: `(id, name, group, description, gdpr_required)`.
pub const ALL_ENTITY_METADATA: &[(&str, &str, &str, &str, bool)] = &[
    (
        "PERSON",
        "Person Names",
        "Contact",
        "Names of living natural persons.",
        true,
    ),
    (
        "EMAIL_ADDRESS",
        "Email Addresses",
        "Contact",
        "Directly identifying contact data.",
        true,
    ),
    (
        "PHONE_NUMBER",
        "Phone Numbers",
        "Contact",
        "Directly identifying contact data.",
        true,
    ),
    (
        "IBAN_CODE",
        "IBAN / Bank Accounts",
        "Financial",
        "Bank account numbers (IBAN).",
        true,
    ),
    (
        "CREDIT_CARD",
        "Credit Cards",
        "Financial",
        "Payment card numbers.",
        true,
    ),
    (
        "CRYPTO",
        "Crypto Wallets",
        "Financial",
        "Cryptocurrency wallet addresses.",
        true,
    ),
    (
        "PASSPORT",
        "Passport Numbers",
        "Identity",
        "Passport and travel-document numbers.",
        true,
    ),
    (
        "NRP",
        "National ID Numbers",
        "Identity",
        "National registration numbers.",
        true,
    ),
    (
        "IP_ADDRESS",
        "IP Addresses",
        "Network",
        "IP addresses are personal data under GDPR.",
        true,
    ),
    (
        "LOCATION",
        "Locations",
        "Place",
        "Geographic locations and addresses.",
        false,
    ),
    (
        "ORGANIZATION",
        "Organizations",
        "Organization",
        "Organization names.",
        false,
    ),
    (
        "URL",
        "URLs",
        "Network",
        "Web addresses; rarely personal data on their own.",
        false,
    ),
    ("DATE_TIME", "Date/Time", "Other", "Dates and times.", false),
    (
        "SSN",
        "US SSN",
        "Identity",
        "US Social Security Number (ddd-dd-dddd).",
        false,
    ),
    (
        "DE_TAX_ID",
        "German Steuer-ID",
        "Financial",
        "German tax ID (11 digits, Mod 11,10).",
        false,
    ),
    (
        "MAC_ADDRESS",
        "MAC Addresses",
        "Network",
        "Network interface MAC addresses.",
        false,
    ),
    (
        "API_KEY_OPENAI",
        "OpenAI API Key",
        "Secret",
        "OpenAI secret key (sk-...).",
        false,
    ),
    (
        "API_KEY_ANTHROPIC",
        "Anthropic API Key",
        "Secret",
        "Anthropic secret key (sk-ant-...).",
        false,
    ),
    (
        "AWS_ACCESS_KEY",
        "AWS Access Key",
        "Secret",
        "AWS access key ID (AKIA/ASIA...).",
        false,
    ),
    (
        "AWS_SECRET_KEY",
        "AWS Secret Key",
        "Secret",
        "AWS secret access key (40 chars).",
        false,
    ),
    (
        "GITHUB_TOKEN",
        "GitHub Token",
        "Secret",
        "GitHub personal access token.",
        false,
    ),
    (
        "JWT",
        "JSON Web Token",
        "Secret",
        "JWT bearer token (header.payload.signature).",
        false,
    ),
    (
        "PRIVATE_KEY_PEM",
        "Private Key PEM",
        "Secret",
        "PEM-encoded private key block.",
        false,
    ),
    (
        "BEARER_TOKEN",
        "Bearer Token",
        "Secret",
        "Bearer authentication token.",
        false,
    ),
    ("SECRET", "Secret", "Secret", "Generic secret value.", false),
];

/// Entities that must be enabled for GDPR compliance.
pub const GDPR_REQUIRED_ENTITIES: &[&str] = &[
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IBAN_CODE",
    "CREDIT_CARD",
    "CRYPTO",
    "PASSPORT",
    "NRP",
    "IP_ADDRESS",
];

/// Whether `enabled` (normalized via `canonical_entity`) covers all GDPR-required entities.
pub fn is_gdpr_compliant(enabled: &[String]) -> bool {
    let enabled_set: HashSet<String> = enabled.iter().map(|s| canonical_entity(s)).collect();
    GDPR_REQUIRED_ENTITIES
        .iter()
        .all(|req| enabled_set.contains(*req))
}

/// Replace URL spans with `|URL|` (kept for callers that pre-process text).
pub fn protect_urls(text: &str) -> String {
    URL_PATTERN.replace_all(text, "|URL|").into_owned()
}

// ---------------------------------------------------------------------------
// Checksums and UTF-8-safe boundaries
// ---------------------------------------------------------------------------

/// Generic Luhn checksum over the digit content of `num`
/// (used for custom entities, where no card-length restriction applies).
fn luhn_passes(num: &str) -> bool {
    let digits: Vec<u32> = num
        .chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| c.to_digit(10).unwrap_or(0))
        .collect();
    if digits.len() < 2 || digits.iter().all(|&d| d == 0) {
        return false;
    }
    let parity = digits.len() % 2;
    let mut sum = 0u32;
    for (i, &d) in digits.iter().enumerate() {
        let mut d = d;
        if i % 2 == parity {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    sum.is_multiple_of(10)
}

/// Credit-card Luhn check: 13-19 digits, not all zero, Luhn-valid.
pub fn luhn_check(num: &str) -> bool {
    let digit_count = num.chars().filter(|c| c.is_ascii_digit()).count();
    (13..=19).contains(&digit_count) && luhn_passes(num)
}

/// Validate a German Steuer-ID (SteuerIdentifikationsnummer) per ISO 7064 Mod 11,10.
/// The 11-digit number has a check digit as the last digit.
pub fn is_valid_de_tax_id(s: &str) -> bool {
    let digits: Vec<u32> = s.chars().filter_map(|c| c.to_digit(10)).collect();
    if digits.len() != 11 {
        return false;
    }
    let mut product = 10u32;
    for &d in &digits[..10] {
        let mut sum = (d + product) % 10;
        if sum == 0 {
            sum = 10;
        }
        product = (sum * 2) % 11;
    }
    let check = (11 - product) % 10;
    check == digits[10]
}

/// ISO 7064 Mod-97 IBAN check, computed incrementally (`% 97` each step)
/// so 34-character IBANs never overflow.
pub fn iban_mod97_check(iban: &str) -> bool {
    let clean: String = iban
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_uppercase();
    if !(15..=34).contains(&clean.len()) {
        return false;
    }
    let shifted = format!("{}{}", &clean[4..], &clean[..4]);
    let mut rem: u32 = 0;
    for c in shifted.chars() {
        if let Some(digit) = c.to_digit(10) {
            rem = (rem * 10 + digit) % 97;
        } else if c.is_ascii_alphabetic() {
            let val = c as u32 - 'A' as u32 + 10;
            rem = (rem * 100 + val) % 97;
        } else {
            return false;
        }
    }
    rem == 1
}

/// Largest char boundary `<= byte_pos` (or `text.len()` past the end).
fn floor_char_boundary(text: &str, byte_pos: usize) -> usize {
    if byte_pos >= text.len() {
        return text.len();
    }
    let mut result = 0usize;
    for (i, _) in text.char_indices() {
        if i > byte_pos {
            break;
        }
        result = i;
    }
    result
}

/// Smallest char boundary `>= byte_pos` (or `text.len()` past the end).
fn ceil_char_boundary(text: &str, byte_pos: usize) -> usize {
    if byte_pos >= text.len() {
        return text.len();
    }
    for (i, _) in text.char_indices() {
        if i >= byte_pos {
            return i;
        }
    }
    text.len()
}

/// Byte window extending `radius_chars` characters around `(start, end)`,
/// aligned to char boundaries.
fn window_bounds(text: &str, start: usize, end: usize, radius_chars: usize) -> (usize, usize) {
    let starts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    if starts.is_empty() {
        return (0, text.len());
    }
    let start_char = starts.iter().filter(|&&i| i <= start).count();
    let end_char = starts.iter().filter(|&&i| i < end).count();
    let from_char = start_char.saturating_sub(radius_chars);
    let to_char = end_char + radius_chars;
    let win_start = starts.get(from_char).copied().unwrap_or(0);
    let win_end = if to_char >= starts.len() {
        text.len()
    } else {
        starts[to_char]
    };
    (win_start.min(text.len()), win_end.min(text.len()))
}

fn context_window_lowercase(text: &str, start: usize, end: usize) -> String {
    let (ws, we) = window_bounds(text, start, end, 40);
    if ws >= we {
        String::new()
    } else {
        text[ws..we].to_lowercase()
    }
}

// ---------------------------------------------------------------------------
// Tier-1 detection
// ---------------------------------------------------------------------------

fn run_custom_entities(text: &str, config: &PiiDetectorConfig) -> Vec<PiiSpan> {
    let mut spans = Vec::new();
    for def in &config.custom_entities {
        let Ok(re) = Regex::new(&def.pattern) else {
            continue;
        };
        let entity_type = canonical_entity(&def.name);
        for m in re.find_iter(text) {
            let valid = match &def.checksum {
                Some(ChecksumKind::Luhn) => luhn_passes(m.as_str()),
                Some(ChecksumKind::IbanMod97) => iban_mod97_check(m.as_str()),
                None => true,
            };
            if valid {
                spans.push(PiiSpan {
                    entity_type: entity_type.clone(),
                    start: m.start(),
                    end: m.end(),
                    score: 0.8,
                    text: m.as_str().to_string(),
                    source: SpanSource::Custom,
                });
            }
        }
    }
    spans
}

/// Run enabled Tier-1 detectors plus custom entities, filter by
/// `confidence_threshold`, then merge with URL/allowlist/context rules.
pub fn detect_tier1(text: &str, config: &PiiDetectorConfig) -> Vec<PiiSpan> {
    let enabled_set: Option<HashSet<String>> = config
        .enabled_entities
        .as_ref()
        .map(|list| list.iter().map(|s| canonical_entity(s)).collect());
    let is_enabled = |entity_type: &str| -> bool {
        match &enabled_set {
            None => entity_type != "URL" && entity_type != "DATE_TIME",
            Some(set) => {
                (set.contains("SECRET") && is_secret_entity(entity_type))
                    || set.contains(&canonical_entity(entity_type))
            }
        }
    };

    let mut spans: Vec<PiiSpan> = Vec::new();
    let mut push = |entity_type: &str, start: usize, end: usize, score: f64| {
        spans.push(PiiSpan {
            entity_type: entity_type.to_string(),
            start,
            end,
            score,
            text: text[start..end].to_string(),
            source: SpanSource::Tier1,
        });
    };

    // URL (only emitted when explicitly enabled; always used for overlap protection in merge).
    if is_enabled("URL") {
        for m in URL_PATTERN.find_iter(text) {
            push("URL", m.start(), m.end(), 0.85);
        }
    }

    // Email.
    if is_enabled("EMAIL_ADDRESS") {
        for m in EMAIL_PATTERN.find_iter(text) {
            push("EMAIL_ADDRESS", m.start(), m.end(), 0.9);
        }
    }

    // Credit card (Luhn, not all-zero, prev/next char must not be ASCII digit).
    if is_enabled("CREDIT_CARD") {
        for m in CREDIT_CARD_PATTERN.find_iter(text) {
            let clean: String = m.as_str().chars().filter(|c| c.is_ascii_digit()).collect();
            if !luhn_check(&clean) {
                continue;
            }
            let prev = if m.start() > 0 {
                text[..m.start()].chars().next_back()
            } else {
                None
            };
            let next = if m.end() < text.len() {
                text[m.end()..].chars().next()
            } else {
                None
            };
            if prev.is_some_and(|c| c.is_ascii_digit()) || next.is_some_and(|c| c.is_ascii_digit())
            {
                continue;
            }
            push("CREDIT_CARD", m.start(), m.end(), 0.85);
        }
    }

    // IBAN (Mod-97). Ranges kept to skip NRP overlaps below.
    let mut iban_ranges: Vec<(usize, usize)> = Vec::new();
    for m in IBAN_PATTERN.find_iter(text) {
        if iban_mod97_check(m.as_str()) {
            iban_ranges.push((m.start(), m.end()));
            if is_enabled("IBAN_CODE") {
                push("IBAN_CODE", m.start(), m.end(), 0.85);
            }
        }
    }

    // German Steuer-ID (ISO 7064 Mod 11,10; score boost near steuer/idnr/tax context).
    if is_enabled("DE_TAX_ID") {
        for m in STEUER_ID_PATTERN.find_iter(text) {
            if !is_valid_de_tax_id(m.as_str()) {
                continue;
            }
            let context = context_window_lowercase(text, m.start(), m.end());
            let score = if context.contains("steuer")
                || context.contains("idnr")
                || context.contains("tax")
            {
                0.95
            } else {
                0.85
            };
            push("DE_TAX_ID", m.start(), m.end(), score);
        }
    }

    // NRP (skipping IBAN overlaps).
    if is_enabled("NRP") {
        for m in NRP_PATTERN.find_iter(text) {
            let overlaps_iban = iban_ranges
                .iter()
                .any(|&(s, e)| m.start() < e && m.end() > s);
            if !overlaps_iban {
                push("NRP", m.start(), m.end(), 0.8);
            }
        }
    }

    // Passport: labeled form uses capture group 1, standalone form the whole match.
    if is_enabled("PASSPORT") {
        for cap in PASSPORT_PATTERN.captures_iter(text) {
            if let Some(m) = cap.get(1).or_else(|| cap.get(0)) {
                push("PASSPORT", m.start(), m.end(), 0.85);
            }
        }
    }

    // SSN: US form validated by parts; German SVNR uses capture group 4.
    if is_enabled("SSN") {
        for cap in SSN_PATTERN.captures_iter(text) {
            if let Some(m) = cap.get(4) {
                push("SSN", m.start(), m.end(), 0.85);
            } else if let (Some(area), Some(group), Some(serial)) =
                (cap.get(1), cap.get(2), cap.get(3))
            {
                let parse = |s: &str| s.parse::<u32>().unwrap_or(0);
                let (area_n, group_n, serial_n) = (
                    parse(area.as_str()),
                    parse(group.as_str()),
                    parse(serial.as_str()),
                );
                let valid = area_n != 0
                    && area_n != 666
                    && !(900..=999).contains(&area_n)
                    && group_n != 0
                    && serial_n != 0;
                if valid {
                    let whole = cap.get(0).expect("full match exists");
                    push("SSN", whole.start(), whole.end(), 0.9);
                }
            }
        }
    }

    // Phone number.
    if is_enabled("PHONE_NUMBER") {
        for m in PHONE_PATTERN.find_iter(text) {
            let ft = m.as_str();
            let digit_count = ft.chars().filter(|c| c.is_ascii_digit()).count();
            if !(7..=16).contains(&digit_count) {
                continue;
            }
            let blocked_by_prev = (ft.starts_with('+') || ft.starts_with("00"))
                && m.start() > 0
                && text[..m.start()]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '+');
            if blocked_by_prev {
                continue;
            }
            // Reject phone numbers that look like dates (YYYY-MM-DD or DD.MM.YYYY).
            let phone_text = ft;
            if phone_text.len() >= 10 {
                let could_be_iso = phone_text.chars().nth(4) == Some('-')
                    && phone_text.chars().nth(7) == Some('-');
                let could_be_dach = phone_text.chars().nth(2) == Some('.')
                    && phone_text.chars().nth(5) == Some('.');
                if could_be_iso || could_be_dach {
                    continue;
                }
            }
            push("PHONE_NUMBER", m.start(), m.end(), 0.85);
        }
    }

    // IPv4 (adjacent char must not be '.').
    if is_enabled("IP_ADDRESS") {
        for m in IPV4_PATTERN.find_iter(text) {
            let prev = if m.start() > 0 {
                text[..m.start()].chars().next_back()
            } else {
                None
            };
            let next = if m.end() < text.len() {
                text[m.end()..].chars().next()
            } else {
                None
            };
            if prev.is_some_and(|c| c == '.') || next.is_some_and(|c| c == '.') {
                continue;
            }
            push("IP_ADDRESS", m.start(), m.end(), 0.85);
        }
    }

    // IPv6 (parse-validated, at least two ':', bounded by non-hex/non-colon chars).
    if is_enabled("IP_ADDRESS") {
        for m in IPV6_PATTERN.find_iter(text) {
            let c = m.as_str();
            if c.matches(':').count() < 2 || c.parse::<std::net::Ipv6Addr>().is_err() {
                continue;
            }
            let prev = if m.start() > 0 {
                text[..m.start()].chars().next_back()
            } else {
                None
            };
            let next = if m.end() < text.len() {
                text[m.end()..].chars().next()
            } else {
                None
            };
            let bounded = prev.is_none_or(|ch| !(ch.is_ascii_hexdigit() || ch == ':'))
                && next.is_none_or(|ch| !(ch.is_ascii_hexdigit() || ch == ':'));
            if bounded {
                push("IP_ADDRESS", m.start(), m.end(), 0.8);
            }
        }
    }

    // MAC address.
    if is_enabled("MAC_ADDRESS") {
        for m in MAC_PATTERN.find_iter(text) {
            push("MAC_ADDRESS", m.start(), m.end(), 0.85);
        }
    }

    // Crypto wallets.
    if is_enabled("CRYPTO") {
        for m in CRYPTO_PATTERN.find_iter(text) {
            push("CRYPTO", m.start(), m.end(), 0.85);
        }
    }

    // Person (cue-based; capture group 1 is the name span only).
    if is_enabled("PERSON") {
        for cap in PERSON_PATTERN.captures_iter(text) {
            if let Some(m) = cap.get(1) {
                push("PERSON", m.start(), m.end(), 0.9);
            }
        }
    }

    // Secrets.
    if is_enabled("API_KEY_OPENAI") {
        for m in API_KEY_OPENAI_PATTERN.find_iter(text) {
            if !m.as_str().starts_with("sk-ant-") {
                push("API_KEY_OPENAI", m.start(), m.end(), 0.95);
            }
        }
    }
    if is_enabled("API_KEY_ANTHROPIC") {
        for m in API_KEY_ANTHROPIC_PATTERN.find_iter(text) {
            push("API_KEY_ANTHROPIC", m.start(), m.end(), 0.95);
        }
    }
    if is_enabled("AWS_ACCESS_KEY") {
        for m in AWS_ACCESS_KEY_PATTERN.find_iter(text) {
            push("AWS_ACCESS_KEY", m.start(), m.end(), 0.95);
        }
    }
    if is_enabled("AWS_SECRET_KEY") {
        for m in AWS_SECRET_KEY_PATTERN.find_iter(text) {
            push("AWS_SECRET_KEY", m.start(), m.end(), 0.95);
        }
    }
    if is_enabled("GITHUB_TOKEN") {
        for m in GITHUB_TOKEN_PATTERN.find_iter(text) {
            push("GITHUB_TOKEN", m.start(), m.end(), 0.95);
        }
    }
    if is_enabled("JWT") {
        for m in JWT_PATTERN.find_iter(text) {
            push("JWT", m.start(), m.end(), 0.95);
        }
    }
    if is_enabled("PRIVATE_KEY_PEM") {
        for m in PRIVATE_KEY_PEM_PATTERN.find_iter(text) {
            push("PRIVATE_KEY_PEM", m.start(), m.end(), 0.95);
        }
    }
    if is_enabled("BEARER_TOKEN") {
        for m in BEARER_TOKEN_PATTERN.find_iter(text) {
            push("BEARER_TOKEN", m.start(), m.end(), 0.9);
        }
    }

    let mut all_spans: Vec<PiiSpan> = spans
        .into_iter()
        .filter(|span| span.score >= config.confidence_threshold)
        .collect();
    all_spans.extend(
        run_custom_entities(text, config)
            .into_iter()
            .filter(|span| span.score >= config.confidence_threshold),
    );
    merge_spans(
        text,
        all_spans,
        &config.allowlist,
        &config.require_person_context,
    )
}

// ---------------------------------------------------------------------------
// Span merging
// ---------------------------------------------------------------------------

/// Merge and filter PII spans:
/// 1. Drop non-`URL` spans overlapping `URL_PATTERN` spans.
/// 2. Drop allowlisted spans and `PERSON` building/royal-title false positives.
/// 3. Apply `require_person_context` using `[.!?;:\n]+` sentence boundaries.
/// 4. Deduplicate overlaps preferring secret > score > length > earlier start.
/// 5. Sort ascending by `(start, end)`.
pub fn merge_spans(
    text: &str,
    spans: Vec<PiiSpan>,
    allowlist: &AllowlistConfig,
    require_person_context: &[String],
) -> Vec<PiiSpan> {
    let url_spans: Vec<(usize, usize)> = URL_PATTERN
        .find_iter(text)
        .map(|m| (m.start(), m.end()))
        .collect();
    let no_url_overlap: Vec<PiiSpan> = spans
        .into_iter()
        .filter(|span| {
            canonical_entity(&span.entity_type) == "URL"
                || !url_spans
                    .iter()
                    .any(|&(us, ue)| span.start < ue && span.end > us)
        })
        .collect();

    let no_allowlist: Vec<PiiSpan> = no_url_overlap
        .into_iter()
        .filter(|span| {
            if allowlist.is_allowlisted_for(&span.entity_type, &span.text) {
                return false;
            }
            !(canonical_entity(&span.entity_type) == "PERSON"
                && allowlist.is_person_false_positive(text, span.start, span.end))
        })
        .collect();

    let with_context = apply_person_context(&no_allowlist, text, require_person_context);
    let mut result = deduplicate_spans(&with_context);
    result.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.end.cmp(&b.end)));
    result
}

/// Keep spans whose canonical type is in `require_person_context` only when a
/// `PERSON` span exists in the same sentence (`[.!?;:\n]+` boundaries).
fn apply_person_context(
    spans: &[PiiSpan],
    text: &str,
    require_person_context: &[String],
) -> Vec<PiiSpan> {
    let required: HashSet<String> = require_person_context
        .iter()
        .map(|s| canonical_entity(s))
        .collect();
    if required.is_empty() {
        return spans.to_vec();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let is_terminator = |c: char| matches!(c, '.' | '!' | '?' | ';' | ':' | '\n');
    let mut sentences: Vec<(usize, usize)> = Vec::new();
    let mut sent_start = 0usize;
    let mut idx = 0usize;
    while idx < chars.len() {
        let (pos, c) = chars[idx];
        idx += 1;
        if is_terminator(c) {
            let mut sent_end = pos + c.len_utf8();
            while idx < chars.len() && is_terminator(chars[idx].1) {
                sent_end = chars[idx].0 + chars[idx].1.len_utf8();
                idx += 1;
            }
            if sent_end > sent_start {
                sentences.push((sent_start, sent_end));
            }
            sent_start = sent_end;
        }
    }
    if sent_start < text.len() {
        sentences.push((sent_start, text.len()));
    }
    let sentence_of = |start: usize, end: usize| -> Option<usize> {
        sentences.iter().position(|&(s, e)| start >= s && end <= e)
    };
    let person_sentences: Vec<Option<usize>> = spans
        .iter()
        .filter(|s| canonical_entity(&s.entity_type) == "PERSON")
        .map(|s| sentence_of(s.start, s.end))
        .collect();
    spans
        .iter()
        .filter(|span| {
            if !required.contains(&canonical_entity(&span.entity_type)) {
                return true;
            }
            let own = sentence_of(span.start, span.end);
            own.is_some() && person_sentences.iter().any(|&ps| ps.is_some() && ps == own)
        })
        .cloned()
        .collect()
}

/// Deduplicate overlapping spans: secret entities first, then higher score,
/// then longer span, then earlier start. Result is sorted by `(start, end)`.
fn deduplicate_spans(spans: &[PiiSpan]) -> Vec<PiiSpan> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut indices: Vec<usize> = (0..spans.len()).collect();
    indices.sort_by(|&i, &j| {
        let a_secret = is_secret_entity(&spans[i].entity_type);
        let b_secret = is_secret_entity(&spans[j].entity_type);
        b_secret
            .cmp(&a_secret)
            .then_with(|| {
                spans[j]
                    .score
                    .partial_cmp(&spans[i].score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                spans[j]
                    .end
                    .saturating_sub(spans[j].start)
                    .cmp(&spans[i].end.saturating_sub(spans[i].start))
            })
            .then_with(|| spans[i].start.cmp(&spans[j].start))
    });
    let mut eliminated: HashSet<usize> = HashSet::new();
    for &idx in &indices {
        if eliminated.contains(&idx) {
            continue;
        }
        let winner = &spans[idx];
        for (j, other) in spans.iter().enumerate() {
            if j != idx
                && !eliminated.contains(&j)
                && winner.start < other.end
                && winner.end > other.start
            {
                eliminated.insert(j);
            }
        }
    }
    let mut kept: Vec<PiiSpan> = spans
        .iter()
        .enumerate()
        .filter(|(i, _)| !eliminated.contains(i))
        .map(|(_, s)| s.clone())
        .collect();
    kept.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.end.cmp(&b.end)));
    kept
}

// ---------------------------------------------------------------------------
// Redaction
// ---------------------------------------------------------------------------

/// Redact `text` at `spans` using `style`, honoring `custom_masks`
/// (exact key, canonical key, then lowercase key). UTF-8 boundary safe and
/// tolerant of overlapping/unsorted spans (later overlapping spans are skipped).
pub fn redact_with_spans(
    text: &str,
    spans: &[PiiSpan],
    style: &PlaceholderStyle,
    custom_masks: &HashMap<String, String>,
) -> String {
    let mut sorted: Vec<&PiiSpan> = spans.iter().collect();
    sorted.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| a.end.cmp(&b.end)));

    let mut result = String::with_capacity(text.len());
    let mut cursor = 0usize;
    for span in sorted {
        let start = ceil_char_boundary(text, span.start.min(text.len()).min(span.end));
        let end = floor_char_boundary(text, span.end.min(text.len()).max(span.start));
        if start >= end || start < cursor {
            continue;
        }
        result.push_str(&text[cursor..start]);

        let canonical = canonical_entity(&span.entity_type);
        let replacement = custom_masks
            .get(&span.entity_type)
            .or_else(|| custom_masks.get(&canonical))
            .or_else(|| custom_masks.get(&span.entity_type.to_lowercase()))
            .cloned()
            .unwrap_or_else(|| match style {
                PlaceholderStyle::Typed => match canonical.as_str() {
                    "EMAIL_ADDRESS" => "[EMAIL]".to_string(),
                    "IBAN_CODE" => "[IBAN]".to_string(),
                    "PHONE_NUMBER" => "[PHONE]".to_string(),
                    "IP_ADDRESS" => "[IP]".to_string(),
                    _ => format!("[{canonical}]"),
                },
                PlaceholderStyle::NetAiRedacted => match canonical.as_str() {
                    "PERSON" => "[REDACTED_NAME]".to_string(),
                    "EMAIL_ADDRESS" => "[REDACTED_EMAIL]".to_string(),
                    "IBAN_CODE" => "[REDACTED_IBAN]".to_string(),
                    "CREDIT_CARD" => "[REDACTED_CARD]".to_string(),
                    "PHONE_NUMBER" => "[REDACTED_PHONE]".to_string(),
                    "IP_ADDRESS" => "[REDACTED_IP]".to_string(),
                    "LOCATION" => "[REDACTED_LOCATION]".to_string(),
                    "URL" => "[REDACTED_URL]".to_string(),
                    "CRYPTO" => "[REDACTED_CRYPTO]".to_string(),
                    _ => format!("[REDACTED_{canonical}]"),
                },
                PlaceholderStyle::Uniform(custom) => custom.clone(),
            });
        result.push_str(&replacement);
        cursor = end;
    }
    if cursor < text.len() {
        result.push_str(&text[cursor..]);
    }
    result
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn span_at(
        text: &str,
        entity_type: &str,
        needle: &str,
        score: f64,
        source: SpanSource,
    ) -> PiiSpan {
        let start = text
            .find(needle)
            .unwrap_or_else(|| panic!("needle {needle:?} not in {text:?}"));
        PiiSpan {
            entity_type: entity_type.to_string(),
            start,
            end: start + needle.len(),
            score,
            text: needle.to_string(),
            source,
        }
    }

    fn types<'a>(spans: &'a [PiiSpan], entity: &str) -> Vec<&'a PiiSpan> {
        spans.iter().filter(|s| s.entity_type == entity).collect()
    }

    #[test]
    fn test_default_allowlist_yaml_exists() {
        assert!(DEFAULT_ALLOWLIST_YAML.contains("allowlist:"));
        assert!(DEFAULT_ALLOWLIST_YAML.contains("schloss"));
        assert!(DEFAULT_ALLOWLIST_YAML.contains("wien"));
    }

    #[test]
    fn test_canonical_entity_mapping() {
        assert_eq!(canonical_entity("email"), "EMAIL_ADDRESS");
        assert_eq!(canonical_entity("phone"), "PHONE_NUMBER");
        assert_eq!(canonical_entity("credit_card"), "CREDIT_CARD");
        assert_eq!(canonical_entity("ssn"), "SSN");
        assert_eq!(canonical_entity("iban"), "IBAN_CODE");
        assert_eq!(canonical_entity("mac_address"), "MAC_ADDRESS");
        assert_eq!(canonical_entity("api_key_openai"), "API_KEY_OPENAI");
        assert_eq!(canonical_entity("api_key_anthropic"), "API_KEY_ANTHROPIC");
        assert_eq!(canonical_entity("aws_access_key"), "AWS_ACCESS_KEY");
        assert_eq!(canonical_entity("aws_secret_key"), "AWS_SECRET_KEY");
        assert_eq!(canonical_entity("github_token"), "GITHUB_TOKEN");
        assert_eq!(canonical_entity("jwt"), "JWT");
        assert_eq!(canonical_entity("private_key_pem"), "PRIVATE_KEY_PEM");
        assert_eq!(canonical_entity("bitcoin_address"), "CRYPTO");
        assert_eq!(canonical_entity("ethereum_address"), "CRYPTO");
        assert_eq!(canonical_entity("person"), "PERSON");
        assert_eq!(canonical_entity("location"), "LOCATION");
        assert_eq!(canonical_entity("organization"), "ORGANIZATION");
        assert_eq!(canonical_entity("url"), "URL");
        assert_eq!(canonical_entity("date_time"), "DATE_TIME");
        assert_eq!(canonical_entity("bearer_token"), "BEARER_TOKEN");
        assert_eq!(canonical_entity("de_tax_id"), "DE_TAX_ID");
        assert_eq!(canonical_entity("nrp"), "NRP");
        assert_eq!(canonical_entity("passport"), "PASSPORT");
        assert_eq!(canonical_entity("secret"), "SECRET");
        assert_eq!(canonical_entity("PERSON"), "PERSON");
        assert_eq!(canonical_entity("EMAIL_ADDRESS"), "EMAIL_ADDRESS");
        assert_eq!(canonical_entity("IBAN_CODE"), "IBAN_CODE");
        assert_eq!(canonical_entity("IP_ADDRESS"), "IP_ADDRESS");
        assert_eq!(canonical_entity("custom_entity"), "CUSTOM_ENTITY");
        assert_eq!(canonical_entity("  custom_entity  "), "CUSTOM_ENTITY");
    }

    #[test]
    fn test_is_secret_entity() {
        for secret in [
            "API_KEY_OPENAI",
            "API_KEY_ANTHROPIC",
            "AWS_ACCESS_KEY",
            "AWS_SECRET_KEY",
            "GITHUB_TOKEN",
            "JWT",
            "PRIVATE_KEY_PEM",
            "BEARER_TOKEN",
            "SECRET",
            "aws_secret_key",
            "github_token",
        ] {
            assert!(is_secret_entity(secret), "{secret} should be secret");
        }
        for non_secret in ["EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "PERSON"] {
            assert!(
                !is_secret_entity(non_secret),
                "{non_secret} should not be secret"
            );
        }
    }

    #[test]
    fn test_luhn_valid_and_invalid() {
        assert!(luhn_check("4539148803436467"));
        assert!(luhn_check("4222222222222"));
        assert!(!luhn_check("4539148803436468"));
        assert!(!luhn_check("1234567812345678"));
        assert!(!luhn_check("0000000000000"));
    }

    #[test]
    fn test_iban_mod97() {
        assert!(iban_mod97_check("DE89370400440532013000"));
        assert!(iban_mod97_check("DE89 3704 0044 0532 0130 00"));
        assert!(!iban_mod97_check("DE28100700100505056729"));
        assert!(!iban_mod97_check("DE00000000000000000000"));
        assert!(!iban_mod97_check("DE12"));
    }

    #[test]
    fn test_detect_tier1_iban() {
        let config = PiiDetectorConfig::default();
        let valid = detect_tier1("IBAN DE89370400440532013000 Ende", &config);
        assert_eq!(types(&valid, "IBAN_CODE").len(), 1);
        let spaced = detect_tier1("IBAN DE89 3704 0044 0532 0130 00 Ende", &config);
        assert_eq!(types(&spaced, "IBAN_CODE").len(), 1);
        let invalid = detect_tier1("IBAN DE28100700100505056729 Ende", &config);
        assert!(types(&invalid, "IBAN_CODE").is_empty());
    }

    #[test]
    fn test_detect_tier1_credit_card() {
        let config = PiiDetectorConfig::default();
        let valid = detect_tier1("Karte 4539148803436467 ok", &config);
        assert_eq!(types(&valid, "CREDIT_CARD").len(), 1);
        let invalid = detect_tier1("Karte 4539148803436468 ok", &config);
        assert!(types(&invalid, "CREDIT_CARD").is_empty());
        let zeros = detect_tier1("Karte 0000000000000 ok", &config);
        assert!(types(&zeros, "CREDIT_CARD").is_empty());
    }

    #[test]
    fn test_steuer_id_checksum() {
        // 85020936458 satisfies ISO 7064 Mod 11,10 (check digit 8); ...451 does not.
        let config = PiiDetectorConfig::default();
        let valid = detect_tier1("Steuer-ID 85020936458 ok", &config);
        assert_eq!(types(&valid, "DE_TAX_ID").len(), 1);
        let invalid = detect_tier1("Steuer-ID 85020936451 ok", &config);
        assert!(types(&invalid, "DE_TAX_ID").is_empty());
        let zero_prefix = detect_tier1("01234567890", &config);
        assert!(types(&zero_prefix, "DE_TAX_ID").is_empty());
    }

    #[test]
    fn test_url_never_mangled() {
        let config = PiiDetectorConfig::default();
        for text in [
            "https://example.com/user@foo",
            "http://127.0.0.1:8080/path",
            "Siehe https://example.com/user@foo und info@firma.de",
        ] {
            let result = detect_tier1(text, &config);
            let in_url: Vec<&PiiSpan> = result
                .iter()
                .filter(|s| {
                    text[s.start..s.end].contains("://")
                        || text[s.start..s.end].contains("127.0.0.1")
                })
                .collect();
            assert!(
                in_url.is_empty(),
                "URL internals must not be redacted in {text:?}: {in_url:?}"
            );
            assert!(types(&result, "URL").is_empty(), "URL disabled by default");
        }
        let text = "https://example.com/user@foo";
        let result = detect_tier1(text, &config);
        assert!(types(&result, "EMAIL_ADDRESS").is_empty());
        assert!(types(&result, "IP_ADDRESS").is_empty());
        assert_eq!(
            redact_with_spans(
                text,
                &result,
                &PlaceholderStyle::NetAiRedacted,
                &HashMap::new()
            ),
            text
        );
        let mixed = detect_tier1(
            "Siehe https://example.com/user@foo und info@firma.de",
            &config,
        );
        assert_eq!(types(&mixed, "EMAIL_ADDRESS").len(), 1);
        assert_eq!(types(&mixed, "EMAIL_ADDRESS")[0].text, "info@firma.de");
    }

    #[test]
    fn test_url_enabled_emits_url_spans() {
        let config = PiiDetectorConfig {
            enabled_entities: Some(vec!["URL".to_string()]),
            ..Default::default()
        };
        let result = detect_tier1("https://example.com/user@foo", &config);
        assert_eq!(types(&result, "URL").len(), 1);
        assert!(types(&result, "EMAIL_ADDRESS").is_empty());
    }

    #[test]
    fn test_email_and_phone_detection() {
        let config = PiiDetectorConfig::default();
        let result = detect_tier1("Mail info@firma.de und Tel +49 30 12345678", &config);
        assert_eq!(types(&result, "EMAIL_ADDRESS").len(), 1);
        assert_eq!(types(&result, "PHONE_NUMBER").len(), 1);
        let dach = detect_tier1("Tel 030 12345678", &config);
        assert_eq!(types(&dach, "PHONE_NUMBER").len(), 1);
    }

    #[test]
    fn test_person_cue_capture_group() {
        let config = PiiDetectorConfig::default();
        let result = detect_tier1("Name: Max Mustermann", &config);
        let persons = types(&result, "PERSON");
        assert_eq!(persons.len(), 1);
        assert_eq!(persons[0].text, "Max Mustermann");
    }

    #[test]
    fn test_ssn_validation() {
        let config = PiiDetectorConfig::default();
        assert_eq!(types(&detect_tier1("219-09-9999", &config), "SSN").len(), 1);
        for invalid in [
            "000-09-9999",
            "666-09-9999",
            "900-09-9999",
            "219-00-9999",
            "219-09-0000",
        ] {
            assert!(
                types(&detect_tier1(invalid, &config), "SSN").is_empty(),
                "{invalid} must be rejected"
            );
        }
        let svnr = detect_tier1("SVNR: 12 345678 A 123", &config);
        let spans = types(&svnr, "SSN");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "12 345678 A 123");
    }

    #[test]
    fn test_passport_capture_group() {
        let config = PiiDetectorConfig::default();
        let labeled = detect_tier1("Reisepass: C01X2T345", &config);
        let spans = types(&labeled, "PASSPORT");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "C01X2T345");
        let standalone = detect_tier1("Nummer C71234567 ok", &config);
        assert_eq!(types(&standalone, "PASSPORT").len(), 1);
    }

    #[test]
    fn test_ip_mac_crypto_detection() {
        let config = PiiDetectorConfig::default();
        let result = detect_tier1("IP 192.168.1.10 MAC 00:1B:44:11:3A:B7", &config);
        assert_eq!(types(&result, "IP_ADDRESS").len(), 1);
        assert_eq!(types(&result, "MAC_ADDRESS").len(), 1);
        let v6 = detect_tier1("IPv6 2001:0db8:85a3:0000:0000:8a2e:0370:7334 ok", &config);
        assert!(!types(&v6, "IP_ADDRESS").is_empty());
        let eth = detect_tier1(
            "Wallet 0xde0B295669a9FD93d5F28D9Ec85E40f4cb697BAe ok",
            &config,
        );
        assert_eq!(types(&eth, "CRYPTO").len(), 1);
    }

    #[test]
    fn test_secrets_detection() {
        let config = PiiDetectorConfig::default();
        let text = concat!(
            "sk-proj-Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8 ",
            "sk-ant-Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8 ",
            "AKIAIOSFODNN7EXAMPLE ",
            "aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY ",
            "ghp_abcdefghijklmnopqrstuvwxyz0123456789 ",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c ",
            "-----BEGIN PRIVATE KEY-----\nMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8A\n-----END PRIVATE KEY----- ",
            "Bearer abcdefghijklmnopqrst1234"
        );
        let result = detect_tier1(text, &config);
        for entity in [
            "API_KEY_OPENAI",
            "API_KEY_ANTHROPIC",
            "AWS_ACCESS_KEY",
            "AWS_SECRET_KEY",
            "GITHUB_TOKEN",
            "JWT",
            "PRIVATE_KEY_PEM",
            "BEARER_TOKEN",
        ] {
            assert!(!types(&result, entity).is_empty(), "missing {entity}");
        }
        // sk-ant- must not be reported as an OpenAI key.
        let only_anthropic = detect_tier1("sk-ant-Ab1Cd2Ef3Gh4Ij5Kl6Mn7Op8", &config);
        assert!(types(&only_anthropic, "API_KEY_OPENAI").is_empty());
        assert_eq!(types(&only_anthropic, "API_KEY_ANTHROPIC").len(), 1);
    }

    #[test]
    fn test_enabled_entities_secret_and_alias() {
        let bearer_text = "Authorization: Bearer abcdefghijklmnopqrst1234";
        let secret_config = PiiDetectorConfig {
            enabled_entities: Some(vec!["secret".to_string()]),
            ..Default::default()
        };
        let result = detect_tier1(bearer_text, &secret_config);
        assert_eq!(types(&result, "BEARER_TOKEN").len(), 1);
        assert!(types(&result, "EMAIL_ADDRESS").is_empty());

        let alias_config = PiiDetectorConfig {
            enabled_entities: Some(vec!["email".to_string()]),
            ..Default::default()
        };
        let result = detect_tier1("info@firma.de +49 30 12345678", &alias_config);
        assert_eq!(types(&result, "EMAIL_ADDRESS").len(), 1);
        assert!(types(&result, "PHONE_NUMBER").is_empty());
    }

    #[test]
    fn test_allowlist_substring_mode() {
        let mut allowlist = AllowlistConfig::empty();
        allowlist.add_phrase("schloss");
        assert!(allowlist.is_allowlisted("Schloss Schönbrunn"));
        assert!(!allowlist.is_allowlisted("Mustermann"));
        // Never `phrase.contains(entity)`: a longer allowlist phrase must not
        // match a shorter entity.
        let mut allowlist = AllowlistConfig::empty();
        allowlist.add_phrase("max mustermann kg");
        assert!(!allowlist.is_allowlisted("Max Mustermann"));
        assert!(allowlist.is_allowlisted("Max Mustermann KG"));
    }

    #[test]
    fn test_allowlist_word_mode() {
        let mut allowlist = AllowlistConfig::empty();
        allowlist.match_mode = MatchMode::Word;
        allowlist.add_phrase("stuttgart");
        assert!(allowlist.is_allowlisted_for("LOCATION", "Stuttgart"));
        assert!(!allowlist.is_allowlisted_for("LOCATION", "Stuttgart123"));
    }

    #[test]
    fn test_allowlist_regex_mode() {
        let mut allowlist = AllowlistConfig::empty();
        allowlist.match_mode = MatchMode::Regex;
        allowlist.add_phrase("^schloss.*");
        assert!(allowlist.is_allowlisted("Schloss Schönbrunn"));
        assert!(!allowlist.is_allowlisted("Haus Schönbrunn"));
    }

    #[test]
    fn test_allowlist_apply_to_entities_from_yaml() {
        let allowlist = AllowlistConfig::from_default_yaml();
        assert!(allowlist.should_apply("PERSON"));
        assert!(allowlist.should_apply("LOCATION"));
        assert!(allowlist.should_apply("ORGANIZATION"));
        assert!(!allowlist.should_apply("DE_TAX_ID"));
        assert!(!allowlist.should_apply("EMAIL_ADDRESS"));
        assert!(!allowlist.case_sensitive);
        assert_eq!(allowlist.match_mode, MatchMode::Substring);
    }

    #[test]
    fn test_from_yaml_settings_and_phrases() {
        let yaml = "allowlist:\n  place:\n    de:\n      - passau\nsettings:\n  case_sensitive: true\n  match_mode: word\n  apply_to_entities:\n    - LOCATION\n";
        let allowlist = AllowlistConfig::from_yaml(yaml).expect("valid YAML");
        assert!(allowlist.case_sensitive);
        assert_eq!(allowlist.match_mode, MatchMode::Word);
        assert!(allowlist.should_apply("LOCATION"));
        assert!(!allowlist.should_apply("PERSON"));
        assert!(allowlist.is_allowlisted("passau"));
        assert!(AllowlistConfig::from_yaml("[invalid").is_err());
    }

    #[test]
    fn test_default_allowlist_token_sets() {
        let allowlist = AllowlistConfig::from_default_yaml();
        assert!(allowlist.building_entity_tokens.contains("schloss"));
        assert!(allowlist.building_entity_tokens.contains("palais"));
        assert!(allowlist.royal_title_person_tokens.contains("kaiser"));
        assert!(allowlist.building_context_words.contains("schloss"));
        assert!(allowlist.phrases.contains_key("place"));
        assert!(allowlist.phrases.contains_key("person_historical"));
    }

    #[test]
    fn test_allowlist_suppression_in_merge() {
        let allowlist = AllowlistConfig::from_default_yaml();
        let text = "Das Schloss Schönbrunn und Mozart aus Stuttgart";
        let spans = vec![
            span_at(
                text,
                "PERSON",
                "Schloss Schönbrunn",
                0.9,
                SpanSource::Tier2Ner,
            ),
            span_at(text, "PERSON", "Mozart", 0.9, SpanSource::Tier2Ner),
            span_at(text, "LOCATION", "Stuttgart", 0.9, SpanSource::Tier2Ner),
        ];
        assert!(merge_spans(text, spans, &allowlist, &[]).is_empty());
    }

    #[test]
    fn test_person_royal_title_building_context_suppression() {
        let allowlist = AllowlistConfig::from_default_yaml();
        let text = "Graf Ferdinand besuchte das Schloss";
        let span = span_at(text, "PERSON", "Graf Ferdinand", 0.9, SpanSource::Tier2Ner);
        assert!(allowlist.is_person_false_positive(text, span.start, span.end));
        assert!(merge_spans(text, vec![span], &allowlist, &[]).is_empty());
        // Same royal span without building context is kept.
        let text2 = "Graf Ferdinand reiste ab";
        let span2 = span_at(text2, "PERSON", "Graf Ferdinand", 0.9, SpanSource::Tier2Ner);
        assert!(!allowlist.is_person_false_positive(text2, span2.start, span2.end));
    }

    #[test]
    fn test_require_person_context() {
        let empty = AllowlistConfig::empty();
        // "Wien" alone: no PERSON in the sentence => LOCATION suppressed.
        let text = "Wien";
        let spans = vec![span_at(text, "LOCATION", "Wien", 0.9, SpanSource::Tier2Ner)];
        assert!(merge_spans(text, spans, &empty, &["LOCATION".to_string()]).is_empty());
        // Person in same sentence => both kept.
        let text = "Name: Max Mustermann in Wien";
        let spans = vec![
            span_at(text, "PERSON", "Max Mustermann", 0.9, SpanSource::Tier2Ner),
            span_at(text, "LOCATION", "Wien", 0.9, SpanSource::Tier2Ner),
        ];
        let merged = merge_spans(text, spans, &empty, &["LOCATION".to_string()]);
        assert_eq!(merged.len(), 2);
        assert!(merged.iter().any(|s| s.entity_type == "PERSON"));
        assert!(merged.iter().any(|s| s.entity_type == "LOCATION"));
        // Non-allowlisted city with the default allowlist: kept with a person.
        let allowlist = AllowlistConfig::from_default_yaml();
        let text = "Name: Max Mustermann in Passau";
        let spans = vec![
            span_at(text, "PERSON", "Max Mustermann", 0.9, SpanSource::Tier2Ner),
            span_at(text, "LOCATION", "Passau", 0.9, SpanSource::Tier2Ner),
        ];
        assert_eq!(
            merge_spans(text, spans, &allowlist, &["LOCATION".to_string()]).len(),
            2
        );
        // ...and suppressed without a person.
        let text = "Passau";
        let spans = vec![span_at(
            text,
            "LOCATION",
            "Passau",
            0.9,
            SpanSource::Tier2Ner,
        )];
        assert!(merge_spans(text, spans, &allowlist, &["LOCATION".to_string()]).is_empty());
    }

    #[test]
    fn test_validate_custom_entities() {
        let ok = vec![CustomEntityDef {
            name: "custom_id".to_string(),
            pattern: r"\b\d{3}-\d{2}-\d{4}\b".to_string(),
            checksum: None,
            mask_with: None,
        }];
        assert!(validate_custom_entities(&ok).is_ok());
        let max_ok: Vec<CustomEntityDef> = (0..25)
            .map(|i| CustomEntityDef {
                name: format!("entity{i}"),
                pattern: r"\d+".to_string(),
                checksum: None,
                mask_with: None,
            })
            .collect();
        assert!(validate_custom_entities(&max_ok).is_ok());
        let too_many: Vec<CustomEntityDef> = (0..26)
            .map(|i| CustomEntityDef {
                name: format!("entity{i}"),
                pattern: r"\d+".to_string(),
                checksum: None,
                mask_with: None,
            })
            .collect();
        assert!(validate_custom_entities(&too_many).is_err());
        for bad_name in ["Invalid", "1abc", "has-hyphen", "UPPER", ""] {
            let defs = vec![CustomEntityDef {
                name: bad_name.to_string(),
                pattern: r"\d+".to_string(),
                checksum: None,
                mask_with: None,
            }];
            assert!(
                validate_custom_entities(&defs).is_err(),
                "{bad_name} must be rejected"
            );
        }
        let long_name = "a".repeat(65);
        let defs = vec![CustomEntityDef {
            name: long_name,
            pattern: r"\d+".to_string(),
            checksum: None,
            mask_with: None,
        }];
        assert!(validate_custom_entities(&defs).is_err());
        let bad_regex = vec![CustomEntityDef {
            name: "bad_entity".to_string(),
            pattern: "[invalid".to_string(),
            checksum: None,
            mask_with: None,
        }];
        assert!(validate_custom_entities(&bad_regex).is_err());
    }

    #[test]
    fn test_custom_entity_luhn_checksum_detection() {
        let def = CustomEntityDef {
            name: "payment_card".to_string(),
            pattern: r"\b\d{13,19}\b".to_string(),
            checksum: Some(ChecksumKind::Luhn),
            mask_with: Some("[CARD]".to_string()),
        };
        assert!(validate_custom_entities(std::slice::from_ref(&def)).is_ok());
        let config = PiiDetectorConfig {
            // Isolate custom detection from the Tier-1 credit-card detector,
            // which would otherwise claim the same span in `merge_spans`.
            enabled_entities: Some(vec!["payment_card".to_string()]),
            custom_entities: vec![def],
            ..Default::default()
        };
        let valid = detect_tier1("Karte 4539148803436467 ok", &config);
        assert_eq!(types(&valid, "PAYMENT_CARD").len(), 1);
        assert_eq!(types(&valid, "PAYMENT_CARD")[0].source, SpanSource::Custom);
        let invalid = detect_tier1("Karte 4539148803436468 ok", &config);
        assert!(types(&invalid, "PAYMENT_CARD").is_empty());
        assert_eq!(
            config
                .custom_masks()
                .get("payment_card")
                .map(String::as_str),
            Some("[CARD]")
        );
    }

    #[test]
    fn test_placeholder_styles() {
        let masks = HashMap::new();
        let text = "test@example.com";
        let span = span_at(text, "EMAIL_ADDRESS", text, 0.9, SpanSource::Tier1);
        assert_eq!(
            redact_with_spans(
                text,
                std::slice::from_ref(&span),
                &PlaceholderStyle::Typed,
                &masks
            ),
            "[EMAIL]"
        );
        assert_eq!(
            redact_with_spans(
                text,
                std::slice::from_ref(&span),
                &PlaceholderStyle::NetAiRedacted,
                &masks
            ),
            "[REDACTED_EMAIL]"
        );
        assert_eq!(
            redact_with_spans(
                text,
                &[span],
                &PlaceholderStyle::Uniform("[X]".to_string()),
                &masks
            ),
            "[X]"
        );

        let cases: [(&str, &str); 4] = [
            ("IBAN_CODE", "[IBAN]"),
            ("PHONE_NUMBER", "[PHONE]"),
            ("IP_ADDRESS", "[IP]"),
            ("CREDIT_CARD", "[CREDIT_CARD]"),
        ];
        for (entity, expected) in cases {
            let span = PiiSpan {
                entity_type: entity.to_string(),
                start: 0,
                end: 3,
                score: 0.9,
                text: "abc".to_string(),
                source: SpanSource::Tier1,
            };
            assert_eq!(
                redact_with_spans("abc", &[span], &PlaceholderStyle::Typed, &masks),
                expected,
                "Typed {entity}"
            );
        }

        let netai_cases: [(&str, &str); 10] = [
            ("PERSON", "[REDACTED_NAME]"),
            ("EMAIL_ADDRESS", "[REDACTED_EMAIL]"),
            ("IBAN_CODE", "[REDACTED_IBAN]"),
            ("CREDIT_CARD", "[REDACTED_CARD]"),
            ("PHONE_NUMBER", "[REDACTED_PHONE]"),
            ("IP_ADDRESS", "[REDACTED_IP]"),
            ("LOCATION", "[REDACTED_LOCATION]"),
            ("URL", "[REDACTED_URL]"),
            ("CRYPTO", "[REDACTED_CRYPTO]"),
            ("SSN", "[REDACTED_SSN]"),
        ];
        for (entity, expected) in netai_cases {
            let span = PiiSpan {
                entity_type: entity.to_string(),
                start: 0,
                end: 3,
                score: 0.9,
                text: "abc".to_string(),
                source: SpanSource::Tier1,
            };
            assert_eq!(
                redact_with_spans("abc", &[span], &PlaceholderStyle::NetAiRedacted, &masks),
                expected,
                "NetAiRedacted {entity}"
            );
        }
    }

    #[test]
    fn test_custom_masks_lookup_keys() {
        let text = "test@example.com";
        // Exact key.
        let mut masks = HashMap::from([("EMAIL_ADDRESS".to_string(), "[EXACT]".to_string())]);
        let span = span_at(text, "EMAIL_ADDRESS", text, 0.9, SpanSource::Tier1);
        assert_eq!(
            redact_with_spans(
                text,
                std::slice::from_ref(&span),
                &PlaceholderStyle::Typed,
                &masks
            ),
            "[EXACT]"
        );
        // Lowercase key.
        masks = HashMap::from([("email_address".to_string(), "[LOWER]".to_string())]);
        assert_eq!(
            redact_with_spans(
                text,
                std::slice::from_ref(&span),
                &PlaceholderStyle::Typed,
                &masks
            ),
            "[LOWER]"
        );
        // Canonical key for a non-canonical entity type.
        masks = HashMap::from([("EMAIL_ADDRESS".to_string(), "[CANON]".to_string())]);
        let alias_span = span_at(text, "email", text, 0.9, SpanSource::Tier1);
        assert_eq!(
            redact_with_spans(text, &[alias_span], &PlaceholderStyle::Typed, &masks),
            "[CANON]"
        );
    }

    #[test]
    fn test_redact_utf8_and_overlapping_spans() {
        let text = "Höhe: test@example.com Straße";
        let span = span_at(
            text,
            "EMAIL_ADDRESS",
            "test@example.com",
            0.9,
            SpanSource::Tier1,
        );
        let redacted = redact_with_spans(
            text,
            &[span.clone(), span],
            &PlaceholderStyle::Typed,
            &HashMap::new(),
        );
        assert_eq!(redacted, "Höhe: [EMAIL] Straße");
    }

    #[test]
    fn test_merge_spans_tier1_and_tier2() {
        let config = PiiDetectorConfig::default();
        let text = "Name: Max Mustermann, Mail info@firma.de";
        let mut spans = detect_tier1(text, &config);
        spans.push(span_at(
            text,
            "PERSON",
            "Max Mustermann",
            0.7,
            SpanSource::Tier2Ner,
        ));
        // Lower-score duplicate of the email span must lose to the Tier-1 span.
        spans.push(span_at(
            text,
            "EMAIL_ADDRESS",
            "info@firma.de",
            0.5,
            SpanSource::Tier2Ner,
        ));
        let merged = merge_spans(
            text,
            spans,
            &config.allowlist,
            &config.require_person_context,
        );
        assert!(merged.windows(2).all(|w| w[0].start <= w[1].start));
        assert_eq!(types(&merged, "EMAIL_ADDRESS").len(), 1);
        assert_eq!(types(&merged, "EMAIL_ADDRESS")[0].source, SpanSource::Tier1);
        assert_eq!(types(&merged, "PERSON").len(), 1);
    }

    #[test]
    fn test_merge_spans_secret_priority_and_url_overlap() {
        let allowlist = AllowlistConfig::empty();
        let text = "test@example.com secret-value-here";
        let spans = vec![
            span_at(
                text,
                "EMAIL_ADDRESS",
                "test@example.com",
                0.95,
                SpanSource::Tier1,
            ),
            PiiSpan {
                entity_type: "AWS_SECRET_KEY".to_string(),
                start: 6,
                end: 22,
                score: 0.7,
                text: "example.com secret".to_string(),
                source: SpanSource::Tier1,
            },
        ];
        let merged = merge_spans(text, spans, &allowlist, &[]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].entity_type, "AWS_SECRET_KEY");

        let text = "https://example.com user@foo";
        let spans = vec![
            span_at(text, "URL", "https://example.com", 0.9, SpanSource::Tier1),
            PiiSpan {
                entity_type: "EMAIL_ADDRESS".to_string(),
                start: 8,
                end: 19,
                score: 0.9,
                text: "example.com".to_string(),
                source: SpanSource::Tier1,
            },
        ];
        let merged = merge_spans(text, spans, &allowlist, &[]);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].entity_type, "URL");
    }

    #[test]
    fn test_is_gdpr_compliant_dynamic() {
        let full: Vec<String> = GDPR_REQUIRED_ENTITIES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(is_gdpr_compliant(&full));
        let aliases = vec![
            "person".to_string(),
            "email".to_string(),
            "phone".to_string(),
            "iban".to_string(),
            "credit_card".to_string(),
            "crypto".to_string(),
            "passport".to_string(),
            "nrp".to_string(),
            "ip".to_string(),
        ];
        assert!(is_gdpr_compliant(&aliases));
        for missing in GDPR_REQUIRED_ENTITIES {
            let partial: Vec<String> = full.iter().filter(|e| *e != missing).cloned().collect();
            assert!(!is_gdpr_compliant(&partial), "missing {missing} must fail");
        }
        assert!(!is_gdpr_compliant(&[]));
    }

    #[test]
    fn test_metadata_covers_required_and_secret_entities() {
        let ids: Vec<&str> = ALL_ENTITY_METADATA
            .iter()
            .map(|(id, _, _, _, _)| *id)
            .collect();
        for required in GDPR_REQUIRED_ENTITIES {
            assert!(ids.contains(required), "metadata missing {required}");
        }
        for extra in [
            "LOCATION",
            "ORGANIZATION",
            "SSN",
            "DE_TAX_ID",
            "MAC_ADDRESS",
        ] {
            assert!(ids.contains(&extra), "metadata missing {extra}");
        }
        for secret in [
            "API_KEY_OPENAI",
            "API_KEY_ANTHROPIC",
            "AWS_ACCESS_KEY",
            "AWS_SECRET_KEY",
            "GITHUB_TOKEN",
            "JWT",
            "PRIVATE_KEY_PEM",
            "BEARER_TOKEN",
            "SECRET",
        ] {
            assert!(ids.contains(&secret), "metadata missing {secret}");
        }
        assert!(ALL_ENTITY_METADATA.len() >= 13);
        for (id, _, _, _, gdpr_required) in ALL_ENTITY_METADATA {
            assert_eq!(
                *gdpr_required,
                GDPR_REQUIRED_ENTITIES.contains(id),
                "gdpr flag mismatch for {id}"
            );
        }
    }
}

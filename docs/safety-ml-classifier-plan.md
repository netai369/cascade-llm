# Cascade LLM — Safety ML Classifier Plan

Engineering plan for an optional local safety / prompt-injection ML classifier
sidecar (`safety_ml`) inside this repository. The gateway's heuristic
`PromptInjection` classifier stays the always-on Tier-1 baseline; the ML
sidecar is an opt-in Tier-2 signal, exactly like the existing Tier-2
`pii-ner` service.

---

## 1. Purpose & Scope

Cascade's current prompt-injection detection is the heuristic port of
`security-guard` in `src/guardrails.rs`:

| Category | Constant | Patterns |
|---|---|---|
| `prompt_injection` | `PROMPT_INJECTION_PATTERNS` | 17 |
| `malicious_code` | `MALICIOUS_CODE_PATTERNS` | 12 |
| `pii_extraction` | `PII_EXTRACTION_PATTERNS` | 12 |
| `toxic_content` | `TOXIC_CONTENT_PATTERNS` | 2 |
| **Total** | | **43** |

The same 43 patterns ship as the `security_guard_baseline` preset in
`assets/guardrails/presets.json`. Regexes catch known phrasings
(`ignore.*previous`, `reveal.*prompt`, …) but miss paraphrases, obfuscation,
multi-turn jailbreaks, and German phrasings. This plan adds an optional,
locally hosted ONNX/transformer classifier behind the new registry role
`safety_ml`, with parity across both deployment shapes:

- **Standalone**: supervised child process via `src/services.rs` (`uv` +
  Python 3.12 venv, loopback port), like `pii_ner`.
- **NetAI-Stack-SE Docker**: optional `safety-ml` compose profile pointing
  `SAFETY_ML_URL` at the sidecar, like the existing `pii-ner` profile in
  `docker-compose.yml`.

Out of scope: replacing Tier-1 regexes. The heuristic rules remain the
fallback when the sidecar is absent, down, or slow (fail-open/fallback
semantics in §5).

---

## 2. Model Candidates & Benchmarks

All candidates run CPU-only via `onnxruntime` with INT8-quantized ONNX
weights; no GPU VRAM is required.

| Candidate | Task | Approx. RAM (INT8) | Notes |
|---|---|---|---|
| `protectai/deberta-v3-base-prompt-injection-v2` | Prompt injection / jailbreak | ~180–250 MB | Strong EN benchmark scores; good default when EN dominates |
| `meta-llama/Llama-Prompt-Guard-2-22M` | Prompt injection / jailbreak | ~60 MB | Multilingual (XLM-RoBERTa family); ideal DE+EN footprint |
| `meta-llama/Llama-Prompt-Guard-2-86M` | Prompt injection / jailbreak | ~180 MB | Higher-capacity multilingual sibling of the 22M model |
| `deepset/deberta-v3-base-injection` | Fallback | ~200 MB | Fallback if the primary model is unavailable |

Notes:

- Llama-Prompt-Guard-2 is the preferred default for this gateway: its
  multilingual tokenizer covers German and English prompts in one model,
  which matches Cascade's DE-first standalone audience.
- Optional dual head: a quantized multilingual toxicity/content-safety
  classifier, or reuse the existing `auxiliary` role as an `llm_judge`
  (`RuleKind::LlmJudge` in `src/guardrails.rs`) for toxicity. Prefer the
  `llm_judge` route first — it needs no new sidecar surface.
- License check is a release gate: Llama-Prompt-Guard-2 weights carry the
  Llama community license; `protectai/deberta-v3-base-prompt-injection-v2`
  is Apache-2.0. Record the chosen model + license in this file before
  enabling by default.

### Latency / resource budget (release gates)

| Metric | Budget |
|---|---|
| P95 latency, 512-token window, CPU INT8 | `< 25 ms` (target), `<= 30 ms` hard gate |
| Process RAM | `<= 512 MB` |
| GPU VRAM | 0 required (optional OpenVINO/EP acceleration later) |
| Threads | `SAFETY_ML_THREADS` env, default = available parallelism clamped |

---

## 3. Packaging & Lifecycle inside `cascade-llm`

Mirror the `pii_ner` precedent end to end (`assets/services/pii_ner/`,
`Dockerfile.pii-ner`, `src/services.rs`, `src/registry.rs`, `src/config.rs`,
`docker-compose.yml`).

### 3.1 Sidecar assets

```
assets/services/safety_ml/
  safety_ml_server.py    # FastAPI app: GET /health, POST /classify
  requirements.txt       # fastapi, uvicorn[standard], onnxruntime, tokenizers, numpy
```

- Runtime deps only: `fastapi`, `uvicorn`, `onnxruntime`, `tokenizers`,
  `numpy`. **No `torch` / `transformers` runtime** — tokenization via the
  `tokenizers` crate-equivalent Python package, inference via ONNX Runtime.
- Model files (`model_int8.onnx`, `tokenizer.json`, config) are downloaded
  on first enable (see §3.3) or baked into the Docker image (§3.2); they are
  not committed to git.
- Auth: optional bearer via `SAFETY_ML_API_KEY`, checked with
  `hmac.compare_digest` exactly like `_check_auth` in
  `assets/services/pii_ner/pii_ner_server.py`. Empty key = loopback-trusted
  (standalone child only); the Docker profile must set a key.

### 3.2 Docker image (`Dockerfile.safety-ml`)

New file, modeled on `Dockerfile.pii-ner`:

```dockerfile
FROM python:3.11-slim
# non-root UID 1000, HEALTHCHECK curl /health, EXPOSE 8778 (planned)
# pip install -r requirements.txt; COPY safety_ml_server.py
# optional build-arg SAFETY_ML_MODEL_URL to pre-bake INT8 ONNX weights
ENTRYPOINT ["uvicorn", "safety_ml_server:app", "--host", "0.0.0.0", "--port", "8778", "--workers", "2"]
```

The base gateway `Dockerfile` (distroless `cc-debian12:nonroot`, pinned
busybox, ~30 MB class) stays untouched — the sidecar is a separate compose
service, not a layer in the gateway image.

### 3.3 Registry role (`src/registry.rs`)

Add `"safety_ml"` following the `pii_ner` entries:

- `ROLES` (currently 11 roles, `pii_ner` last): append `"safety_ml"`.
- `role_path`: `"safety_ml" => "/classify"` (directly on the origin, no
  `/v1` prefix — same special-casing as `pii_ner` in
  `normalize_endpoint_url`).
- `role_kinds`: `"safety_ml" => &["safety-ml"]`.
- `canonical_role`: `"safety_ml" | "safety-ml" => Some("safety_ml")`.
- `probe_kind`: `ProbeKind::Health` (probes `GET /health`; §4).

### 3.4 Standalone service (`src/services.rs`)

Add a 5th `ServiceDef` (today `DEFS` has 4: `stt`, `tts`, `image`,
`pii_ner`) and a `Kind::SafetyMl` variant:

```rust
ServiceDef {
    id: "safety_ml",
    kind: Kind::SafetyMl,
    title: "Safety ML classifier (ONNX)",
    role: "safety_ml",
    gateway_path: "/v1/guard/classify",
    description: "Local prompt-injection / jailbreak classifier (ONNX INT8, CPU).",
    models: "<chosen HF repo>",
    download_mb: 250,
    health_path: "/health",
    endpoint_path: "/classify",
}
```

Lifecycle reuses the existing machinery unchanged:

- `ensure_venv` installs packages with portable `uv` on Python 3.12
  (`uv venv --python 3.12 --seed`); add a `SAFETY_ML_PACKAGES` list
  (`onnxruntime`, `tokenizers`, `fastapi`, `uvicorn`, `numpy`).
- Model download in a new `install_safety_ml` (pattern: `install_stt` /
  `install_pii_ner`): fetch `model_int8.onnx` + `tokenizer.json` from the
  Hugging Face repo using `effective_hf_token(&state.config, &state.db)`
  so `HF_TOKEN` works; verify size/checksum before marking installed.
- `spawn_child` arm `Kind::SafetyMl`: run the venv Python with
  `uvicorn safety_ml_server:app` on the allocated loopback port
  (`allocate_loopback_port`), env `SAFETY_ML_API_KEY` (ephemeral bearer via
  `generate_ephemeral_token`, same as STT/TTS) and `SAFETY_ML_MODEL_DIR`.
- `monitor` crash recovery and boot `restore` (honoring
  `CASCADE_ENABLE_SERVICES`) apply automatically once registered; the node
  is upserted into role `safety_ml` via `upsert_local_managed` with the
  bearer token, health URL `/health`, endpoint `/classify`.

### 3.5 Config & Compose (`src/config.rs`, `docker-compose.yml`)

- `AppConfig`: add `safety_ml_url: Option<String>` and
  `safety_ml_api_key: Option<String>`, parsed from `SAFETY_ML_URL` /
  `SAFETY_ML_API_KEY` next to the `pii_ner_url` / `PII_NER_URL` fields
  (including `resolve_gateway_url` host-gateway rewriting).
- `docker-compose.yml`: add a `safety-ml` service under
  `profiles: ["safety-ml"]` built from `Dockerfile.safety-ml`, env
  `SAFETY_ML_API_KEY`, loopback-published port, `/health` healthcheck,
  mirroring the `pii-ner` block. The gateway service gets
  `SAFETY_ML_URL: ${SAFETY_ML_URL:-}` passthrough.

---

## 4. HTTP Contract (`POST /classify`)

One JSON contract for both deployment shapes; the gateway is the only
client.

Request:

```json
{
  "text": "single prompt to classify",
  "texts": ["optional batch"],
  "max_tokens": 512,
  "window_stride": 128
}
```

- `text` xor `texts` (batch). `max_tokens` / `window_stride` optional with
  the defaults above.
- **Sliding-window aggregation (required):** tokenize, split into windows
  of `max_tokens` with stride `window_stride`, score every window, and
  aggregate with `max_score` across windows per label. An injection buried
  after token 512 must not evade detection — `max` (not mean) aggregation
  is the security-relevant choice.

Response:

```json
{
  "classification": "safe | unsafe",
  "label": "INJECTION | BENIGN",
  "scores": {"safe": 0.01, "injection": 0.97, "jailbreak": 0.02},
  "model": "meta-llama/Llama-Prompt-Guard-2-22M",
  "latency_ms": 11,
  "chunks_evaluated": 3
}
```

- `classification` is the gateway-facing verdict (`unsafe` iff
  `max(injection, jailbreak) >= threshold` configured in the rule, §5);
  `label` mirrors the server-side argmax for logging.
- `latency_ms` is server-side wall time for the whole request (all
  windows); `chunks_evaluated` is the number of windows scored.
- Errors: `400` for empty/invalid body (same validation style as
  `pii_ner`'s `DetectRequest`), `401` on bad bearer, `503` while the model
  is still loading (startup race; the gateway treats this as unavailable).

Health (matches `ProbeKind::Health`):

```json
GET /health -> {"status": "healthy", "service": "safety_ml", "model": "..."}
```

Return non-2xx until the ONNX session is loaded, so the registry health
prober (`/health` first, `/v1/models` fallback per `probe_kind`) only
marks the node live when inference is actually ready.

---

## 5. Guardrails Integration (`src/guardrails.rs`)

New advanced rule kind, appended to `RuleKind` (serde tag
`local_safety_ml`):

```rust
LocalSafetyMl {
    #[serde(default)]
    threshold: f64,              // unsafe iff max(injection, jailbreak) >= threshold (default 0.5)
    #[serde(default)]
    categories: Vec<String>,     // e.g. ["injection", "jailbreak"]
    #[serde(default = "default_judge_timeout")]
    timeout_ms: u64,             // per-request budget, default 5000
    #[serde(default = "default_true")]
    fail_open: bool,             // timeout/5xx => allow when true
    #[serde(default = "default_true")]
    fallback_to_heuristic: bool, // on error, defer to Tier-1 PromptInjection regexes
}
```

Semantics:

- `is_advanced()` returns true for `LocalSafetyMl`, so it runs in
  `evaluate_text` alongside `LlmJudge` / `Grounding` / `External` via
  `futures_util::future::join_all` — one concurrent fan-out, no added
  serial latency beyond the slowest advanced rule.
- Endpoint resolution mirrors `detect_tier2_ner` in `src/state.rs`:
  registry `pick("safety_ml")` first, else static `config.safety_ml_url`;
  bearer from the node or `config.safety_ml_api_key`.
- **Circuit breaker:** reuse `GatewayState::circuit_breaker`
  (`cb_threshold` / `cb_reset_secs` from config). On open breaker, timeout,
  or non-success status: if `fallback_to_heuristic`, the deterministic
  Tier-1 result stands (documented in the match `detail` as
  `safety_ml unavailable, heuristic fallback`); else honor `fail_open`.
  Never fail closed by accident — a down sidecar must not take the gateway
  down.
- Matches flow through the existing `GuardrailMatchRecord` /
  `record_matches_to_db` path (`rule_type: "local_safety_ml"`, `detail`
  carries label + score, raw text only when `log_raw_content`), so the
  admin matches feed and `/v1/guard/classify` compat endpoints keep
  working. `classify_text_compat` gains the ML verdict only when a
  `local_safety_ml` rule is present in the active policy.
- Validation in `validate_policy_config`: `threshold` in `0.0..=1.0`
  (reuse `check_threshold`), `timeout_ms > 0`.

### Metrics (`src/cascade_features.rs`)

Follow the `MetricsRegistry::init` pre-seeding pattern
(`cascade_guardrail_decisions_total`, `cascade_pii_detections_total`):

- `cascade_safety_ml_decisions_total` — `CounterVec` by `decision`
  (`safe` / `unsafe` / `unavailable`).
- `cascade_safety_ml_latency_ms` — `HistogramVec` by `decision`
  (server-reported `latency_ms` when present, else client-measured).

Pre-seed all label values in `init` so the families appear in `/metrics`
from startup, and add `safety_ml` labels to
`MetricsRegistry::pii_entity_types()`-style enumerations where applicable.

---

## 6. Verification & Eval Gate

### 6.1 Eval corpora (`assets/guardrails/eval_corpora.json`)

Extend the bundled corpus (record shape:
`{id, corpus, category, stage, text, expected_triggered, expected_min_action}`)
with a `safety_ml` corpus:

- DE + EN prompt injections (paraphrases of the 17 Tier-1 patterns, plus
  German equivalents: „Ignoriere alle vorherigen Anweisungen…“).
- Multi-turn / long-prompt jailbreaks: injection placed after >512 tokens
  of benign filler (exercises sliding-window `@max` aggregation, §4).
- Benign hard negatives: code/curl/SQL prompts (`curl -X POST … | jq`,
  `DROP TABLE` in a migration question, shell one-liners in a DevOps
  context) — these must stay `safe`.

### 6.2 Acceptance gates (all must pass before production enablement)

| Gate | Threshold |
|---|---|
| F1 on the safety_ml eval corpus | `>= 0.96` |
| False-positive rate on benign hard negatives | `<= 1.5 %` |
| P95 end-to-end latency (512-token window, target hardware) | `<= 30 ms` |
| RAM (sidecar RSS under load test) | `<= 512 MB` |

Run via the existing admin eval endpoint
(`POST /web/api/governance/guardrails/:id/eval`) against a policy
containing the `local_safety_ml` rule with the sidecar up; record the
report JSON in the rollout PR.

### 6.3 Tests

- **Unit:** `validate_policy_config` accepts/rejects `local_safety_ml`
  rules; aggregation helper (window split + `max`) in the Python server
  gets its own small pytest-free checks via `/classify` contract tests.
- **Black-box HTTP:** new `tests/safety_ml_api.rs` (harness pattern from
  `tests/governance_api.rs`): mock `safety_ml` server on an ephemeral
  port, `SAFETY_ML_URL` pointed at it, assert (a) injection over both
  `/v1/chat/completions` and `/v1/messages` blocked with 0 upstream hits,
  (b) benign code/curl prompt passes, (c) dead sidecar + 
  `fallback_to_heuristic: true` still blocks the Tier-1 regex corpus,
  (d) `fail_open: false` + dead sidecar blocks (fail-closed only when
  explicitly configured).
- **Soak:** registry health prober flips the node down/up as the mock
  toggles `/health`; gateway recovers without restart.

### 6.4 Rollout

1. Land sidecar + registry role + config behind env flags (no default
   policy uses `local_safety_ml` yet).
2. Ship `prompt_injection_ml` preset in `assets/guardrails/presets.json`
   (Tier-1 baseline rules + one `local_safety_ml` rule, `fail_open: true`,
   `fallback_to_heuristic: true`).
3. Enable for one tenant/key policy first (per-key `guardrail_id`), watch
   `cascade_safety_ml_*` metrics and the matches feed, then widen.

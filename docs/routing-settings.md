# Routing & Reasoning Settings Reference

The runtime knobs on the **Routing** section of the Admin Web Console (`/` or
`/web/`, and `/web/settings`) and their environment equivalents. Live values are
visible in `GET /web/api/settings` and summarized in `GET /web/api/dashboard` /
`GET /web/api/overview`.

## Route decision

A chat completion is routed top-to-bottom by `inspect_route`:

1. **Explicit request header** – `x-cascade-route` (or `x-cascade-mode`,
   `x-router-mode`, `x-route-mode`, `x-router`) overrides per-request routing
   and wins over `default_route`. Accepted values map to `inference` (`main`,
   `large`, `inference-server`), `auxiliary` (`aux`, `small`,
   `auxiliary-server`, `compression`, `summary`, `subagent`), `ocr` (`vision`,
   `document`, `doc`, `vlm`, `image` — honored only when an active `ocr` node is
   registered), and `auto` (`adaptive`, `complexity`).
2. **Default route pin** – `CASCADE_DEFAULT_ROUTE` (`routing.default_route`)
   forces `inference` or `auxiliary` for all non-header-overridden requests.
   Empty / `auto` = dynamic content detection.
3. **Body / metadata hint** – top-level `"route"` field in the JSON body
   (e.g. `{"route": "auto"}`) or `metadata.route` / `metadata.mode` /
   `metadata.target` / `metadata.routing` (e.g. `metadata: {"route": "auto"}`).
   An `auxiliary` body hint is skipped if the payload contains an image; an
   `ocr` body hint requires an active `ocr` node.
4. **Marker conditions** – compression/sub-agent system-message markers
   (`MARKER_MODE=substring|prefix`) → `auxiliary`; document/file payloads
   (`type: "file"`, `metadata.{document,ocr,parse_document,parseDocument}`, or
   system-message doc markers) → `ocr` (only when an active `ocr` node is
   registered).
5. **Hybrid & default** – when `hybrid_auto` (`CASCADE_HYBRID_AUTO=true`) is
   enabled, `default_route` is unset/`auto`, and `X-Tier: premium` is absent,
   single-turn text-only tool-free prompts within `hybrid_aux_max_chars`
   (`CASCADE_HYBRID_AUX_MAX_CHARS`, `0` disables the length limit) and with zero
   complexity keyword markers route to `auxiliary`; everything else routes to
   `main` (`inference`).

Unless explicitly pinned to `auxiliary` by a header or `default_route`, **Intent
Bypass** (`intent_routing.rs`) and **Tool-Aware Routing** (`ROUTE_TOOLS_TO_LARGE`)
promote `Auxiliary` / `Auto` decisions to `Inference` when planning/code/security
intents or declared `tools`/`functions` are present.

`"route": "auto"` (or `metadata: {"route": "auto"}`) skips the marker rules and
runs the **adaptive router** (`route_auto`).

## Adaptive router (`route: "auto"`)

* **`X-Tier: premium`** – request header that skips the small model and routes
  directly to `main`.
* **Intent detection** (`intent_routing.rs`) classifies the conversation:
  complex/planning/math → **large** (`main` pool / `LARGE_TEXT_URL`),
  simple/trivial → **small** (`auxiliary` pool / `SMALL_MLLM_URL`).
* **Session affinity** – the winning backend is cached per `session_key`; a
  cached small route is **invalidated** when the *history* carries tool calls
  (`assistant` role with `tool_calls`, or a `tool` role message), when the
  backend becomes unhealthy/circuit-open, or when a text-only `main` model
  receives images. Tools always win over a cached small target, so tool-bearing
  follow-ups hit the large model (`ROUTE_TOOLS_TO_LARGE`).
* **`ROUTE_TOOLS_TO_LARGE`** (settings select, env `ROUTE_TOOLS_TO_LARGE`)
  also routes *fresh* payloads that declare `tools` straight to the large model
  — tool *selection* needs the big context window.
* **Confidence gate** (non-streaming small path) – the small response's mean
  token logprob is compared against `CONFIDENCE_THRESHOLD` (`0.7`). Below it the
  ORIGINAL request is re-sent to the large model; the small answer is dropped
  and `x-cascade-route: auto-large` is returned.
* **Fallback marker** – the small model receives a system instruction to emit
  `<CASCADE_FALLBACK>` when it cannot do the task. In non-streaming mode the
  tag re-routes to the large model. In streaming mode the marker (and any
  below-threshold logprob chunk) is stripped mid-stream — the request is not
  re-routable once started, so intent pre-bypass is the primary mechanism.
  Streaming URL: `/v1/chat/completions` with `"stream": true` plus
  `"route": "auto"` or `"metadata": {"route": "auto"}`.
* `ROUTER_THRESHOLD` (`0.5`) is the complexity score boundary used by both
  `route_auto` and `hybrid_auto` (combined with `keyword_score <= 0.0` on the
  hybrid path).

Response headers tell you what happened:

| `x-cascade-route` | Meaning |
|---|---|
| `inference-server` | large/main (`main` pool or `LARGE_TEXT_URL`) |
| `auxiliary-server` | small/aux (`auxiliary` pool or `SMALL_MLLM_URL`) |
| `ocr-server` | dedicated OCR node (`ocr` pool or `OCR_URL`) |
| `auto-small` | adaptive router → small |
| `auto-large` | adaptive router → large (incl. confidence/fallback reroute) |
| `session-affinity` | reused cached backend |
| `rag-worker` | document extraction (`POST /v1/rag/extract`) |

## Reasoning passthrough

CoT from upstream engines arrives in `delta.reasoning_content` (streaming) or
`message.reasoning_content` (non-streaming). Cascade **never folds reasoning
into `content`** — it is forwarded in its own field so consumers that bind it
to a separate UI surface (Hermes `show_reasoning:false`, LibreChat) can ignore
it cleanly. `tool_calls`/`function_call` deltas are forwarded verbatim
(model-id rewrite skipped) so clients can call back with the exact ids.

## Routing section ↔ env map

| Console field (`Routing`) | JSON path (`GET/PUT /web/api/settings`) | Env var | Effect |
|---|---|---|---|
| Complexity threshold | `routing.router_threshold` | `ROUTER_THRESHOLD` | complexity boundary (`0.0`–`1.0`, default `0.5`) |
| Confidence threshold | `routing.confidence_threshold` | `CONFIDENCE_THRESHOLD` | small→large non-stream reroute (`0.0`–`1.0`, default `0.7`) |
| Route tools to main | `routing.route_tools_to_large` | `ROUTE_TOOLS_TO_LARGE` | tool-bearing payloads → main (default `true`) |
| Default route | `routing.default_route` | `CASCADE_DEFAULT_ROUTE` | deterministic pin (`""` auto \| `inference` \| `auxiliary`) |
| Hybrid routing | `routing.hybrid_auto` | `CASCADE_HYBRID_AUTO` | route short plain single-turn prompts to auxiliary (default `false`) |
| Simple-prompt length budget | `routing.hybrid_aux_max_chars` | `CASCADE_HYBRID_AUX_MAX_CHARS` | max chars for hybrid aux routing (`0` disables, max `100000`, default `600`) |
| Marker matching | `routing.marker_mode` | `MARKER_MODE` | `substring` or `prefix` system-prompt marker match |

All settings apply live and persist in SQLite (`settings` table in
`CASCADE_DB`); env vars provide the boot-time defaults. Upstream endpoints for
`main`, `auxiliary`, `speech`, `transcription`, etc. are managed in the
**Backends** and **Providers** sections (`PUT /web/api/settings` also accepts
partial `{"routing": {...}}` updates without wiping existing manual overrides).

## Model identity

`CASCADE_MODEL_NAME` (default `cascade-hybrid-v1`) is the unified model id
advertised on `/v1/models`, `/v1/models/:id`, `/models`, and `/model`, and
stamped into every response's `model` field and `x-model-name` header. Live
settings (`GET /web/api/settings`) and per-role active upstream models
(`GET /web/api/active-models`) expose the underlying backend configuration and
node models separately from client-facing responses.

# Cascade LLM

<p align="center">
  <img src="docs/assets/hero.png" alt="Cascade LLM — Self-Hosted Multi-Modal AI Gateway in Rust: OpenAI, Anthropic, Voice & Realtime, and Embeddings & RAG routed across Local GPUs, Cloud APIs, Vision & OCR, and Audio & Image backends." width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2021-orange?logo=rust" alt="Rust">
  <img src="https://img.shields.io/badge/License-MIT-teal" alt="MIT License">
  <img src="https://img.shields.io/badge/APIs-OpenAI%20%2B%20Anthropic-2dd4bf" alt="OpenAI and Anthropic Compatible">
  <img src="https://img.shields.io/badge/Storage-SQLite%20(Built--in)-38bdf8" alt="Built-in SQLite">
</p>

**Cascade LLM** is a self-hosted, multi-modal AI gateway written in Rust (`axum` + `tokio`). Point your OpenAI SDKs, Anthropic clients (including Claude Code), voice pipelines, and RAG agents at **one stable endpoint** — and Cascade routes, balances, health-checks, adapts, and meters every call across local inference servers (vLLM, OpenVINO Model Server, llama.cpp, Ollama, MLX) and hosted cloud providers.

It ships as a **single standalone binary** with a **built-in Admin Web Console**, **Live Topology HUD**, **MD5 `.env` authentication**, and an **embedded SQLite store** — zero external runtime dependencies required.

---

## Who is this for

- **Developers running local or hybrid AI stacks** who want one unified endpoint for chat, Anthropic Messages, vision/OCR, embeddings, reranking, TTS/STT/diarization, realtime voice, and image/video generation.
- **Teams mixing local GPUs and cloud APIs** who want runtime node pools, weighted round-robin or lowest-latency (EMA) selection, automatic health probing, circuit breakers, and zero-downtime hot swaps from a web UI.
- **Cost-conscious & privacy-first deployments** that route simple prompts to fast small models, keep complex reasoning & tool calls on strong models, support strict local-only image policies (`CASCADE_IMAGE_MODE=local`), and optionally meter per-tenant usage.
- **Platform builders** needing per-tenant fair-share concurrency limits (`429 Retry-After`) and webhook-based usage accounting.

Cascade is completely standalone out of the box and also serves as the central LLM entrypoint in [NetAI Stack SE](https://github.com/netai369).

---

## Live Topology HUD & Admin Console

Cascade includes a zero-CDN, single-page Admin Web Console served directly from the binary at **`/`** and **`/web/`** (dark & Nord light themes).

<p align="center">
  <img src="docs/assets/cascade_hud.jpg" alt="Cascade LLM Live Topology HUD showing real-time endpoint ingress, routing strategy, active backends, and interactive request flow pulses" width="100%">
</p>

- **Overview**: Atomic gateway snapshot with request counts per `/v1/*` endpoint (including idle `0` rows), request origins (`x-request-origin`), fallback reasons, and a built-in **Routing self-test**.
- **HUD Topology**: Interactive live canvas visualizing every ingress endpoint, the Cascade routing core, and downstream targets (Main LLM, Aux VLM, Embeddings/Rerank, Audio Pipeline, Doc OCR, External Providers) — with drag-and-drop nodes, zoom/pan, live traffic pulses, and an integrated **Send Ping** bar for testing chat, Anthropic Messages, TTS (plays returned WAV audio in browser), STT/diarization (via built-in `test-ping.wav`), embeddings, reranking, and model discovery.
- **Backends**: Dynamic upstream registry across all 10 roles — add nodes directly in the UI, toggle active/inactive, adjust weights, inspect latency EMA & health status, trigger immediate health probes, and refresh upstream model IDs.
- **Providers**: Create, test (live chat probe before persisting), enable/disable, edit, and rotate API keys for gateway-managed OpenAI, Anthropic, Gemini, Ollama, and custom OpenAI-compatible providers, with gateway-native `/v1/models` discovery (`POST /web/api/providers/discover`).
- **Models**: Live per-role active model view plus deduplicated `/v1/models` capability catalog.
- **External Access**: Ready-to-copy base URLs for OpenAI SDKs, Anthropic SDKs / Claude Code environment snippets, full endpoint matrix, and masked/on-demand `CASCADE_API_KEY` reveal.
- **Routing & Diagnostics**: Live-persisted routing thresholds, hybrid complexity tuning, Prometheus metric charts (`/web/metrics`), and built-in documentation viewer (`/web/docs/*`).
- **Optional Stack Extensions**: **Local Engine** (host engine telemetry/slot switching via `STACK_HEALTH_URL`) and **GPU Fleet** (on-demand cloud GPU provisioning via `GPU_PROVISIONER_URL`) appear automatically when configured and stay hidden in standalone mode.

---

## Quick Start (Standalone)

### Option A: Docker Compose (recommended)

1. **Create your `.env` configuration:**

   ```bash
   cp .env.example .env
   ```

2. **Set an admin password MD5 hash in `.env`:**

   ```bash
   # Linux
   printf '%s' 'your-strong-password' | md5sum | awk '{print $1}'

   # macOS
   md5 -q -s 'your-strong-password'
   ```

   Update `CASCADE_ADMIN_USER` and `CASCADE_ADMIN_PASSWORD_MD5` in `.env`, plus your local/cloud upstream URLs (`LARGE_TEXT_URL`, `SMALL_MLLM_URL`, etc.) or add backends through the Web UI after startup.

3. **Build and start:**

   ```bash
   docker compose up -d --build
   ```

   Open **`http://localhost:3000/web/`** and sign in with your configured admin credentials. State persists in the `cascade-data` volume (`/data/cascade.db`).

### Option B: Build & Run From Source

Requires a recent stable Rust toolchain (`rustc` / `cargo`).

```bash
cp .env.example .env
# Edit .env (set CASCADE_STANDALONE=true, CASCADE_ADMIN_PASSWORD_MD5, and upstream URLs)

cargo build --release
./target/release/cascade-llm
```

Cascade automatically loads `.env` (or the file pointed to by `CASCADE_ENV_FILE`) at startup — process environment variables always take precedence over `.env` values. When `/data` does not exist in standalone mode, SQLite defaults to `./cascade.db`.

### First API Requests

```bash
# OpenAI Chat Completions
curl http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $CASCADE_API_KEY" \
  -d '{"model":"cascade-hybrid-v1","messages":[{"role":"user","content":"Hello from Cascade!"}]}'

# Anthropic Messages API
curl http://localhost:3000/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -H "x-api-key: $CASCADE_API_KEY" \
  -d '{"model":"cascade-hybrid-v1","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'
```

*(Omit the `Authorization` / `x-api-key` header if `CASCADE_API_KEY` is unset in `.env`.)*

---

## Standalone Mode & Security

When `CASCADE_STANDALONE=true`:

1. **Zero external sidecar noise**: `GPU_PROVISIONER_URL`, `STACK_HEALTH_URL`, `BILLING_URL`, and the NetAI multimodal capability probe default to disabled unless explicitly set, eliminating startup delays and 502/503 UI errors.
2. **Self-contained Web Console**: Built-in dark and light CSS themes, inline Cascade SVG branding, and local state persistence (`./cascade.db` or `/data/cascade.db`) with zero external CDNs or reverse-proxy theme dependencies.
3. **MD5 Admin Console Login (`CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5`)**:
   - Presents a clean login overlay at `/` and `/web/`.
   - Verifies credentials using constant-time comparison against the 32-char MD5 hex hash in `.env`, rate-limits failed attempts, and issues an `HttpOnly; SameSite=Lax` session cookie (`cascade_admin_session`) valid for `CASCADE_SESSION_TTL_SECS` (default `86400`s).
   - Protects both mutating admin routes (`/web/api/upstreams/*`, `/web/api/providers*`, `/web/api/settings`, `/web/api/routing-strategy`) and console read endpoints (`/web/api/overview`, `/web/api/dashboard`, `/web/api/providers`, `/web/api/settings`, `/web/metrics`).
   - Programmatic scripts can still authenticate with `x-cascade-admin-key: <CASCADE_ADMIN_KEY>`.
4. **Optional Client API Key Enforcement (`CASCADE_API_KEY`)**:
   - When set alongside `CASCADE_STANDALONE=true`, all `/v1/*`, `/models`, `/model`, and `/extraction/v1/*` endpoints require either `Authorization: Bearer <CASCADE_API_KEY>`, `x-api-key: <CASCADE_API_KEY>`, `?api_key=<CASCADE_API_KEY>` (for WebSocket `/v1/realtime`), or an authenticated admin browser session (so console self-tests continue working seamlessly).

---

## Features

### Multi-Protocol API Compatibility
- **`POST /v1/chat/completions`** — OpenAI Chat Completions with streaming SSE normalization (rewrites upstream model IDs cleanly and preserves `reasoning_content` & `tool_calls` deltas).
- **`POST /v1/messages`** & **`POST /v1/messages/count_tokens`** — Full Anthropic Messages API translation (including tool use, system prompts, and Anthropic SSE streaming events).
- **`GET /v1/models`** & **`GET /v1/models/:id`** — Unified model discovery with capability metadata (`chat`, `streaming`, `tools`, `vision`, `thinking`, `embeddings`, `rerank`, `ocr`, `tts`, `stt`, `diarization`, `image`) plus `claude-*` discovery aliases when `anthropic-version` header is present (enabling Claude Code model selection).
- **`POST /v1/embeddings`** & **`POST /v1/rerank`** — Registry-first or pass-through proxies with model rewriting and usage metering.
- **`POST /v1/audio/speech`**, **`POST /v1/audio/transcriptions`**, **`POST /v1/audio/diarize`** — Text-to-speech, speech-to-text, and speaker diarization.
- **`GET /v1/realtime`** — OpenAI-Realtime-compatible WebSocket proxy to realtime STT backends.
- **`POST /v1/images/generations`** & **`POST /v1/video/generations`** — Image and video generation with configurable local/free fallback policy (`CASCADE_IMAGE_MODE`).
- **`POST /v1/rag/extract`** & **`POST /extraction/v1/chat/completions`** — Dedicated RAG worker pool (`rag_worker`) and knowledge extraction endpoints.

### Intelligent Routing, Multimodal Pipelines & Upstreams
- **10 Dynamic Upstream Roles** (`main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image`) — registry nodes always take priority over static environment fallbacks, with automatic URL path normalization and role-aware health probing (`/health` for LLM/OCR/RAG nodes, `/v1/models` for audio/image/vector nodes).
- **Two-Stage Vision Pre-Pass (`CASCADE_VISION_PREPASS=true`)**: When a request includes both images and tool definitions, the auxiliary multimodal model describes the image first (cached by image hash), then the main model answers with tools attached.
- **Audio Bridge**: `input_audio` parts in chat completions are automatically transcribed by the STT backend *before* routing so text-only models can respond accurately.
- **Per-Request Route Dispatch (`inspect_route`)**:
  1. Settings pin (`CASCADE_DEFAULT_ROUTE=inference|auxiliary`)
  2. Explicit header (`x-cascade-route`, `x-cascade-mode`, `x-router-mode`, `x-route-mode`, `x-router`) or body hint (`route`, `mode`, `target`, `routing`)
  3. Agent compression hook markers (`MARKER_MODE=substring|prefix` → `auxiliary`)
  4. Document/OCR attachments when an active `ocr` node is registered
  5. Hybrid complexity & short-prompt routing (`CASCADE_HYBRID_AUTO`, `ROUTER_THRESHOLD`, `CASCADE_HYBRID_AUX_MAX_CHARS`), **Intent Bypass** (planning/design/security/meta → `main`), **Tool-Aware Routing** (`ROUTE_TOOLS_TO_LARGE`), **`X-Tier: premium`**, **Session Affinity**, and **Confidence Rerouting** (`CONFIDENCE_THRESHOLD` + `<CASCADE_FALLBACK>` detection)
- **Engine Protections**: `CASCADE_MAX_OUTPUT_TOKENS` clamps oversized client `max_tokens` requests before engines reject them; client `Authorization` headers are stripped and never leaked upstream.
- **Hosted Adapters**: Native Pollinations adapter for text and image generation (`provider: "pollinations"`), plus optional per-node `model` override.

### Metering, Fairness & Observability
- **SQLite Usage Ledger**: Records every billable call (tokens, audio seconds, TTS characters, image count, latency) with attribution via `X-Billing-Tenant`, `X-Billing-User-Id`, `X-Billing-Source`, `X-Billing-Metered` headers, optional async webhook shipping (`CASCADE_USAGE_WEBHOOK_URL`), and admin summary at `GET /api/v1/admin/usage`.
- **Per-Tenant Fair-Share Gate**: Optional per-tenant concurrency limits (`CASCADE_TENANT_MAX_CONCURRENCY`, `CASCADE_TENANT_CONCURRENCY_BY_PLAN`) with bounded queue wait and `429 Too Many Requests` + `Retry-After`.
- **Health & Prometheus Metrics**: `GET /health` and `GET /web/metrics` (plus `/metrics`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        OAI[OpenAI SDK / Web UI]
        ANT[Anthropic SDK / Claude Code]
        RT[Voice & Realtime WS]
        AG[RAG & Agents]
    end

    subgraph Cascade["Cascade LLM Gateway (Single Rust Binary)"]
        AUTH[Standalone Auth<br/>MD5 Session · API Key]
        API[Axum HTTP / WS API]
        BRIDGE[Vision Pre-Pass<br/>& Audio Bridge]
        FS[Fair-Share Gate]
        RTR[Hybrid Router<br/>Role Dispatch]
        REG[Upstream Registry<br/>+ Health Prober]
        MTR[Usage Meter]
        DB[(SQLite)]
        AUTH --> API --> FS --> BRIDGE --> RTR --> REG
        API --> MTR --> DB
    end

    subgraph Upstreams
        LOC[Local Engines<br/>vLLM · OVMS · llama.cpp · Ollama]
        HOST[Hosted APIs<br/>OpenAI · Anthropic · OpenRouter]
        MEDIA[Audio, Images, Embeddings, Rerank]
        OCR[OCR & RAG Workers]
    end

    OAI --> AUTH
    ANT --> AUTH
    RT --> AUTH
    AG --> AUTH
    REG --> LOC
    REG --> HOST
    REG --> MEDIA
    REG --> OCR
    MTR -. optional webhook .-> BILL[(External Billing)]
```

---

## API Overview

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (SSE streaming supported) |
| `POST` | `/v1/messages` | Anthropic Messages API (SSE streaming supported) |
| `POST` | `/v1/messages/count_tokens` | Anthropic approximate token counter |
| `GET` | `/v1/models`, `/v1/models/:id` | Model & capability discovery (OpenAI + Anthropic aliases) |
| `POST` | `/v1/embeddings` | Embeddings proxy |
| `POST` | `/v1/rerank` | Cross-encoder rerank proxy |
| `POST` | `/v1/audio/speech` | Text-to-speech (TTS) |
| `POST` | `/v1/audio/transcriptions` | Speech-to-text (STT) |
| `POST` | `/v1/audio/diarize` | Speaker diarization |
| `GET` (WS) | `/v1/realtime` | Realtime STT WebSocket proxy |
| `POST` | `/v1/images/generations` | Image generation |
| `POST` | `/v1/video/generations` | Video generation |
| `POST` | `/v1/rag/extract` | Document extraction (`rag_worker` pool) |
| `POST` | `/extraction/v1/chat/completions` | Knowledge extraction completion pool |
| `GET` | `/health` | Gateway & upstream health status |
| `GET` | `/`, `/web/`, `/web/settings` | Admin Web Console & Live Topology HUD |
| `GET` | `/web/api/auth/status` | Console auth & standalone state |
| `POST` | `/web/api/auth/login`, `/logout` | MD5 password / admin-key session login & logout |
| `PUT` / `DELETE` | `/web/api/upstreams/{role}` | Register or remove upstream nodes (admin) |
| `GET` | `/api/v1/admin/upstreams` | Pool telemetry, latency EMA & role catalog (admin) |
| `POST` | `/api/v1/admin/upstreams/probe` | Trigger immediate health sweep (admin) |
| `POST` | `/api/v1/admin/upstreams/refresh-models` | Refresh `/v1/models` labels across nodes (admin) |
| `POST` | `/api/v1/inference-nodes/{id}/activate` · `/deactivate` | Toggle node pool membership (admin) |
| `GET` / `POST` / `PUT` / `DELETE` | `/web/api/providers`, `/web/api/providers/discover` | Manage & discover gateway providers (admin for writes/discover) |
| `GET` / `PUT` | `/web/api/settings`, `/web/api/routing-strategy` | Live routing settings & selection strategy |
| `GET` | `/api/v1/admin/usage` | Usage metering summary (admin) |
| `GET` | `/web/metrics`, `/metrics` | Prometheus metrics |

Further API references: [`docs/dynamic-upstreams.md`](docs/dynamic-upstreams.md), [`docs/anthropic-api.md`](docs/anthropic-api.md), [`docs/routing-settings.md`](docs/routing-settings.md).

---

## Configuration Reference

### Standalone & Authentication

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_ENV_FILE` | `.env` | Path to optional `.env` file loaded at boot (process env wins) |
| `CASCADE_STANDALONE` | `false` | Disables NetAI-Stack sidecar defaults, enables standalone UI theme & auth guards |
| `CASCADE_HOST` | `0.0.0.0` | Bind address |
| `CASCADE_PORT` (or `PORT`) | `3000` | Listen port |
| `CASCADE_ADMIN_USER` | `admin` | Username for MD5 login |
| `CASCADE_ADMIN_PASSWORD_MD5` | unset | 32-char lowercase/uppercase MD5 hex digest for console login |
| `CASCADE_SESSION_TTL_SECS` | `86400` | Admin session cookie lifetime (clamped `60`–`2592000`) |
| `CASCADE_ADMIN_KEY` | unset | Header secret (`x-cascade-admin-key`) for programmatic admin API calls |
| `CASCADE_API_KEY` | unset | Optional client bearer / `x-api-key` secret (enforced on `/v1/*` when `CASCADE_STANDALONE=true`) |
| `CASCADE_PUBLIC_URL` | unset | Canonical external URL displayed in External Access |
| `CASCADE_CONFIG_FILE` | unset | Optional declarative `cascade_config.yaml` seeding upstreams & settings |

### Static Fallbacks & Model Identity

| Variable | Default | Purpose |
|---|---|---|
| `LARGE_TEXT_URL` | `http://inference-server:8080/v1/chat/completions` | Main chat fallback |
| `LARGE_MLLM_URL` | `http://inference-server:8080/v1/chat/completions` | Main multimodal fallback |
| `SMALL_MLLM_URL` | `http://auxiliary-server:8080/v1/chat/completions` | Auxiliary fallback |
| `OCR_URL` | `http://ocr-server:8082/v1/chat/completions` | OCR fallback |
| `EMBEDDINGS_URL` / `RERANK_URL` | `http://embeddings:8801` | Embeddings & rerank fallbacks (with optional `EMBEDDINGS_API_KEY` / `RERANK_API_KEY`) |
| `TTS_URL` / `STT_URL` | `http://speech-tts:8800/v1/audio` · `http://speech-stt:5092/v1/audio` | Audio fallbacks (with optional `POCKET_API_KEY` / `STT_API_KEY`) |
| `STT_REALTIME_URL` | `ws://speech-stt:5093/v1/realtime` | Realtime STT WebSocket upstream |
| `IMAGE_GENERATION_URL` / `VIDEO_GENERATION_URL` | `http://localhost:8080/v1/...` | Media generation fallbacks |
| `LLAMA_API_KEY` | unset | Bearer token for static local upstreams |
| `CASCADE_MODEL_NAME` | `cascade-hybrid-v1` | Unified model ID advertised on `/v1/models` |
| `MAIN_MODEL_NAME` / `SMALL_MODEL_NAME` / `OCR_MODEL_NAME` | see `src/config.rs` | Per-role fallback model labels |

### Routing, Vision, Media & Limits

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_ROUTING_STRATEGY` | `round_robin` | `round_robin` (weighted) or `least_latency` (EMA) |
| `CASCADE_DEFAULT_ROUTE` | unset | Pin all chat calls to `inference` or `auxiliary` |
| `CASCADE_HYBRID_AUTO` | `false` | Route short plain prompts to `auxiliary` automatically |
| `CASCADE_HYBRID_AUX_MAX_CHARS` | `600` | Max user message length for simple-prompt routing (`0` disables) |
| `ROUTER_THRESHOLD` | `0.5` | Complexity score threshold on the `auto` path |
| `CONFIDENCE_THRESHOLD` | `0.7` | Logprob confidence threshold before rerouting to `main` |
| `ROUTE_TOOLS_TO_LARGE` | `true` | Force tool-carrying requests to `main` |
| `LARGE_MODEL_MULTIMODAL` | auto (`true` in standalone) | Whether `main` natively accepts images |
| `CASCADE_VISION_PREPASS` | `true` | Two-stage vision pre-pass when images + tools are present |
| `CASCADE_MAX_OUTPUT_TOKENS` | unset | Hard clamp ceiling for `max_tokens` |
| `CASCADE_MAIN_CAPABILITIES` / `CASCADE_AUX_CAPABILITIES` | `chat,streaming,tools,vision` / `chat,streaming` | Capability flags on `/v1/models` |
| `CASCADE_MODEL_CAPABILITIES` / `CASCADE_MODELS_DENY` | unset | Per-model JSON capability overrides & discovery deny list |
| `CASCADE_IMAGE_MODE` | `local_free` | `local` (strict on-prem), `local_free`, or `free` |
| `POLLINATIONS_TOKEN` / `POLLINATIONS_IMAGE_URL` | unset | Optional Pollinations auth token & endpoint |
| `HEALTH_CHECK_INTERVAL_SECS` / `_TIMEOUT_SECS` / `_FAILURE_THRESHOLD` | `30` / `5` / `2` | Background health prober cadence |
| `CASCADE_DB` | `/data/cascade.db` (`./cascade.db` standalone if no `/data`) | SQLite database path |
| `CASCADE_USAGE_ENABLED` / `_RETENTION_DAYS` | `true` / `30` | SQLite usage ledger & retention |
| `CASCADE_USAGE_WEBHOOK_URL` / `_KEY` | unset | Async billing webhook shipping |
| `CASCADE_TENANT_MAX_CONCURRENCY` / `_BY_PLAN` / `_QUEUE_WAIT_SECS` | `0` (off) / unset / `30` | Per-tenant fair-share concurrency gate |

### Optional NetAI Stack Integrations

*(Disabled automatically when `CASCADE_STANDALONE=true` unless explicitly set.)*

| Variable | Purpose |
|---|---|
| `GPU_PROVISIONER_URL` / `GPU_PROVISIONER_ADMIN_KEY` | GPU Fleet passthrough (`/web/api/provisioner/*`) |
| `STACK_HEALTH_URL` / `KNOWLEDGE_PROXY_SECRET` | Local Engine telemetry & model slot switching (`/web/api/host-engine/*`) |
| `BILLING_URL` | External user-scoped `nbk_…` API key CRUD |

---

## Development & Testing

```bash
cargo build                        # debug build
cargo test                         # unit + integration tests (no live LLM required)
cargo clippy --all-targets         # lints
cargo fmt --check                  # formatting
```

---

## License

Cascade LLM is released under the MIT License. See [`LICENSE`](LICENSE).

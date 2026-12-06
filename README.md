# Cascade LLM

<p align="center">
  <img src="docs/assets/hero.png" alt="Cascade LLM — Self-Hosted Multi-Modal AI Gateway in Rust: OpenAI, Anthropic, Voice & Realtime, and Embeddings & RAG routed across Local GPUs, Cloud APIs, Vision & OCR, and Audio & Image backends." width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2021-orange?logo=rust" alt="Rust">
  <img src="https://img.shields.io/badge/License-MIT-teal" alt="MIT License">
  <img src="https://img.shields.io/badge/APIs-OpenAI%20%2B%20Anthropic-2dd4bf" alt="OpenAI and Anthropic Compatible">
  <img src="https://img.shields.io/badge/Storage-SQLite%20(Built--in)-38bdf8" alt="Built-in SQLite">
  <img src="https://img.shields.io/badge/Studio-Chat%20%C2%B7%20Image%20%C2%B7%20Voice-8b5cf6" alt="Built-in Studio">
  <img src="https://img.shields.io/badge/Notebooks-Kaggle%20%2B%20Colab-20beff" alt="Kaggle and Colab notebook backends">
</p>

**One Rust binary. Your entire AI stack.** Cascade LLM is a self-hosted, multi-modal AI gateway that is also a complete standalone AI workstation. Point your OpenAI SDKs, Anthropic clients (including Claude Code), voice pipelines, and RAG agents at **one stable endpoint** — then let Cascade route, balance, health-check, adapt, and meter every call across local GPUs and hosted providers.

Out of the box, Cascade gives you:

- **Zero-config local chat** — detects your hardware, installs a matching `llama.cpp` build, and searches/downloads GGUF models from Hugging Face. Pick a model, press start, chat.
- **A built-in Studio** — **Chat**, **Image**, **Transcribe**, and **Speech** views in the same binary, talking to the exact same `/v1/*` endpoints your apps use.
- **One-click voice & image** — Whisper large-v3-turbo **German** STT, Supertonic 3 TTS (de/en/fr/it), and POCKET Z-Image Turbo — installed, supervised, and routed for you.
- **Free GPU when you need it** — turn **Kaggle** and **Google Colab** notebooks into routable backends through **MCP**, with automatic hosting, role assignment, a free-hours quota watcher, and auto-stop before you run out.
- **Production plumbing included** — weighted round-robin or least-latency routing, health probes, circuit breakers, hot swaps, SSE normalization, SQLite usage metering, fair-share limits, and Prometheus metrics.

It all ships as a **single standalone binary** with a **built-in Admin Web Console**, **Live Topology HUD**, **MD5 `.env` authentication**, and an **embedded SQLite store** — zero external runtime dependencies required.

<p align="center">
  <a href="#one-line-quick-start"><strong>One-line install</strong></a> ·
  <a href="#quick-start-standalone"><strong>Quick start</strong></a> ·
  <a href="#one-stop-local-ai-no-docker-no-cloud"><strong>Local AI in one click</strong></a> ·
  <a href="#free-gpu-notebooks-kaggle--colab-mcp"><strong>Free GPU notebooks</strong></a> ·
  <a href="docs/notebooks-mcp.md"><strong>Notebook MCP docs</strong></a> ·
  <a href="#api-overview"><strong>API</strong></a>
</p>

---

## One-Line Quick Start

Install Cascade LLM — **gateway + Studio + Local Engine + Services + Notebooks** — with a single command, then open **<http://localhost:3000>**. No Docker, no manual `.env` editing.

### Linux, macOS & WSL2

```bash
curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh | bash
```

When piping the script, pass options after `bash -s --`:

```bash
curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh \
  | bash -s -- --dir ~/cascade-llm --port 3000
```

| Option | What it does |
|---|---|
| `--dir <path>` | Install directory (default: `./cascade-llm`) |
| `--port <port>` | Gateway and console port (default: `3000`) |
| `--from-source` | Build the Rust binary locally (requires a Rust toolchain) instead of using a prebuilt release |
| `--no-start` | Set everything up but do not start the stack (run `./start.sh` later) |

### Windows (PowerShell)

```powershell
irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex
```

To install inside **WSL2** instead of natively on Windows, pass the `-Wsl` switch:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1))) -Wsl
```

### What the installer sets up

- **`.env` with randomly generated keys** — admin key/API key and standalone defaults, so the gateway is secured on first boot with nothing to edit by hand.
- **`start.sh` / `stop.sh`** — start and stop the gateway and its managed local services without remembering command flags.
- **A ready console at <http://localhost:3000>** — **Studio** (Chat, Image, Transcribe, Speech), **Local Engine** (hardware detection, `llama.cpp` and GGUF model management, slot switching), **Services** (Whisper STT, Supertonic TTS, Z-Image), and **Notebooks** (Kaggle / Colab MCP free-GPU backends).

Going further — Docker Compose, building from source, and the full configuration reference — is covered in [Quick Start (Standalone)](#quick-start-standalone) below.

---

## Who is this for

- **Developers running local or hybrid AI stacks** who want one unified endpoint for chat, Anthropic Messages, vision/OCR, embeddings, reranking, TTS/STT/diarization, realtime voice, and image/video generation.
- **Teams mixing local GPUs and cloud APIs** who want runtime node pools, weighted round-robin or lowest-latency (EMA) selection, automatic health probing, circuit breakers, and zero-downtime hot swaps from a web UI.
- **Cost-conscious & privacy-first deployments** that route simple prompts to fast small models, keep complex reasoning & tool calls on strong models, support strict local-only image policies (`CASCADE_IMAGE_MODE=local`), and optionally meter per-tenant usage.
- **Hobbyists, students & researchers** who want a capable private setup without buying a GPU — run small models locally and burst to free Kaggle or Colab GPU notebooks through the built-in MCP notebook manager.
- **Platform builders** needing per-tenant fair-share concurrency limits (`429 Retry-After`) and webhook-based usage accounting.

Cascade is completely standalone out of the box and also serves as the central LLM entrypoint in [NetAI Stack SE](https://github.com/netai369).

---

## Live Topology HUD & Admin Console

Cascade includes a zero-CDN, single-page Admin Web Console served directly from the binary at **`/`** and **`/web/`** (dark & Nord light themes), with a full **Studio** for end users.

<p align="center">
  <img src="docs/assets/cascade_hud.jpg" alt="Cascade LLM Live Topology HUD showing real-time endpoint ingress, routing strategy, active backends, and interactive request flow pulses" width="100%">
</p>

- **Studio**: Four production-ready views over the same gateway API — **Chat** (streaming responses, saved sessions, model/route selection), **Image** (prompt, size, seed, gallery), **Transcribe** (upload or microphone, Whisper German STT), and **Speech** (Supertonic TTS, voice/language pickers, in-browser WAV playback). What you try in Studio is exactly what your SDK gets.
- **Overview**: Atomic gateway snapshot with request counts per `/v1/*` endpoint (including idle `0` rows), request origins (`x-request-origin`), fallback reasons, and a built-in **Routing self-test**.
- **HUD Topology**: Interactive live canvas visualizing every ingress endpoint, the Cascade routing core, and downstream targets (Main LLM, Aux VLM, Embeddings/Rerank, Audio Pipeline, Doc OCR, External Providers) — with drag-and-drop nodes, zoom/pan, live traffic pulses, and an integrated **Send Ping** bar for testing chat, Anthropic Messages, TTS (plays returned WAV audio in browser), STT/diarization (via built-in `test-ping.wav`), embeddings, reranking, and model discovery.
- **Backends**: Dynamic upstream registry across all 10 roles — add nodes directly in the UI, toggle active/inactive, adjust weights, inspect latency EMA & health status, trigger immediate health probes, and refresh upstream model IDs.
- **Providers**: Create, test (`POST /web/api/providers/:id/test`), enable/disable, edit (`PUT /web/api/providers/:id`), delete (`DELETE /web/api/providers/:id`), and rotate API keys for gateway-managed OpenAI, Anthropic, Gemini, Ollama, and custom OpenAI-compatible providers, with gateway-native model discovery (`POST /web/api/providers/discover`).
- **Models**: Live per-role active model view (`/web/api/active-models`) plus deduplicated `/v1/models` capability catalog.
- **External access**: Ready-to-copy base URLs for OpenAI SDKs, Anthropic SDKs / Claude Code environment snippets, full endpoint matrix, and masked/on-demand `CASCADE_API_KEY` reveal.
- **Routing**: Live-persisted complexity/confidence thresholds, default route pin, hybrid routing toggle & length budget, and marker matching (`PUT /web/api/settings`), plus links to the built-in reference docs (`/web/docs/*`).
- **Diagnostics**: Extraction backend pool (`/extraction/v1`), parsed Prometheus metric charts (`/web/metrics`), and raw endpoint links.
- **Optional Stack Extensions** *(sections 9–10 of the 10-section console)*: **Local engine** (host engine telemetry/slot switching via `STACK_HEALTH_URL`) and **GPU fleet** (on-demand cloud GPU provisioning via `GPU_PROVISIONER_URL`) appear automatically when configured and stay hidden in standalone mode.

---

## One-Stop Local AI (no Docker, no cloud)

Run the binary, open the console (**Local engine** tab), and you have a working local AI stack. No compose file, no Python setup, no manual model plumbing.

- **Chat in minutes, not weekends.** Cascade detects NVIDIA / AMD / Intel / Apple hardware, selects and manages a compatible `llama.cpp` build, and lets you pick a `.gguf` from disk or **search Hugging Face directly in the UI**. It downloads the quant, launches `llama-server`, health-checks it, and registers it as the `main` role — so `POST /v1/chat/completions` just works.
- **Voice and image with one toggle each.** The console installs and supervises optional local services, then routes them through the normal `/v1/audio/*` and `/v1/images/generations` endpoints.

| Switch | Endpoint | What runs | Footprint |
|---|---|---|---|
| **Chat models** | `/v1/chat/completions` | `llama.cpp` launched from the model picker or Hugging Face GGUF search (NVIDIA/AMD/Intel/Apple) | your GGUFs |
| **Speech-to-text** | `/v1/audio/transcriptions` | Whisper large-v3-turbo **German** on Sherpa-ONNX (CPU, int8) | ~1.1 GB |
| **Text-to-speech** | `/v1/audio/speech` | Supertonic 3 on Sherpa-ONNX (de/en/fr/it, streaming) | ~350 MB |
| **Image generation** | `/v1/images/generations` | [POCKET Z-Image Turbo](https://huggingface.co/FINAL-Bench/POCKET-Zimage-CPU) via stable-diffusion.cpp (CPU only) | ~6.4 GB, ~6.5 GB RAM |

Services are off until you enable them (state survives restarts). Headless: `CASCADE_ENABLE_SERVICES=stt,tts,image` (or `all`) seeds the first boot; or `POST /web/api/services/{stt|tts|image}/enable|disable` with `x-cascade-admin-key`. Python services use a private `uv`-managed Python 3.12 inside `CASCADE_LOCAL_DATA_DIR`; nothing touches system Python.

**Try the Studio.** Open `/web/` and use **Chat**, **Image**, **Transcribe**, or **Speech** without writing a client. The Studio is not a mock: it calls the same OpenAI-compatible routes your applications call, including streaming SSE, multipart audio upload, and base64 image responses.

Verify a running install end-to-end (TTS → STT round trip, chat on every route, image):

```bash
scripts/smoke.sh http://127.0.0.1:3000 --key "$CASCADE_ADMIN_KEY" --all
```

## Free GPU Notebooks (Kaggle / Colab MCP)

Need more GPU than your laptop has? Cascade can borrow free GPU hours from **Kaggle** and **Google Colab** and turn each notebook into a first-class backend — without manually copying tunnel URLs into config files.

- **Kaggle MCP & Colab MCP** — Cascade runs configurable MCP servers as provider adapters. It launches a notebook, waits for the inference server inside it, and registers the resulting endpoint into the upstream registry.
- **Automatic notebook hosting** — template → launch → bootstrap → tunnel → health check → registry node → heartbeat. Stopping the notebook removes the node again; crashed notebooks are detected and optionally restarted.
- **Role assignment** — route a notebook to `main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, or `image`. Pool several free notebooks behind one role and let Cascade balance across them.
- **Free-hours quota watcher** — tracks used and reserved GPU hours per provider/account, warns as you approach the free-tier limit, blocks new launches at the soft limit, and **auto-stops running notebooks** before the hard limit so you never wake up to a locked account.
- **No secrets in the browser** — MCP commands and provider credentials stay server-side and are masked on every read endpoint.

```bash
# Launch a Kaggle notebook as the main chat backend.
curl -X POST http://localhost:3000/web/api/notebooks \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"provider":"kaggle","role":"main","template":"llama-cpp","gpu":"T4x2","auto_stop":true}'
```

Full lifecycle, MCP configuration, quota policies, and the complete `/web/api/notebooks*` API: [`docs/notebooks-mcp.md`](docs/notebooks-mcp.md).

> If Cascade saves you a docker-compose afternoon — or a GPU bill — a ⭐ on GitHub helps other people find it.

## Quick Start (Standalone)

### Option A: Docker Compose (recommended)

1. **Create your `.env` configuration:**

   ```bash
   cp .env.example .env
   ```

2. **Uncomment and set an admin password MD5 hash in `.env`:**

   `.env.example` leaves `CASCADE_ADMIN_USER` and `CASCADE_ADMIN_PASSWORD_MD5` commented out by default so admin routes fail closed until configured. Generate an MD5 hex digest and uncomment both lines (or set `CASCADE_ADMIN_KEY`):

   ```bash
   # Linux
   printf '%s' 'your-strong-password' | md5sum | awk '{print $1}'

   # macOS
   md5 -q -s 'your-strong-password'
   ```

   Update `CASCADE_ADMIN_USER` and `CASCADE_ADMIN_PASSWORD_MD5` in `.env`, plus your local/cloud upstream URLs (`LARGE_TEXT_URL`, `SMALL_MLLM_URL`, etc.) or add backends through the Web UI after startup. In Docker Compose, `CASCADE_HOST_GATEWAY=true` is enabled automatically so `localhost` / `127.0.0.1` upstream URLs resolve to `host.docker.internal`.

3. **Build and start:**

   ```bash
   docker compose up -d --build
   ```

   The container listens on port `3000` internally; set `CASCADE_PORT` in `.env` to remap the published host port (`${CASCADE_PORT:-3000}:3000`). Open **`http://localhost:3000/web/`** (or your configured host port) and sign in with your admin credentials. State persists in the `cascade-data` volume (`/data/cascade.db`).

### Option B: Build & Run From Source

Requires a recent stable Rust toolchain (`rustc` / `cargo`).

```bash
cp .env.example .env
# Edit .env (uncomment CASCADE_ADMIN_USER / CASCADE_ADMIN_PASSWORD_MD5 and set upstream URLs)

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

*(Omit `Authorization` / `x-api-key` if `CASCADE_API_KEY` is unset in `.env`. When `CASCADE_API_KEY` is set in standalone mode, both headers are accepted and validated against it.)*

---

## Standalone Mode & Security

When `CASCADE_STANDALONE=true`:

1. **Zero external sidecar noise**: `GPU_PROVISIONER_URL`, `STACK_HEALTH_URL`, `BILLING_URL`, and the NetAI multimodal capability probe default to disabled unless explicitly set, eliminating startup delays and 502/503 UI errors.
2. **Self-contained Web Console**: Built-in dark and light CSS themes, inline Cascade SVG branding, and local state persistence (`./cascade.db` or `/data/cascade.db`) with zero external CDNs or reverse-proxy theme dependencies.
3. **MD5 Admin Console Login (`CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5`)**:
   - Presents a clean login overlay at `/`, `/web`, and `/web/`.
   - Verifies credentials using constant-time comparison against the 32-char MD5 hex hash in `.env`, rate-limits failed attempts per client IP, and issues an `HttpOnly; SameSite=Lax` session cookie (`cascade_admin_session`) valid for `CASCADE_SESSION_TTL_SECS` (default `86400`s).
   - Protects both mutating admin routes (`/web/api/upstreams/*`, `/web/api/providers*`, `/web/api/settings`, `/web/api/routing-strategy`) and console read endpoints (`/web/api/overview`, `/web/api/dashboard`, `/web/api/providers`, `/web/api/settings`, `/web/metrics`), with same-origin CSRF checks on cookie-authenticated mutations.
   - Programmatic scripts can authenticate with `x-cascade-admin-key: <CASCADE_ADMIN_KEY>`. Mutating admin endpoints fail closed (`403`) until `CASCADE_ADMIN_PASSWORD_MD5` or `CASCADE_ADMIN_KEY` is configured.
4. **Optional Client API Key Enforcement (`CASCADE_API_KEY`)**:
   - When set alongside `CASCADE_STANDALONE=true`, `/v1/*`, `/models`, `/model`, `/extraction/v1/*`, and `/web/extraction/v1/*` require `Authorization: Bearer <CASCADE_API_KEY>`, `x-api-key: <CASCADE_API_KEY>`, `?api_key=<CASCADE_API_KEY>` (restricted to WebSocket `/v1/realtime`), or an authenticated admin browser session (so console self-tests continue working seamlessly).
   - Client-supplied `X-Billing-*` and `X-Knowledge-User-Tenant` headers are stripped in standalone mode so callers cannot spoof billing tenants or plans.

---

## Features

### Multi-Protocol API Compatibility
- **`POST /v1/chat/completions`** — OpenAI Chat Completions with streaming SSE normalization (rewrites upstream model IDs cleanly and preserves `reasoning_content` & `tool_calls` deltas).
- **`POST /v1/messages`** & **`POST /v1/messages/count_tokens`** — Anthropic Messages API translation (including `system`, `text`, `image`, `document`, `tool_use`, `tool_result`, Anthropic SSE streaming events, and `*-aux` / `*-main` alias routing). Upstream `reasoning_content` / `reasoning` is translated into Anthropic `thinking` blocks / `thinking_delta` events without a cryptographic `signature` field, and inbound `thinking` blocks in multi-turn history are skipped. See [`docs/anthropic-api.md`](docs/anthropic-api.md).
- **`GET /v1/models`** & **`GET /v1/models/:id`** — Unified model discovery with capability metadata (`chat`, `streaming`, `tools`, `vision`, `thinking`, `embeddings`, `rerank`, `ocr`, `tts`, `stt`, `diarization`, `image`) plus `claude-*` discovery aliases when `anthropic-version` header is present (enabling Claude Code model selection).
- **`POST /v1/embeddings`** & **`POST /v1/rerank`** — Registry-first or pass-through proxies with model rewriting and usage metering.
- **`POST /v1/audio/speech`**, **`POST /v1/audio/transcriptions`**, **`POST /v1/audio/diarize`** — Text-to-speech, speech-to-text, and speaker diarization.
- **`GET /v1/realtime`** — OpenAI-Realtime-compatible WebSocket proxy to realtime STT backends.
- **`POST /v1/images/generations`** & **`POST /v1/video/generations`** — Image and video generation with configurable local/free fallback policy (`CASCADE_IMAGE_MODE`).
- **`POST /v1/rag/extract`** & **`POST /extraction/v1/chat/completions`** — Dedicated RAG worker pool (`rag_worker`) and knowledge extraction endpoints.

### Free GPU Notebook Backends (MCP)
- **Kaggle & Colab adapters** — launch free GPU notebooks through configurable MCP servers, bootstrap an OpenAI-compatible inference server, discover its tunnel URL, and register it as a normal upstream node.
- **Automatic hosting** — lifecycle states, bootstrap sentinels, heartbeat, health probes, restart-on-failure, drain-before-stop, and boot-time reconciliation after a gateway restart.
- **Role assignment** — place a notebook in any of the 10 roles and pool multiple notebooks behind one role with weighted or least-latency selection.
- **Quota watcher** — track used/reserved GPU hours per provider account, project burn rate, warn at 80%, block launches at 90%, and auto-stop at 95% (all configurable). See [`docs/notebooks-mcp.md`](docs/notebooks-mcp.md).

### Intelligent Routing, Multimodal Pipelines & Upstreams
- **10 Dynamic Upstream Roles** (`main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image`) — registry nodes always take priority over static environment fallbacks, with automatic URL path normalization and role-aware health probing (`/health` for LLM/OCR/RAG nodes, `/v1/models` for audio/image/vector nodes).
- **Two-Stage Vision Pre-Pass (`CASCADE_VISION_PREPASS=true`)**: When `LARGE_MODEL_MULTIMODAL=false` and a request includes both images and tool definitions, the auxiliary multimodal model describes the image first (cached by image hash), then the main model answers with tools attached.
- **Audio Bridge**: `input_audio` parts in chat completions are automatically transcribed by the STT backend *before* routing so text-only models can respond accurately.
- **Per-Request Route Dispatch (`inspect_route`)**:
  1. Explicit header (`x-cascade-route`, `x-cascade-mode`, `x-router-mode`, `x-route-mode`, `x-router`)
  2. Settings pin (`CASCADE_DEFAULT_ROUTE=inference|auxiliary`)
  3. Body hint (`route` or `metadata.{route,mode,target,routing}`)
  4. Agent compression hook markers (`MARKER_MODE=substring|prefix` → `auxiliary`)
  5. Document/OCR attachments when an active `ocr` node is registered
  6. Hybrid complexity & short-prompt routing (`CASCADE_HYBRID_AUTO`, `ROUTER_THRESHOLD`, `CASCADE_HYBRID_AUX_MAX_CHARS`), **Intent Bypass** (planning/design/security/meta → `main`), **Tool-Aware Routing** (`ROUTE_TOOLS_TO_LARGE`), **`X-Tier: premium`**, **Session Affinity**, and **Confidence Rerouting** (`CONFIDENCE_THRESHOLD` + `<CASCADE_FALLBACK>` detection)
- **Engine Protections**: `CASCADE_MAX_OUTPUT_TOKENS` clamps oversized client `max_tokens` requests before engines reject them; client `Authorization`, `Cookie`, `x-api-key`, and `x-cascade-admin-key` headers are stripped and never leaked upstream.
- **Hosted Adapters**: Native Pollinations adapter for text and image generation (`provider: "pollinations"`), plus optional per-node `model` override.

### Metering, Fairness & Observability
- **SQLite Usage Ledger**: Records every billable call (tokens, audio seconds, TTS characters, image count, latency) with attribution via `X-Billing-Tenant`, `X-Billing-User-Id`, `X-Billing-Source`, `X-Billing-Metered` headers (when trusted), optional async webhook shipping (`CASCADE_USAGE_WEBHOOK_URL`), and admin summary at `GET /api/v1/admin/usage`.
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
| `GET` | `/v1/models`, `/v1/models/:id`, `/models`, `/model` | Model & capability discovery (OpenAI + Anthropic aliases) |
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
| `GET` | `/`, `/web`, `/web/`, `/web/settings` | Admin Web Console & Live Topology HUD |
| `GET` | `/web/api/auth/status` | Console auth & standalone state |
| `POST` | `/web/api/auth/login`, `/web/api/auth/logout` | MD5 password / admin-key session login & logout |
| `PUT` / `DELETE` | `/web/api/upstreams/{role}` | Register or remove upstream nodes (admin) |
| `GET` | `/api/v1/admin/upstreams` | Pool telemetry, latency EMA & role catalog (admin) |
| `POST` | `/api/v1/admin/upstreams/probe` | Trigger immediate health sweep (admin) |
| `POST` | `/api/v1/admin/upstreams/refresh-models` | Refresh `/v1/models` labels across nodes (admin) |
| `POST` | `/api/v1/inference-nodes/{id}/activate` · `/deactivate` | Toggle node pool membership (admin) |
| `GET` / `POST` | `/web/api/providers`, `/web/api/providers/discover` | List, create, and discover gateway providers (admin for writes/discover) |
| `GET` / `PUT` / `DELETE` | `/web/api/providers/:id` | Inspect, update, or remove a gateway provider (admin for writes) |
| `POST` | `/web/api/providers/:id/test` | Live chat probe for a saved provider (admin) |
| `GET` / `PUT` | `/web/api/settings` | Read or update live routing & audio settings (admin for writes) |
| `PUT` | `/web/api/routing-strategy` | Set live node selection strategy (`round_robin` \| `least_latency`, admin) |
| `GET` / `POST` | `/web/api/notebooks` | List or launch Kaggle / Colab notebook backends (admin) |
| `GET` / `DELETE` | `/web/api/notebooks/{id}` | Inspect, stop, and remove a notebook (admin) |
| `POST` | `/web/api/notebooks/{id}/start` · `/stop` · `/restart` · `/assign` · `/probe` | Notebook lifecycle, role assignment, and health probe (admin) |
| `GET` | `/web/api/notebooks/{id}/logs` | Bootstrap/runtime logs with secrets redacted (admin) |
| `GET` / `PUT` | `/web/api/notebooks/settings` | MCP provider configuration and notebook defaults (admin) |
| `GET` / `PUT` | `/web/api/notebooks/quota` | Free-hours quota usage and limits (admin) |
| `POST` | `/web/api/notebooks/quota/reset` | Reset a quota period after the provider resets (admin) |
| `GET` | `/web/api/notebooks/providers` | MCP server and account status (admin) |
| `POST` | `/web/api/notebooks/reconcile` | Reconcile registry nodes with live notebooks (admin) |
| `GET` | `/api/v1/admin/usage` | Usage metering summary (admin) |
| `GET` | `/web/docs/routing-settings.md`, `/web/docs/dynamic-upstreams.md`, `/web/docs/anthropic-api.md` | Built-in markdown documentation endpoints |
| `GET` | `/web/metrics`, `/metrics` | Prometheus metrics |

Further API references: [`docs/dynamic-upstreams.md`](docs/dynamic-upstreams.md), [`docs/anthropic-api.md`](docs/anthropic-api.md), [`docs/routing-settings.md`](docs/routing-settings.md), [`docs/notebooks-mcp.md`](docs/notebooks-mcp.md).

---

## Configuration Reference

### Standalone & Authentication

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_ENV_FILE` | `.env` | Path to optional `.env` file loaded at boot (process env wins) |
| `CASCADE_STANDALONE` | `false` | Disables NetAI-Stack sidecar defaults, enables standalone UI theme & auth guards |
| `CASCADE_HOST` | `0.0.0.0` | Bind address |
| `CASCADE_PORT` (or `PORT`) | `3000` | Listen port (`docker-compose.yml` uses `CASCADE_PORT` to remap the host port while the container listens on `3000`) |
| `CASCADE_HOST_GATEWAY` | `false` (`true` in Compose) | Rewrites `localhost` / `127.0.0.1` / `[::1]` upstream URLs to `host.docker.internal` |
| `CASCADE_ADMIN_USER` | `admin` | Username for MD5 login |
| `CASCADE_ADMIN_PASSWORD_MD5` | unset | 32-char lowercase/uppercase MD5 hex digest for console login |
| `CASCADE_SESSION_TTL_SECS` | `86400` | Admin session cookie lifetime (clamped `60`–`2592000`) |
| `CASCADE_ADMIN_KEY` | unset | Header secret (`x-cascade-admin-key`) for programmatic admin API calls |
| `CASCADE_API_KEY` | unset | Optional client bearer / `x-api-key` secret (enforced on `/v1/*` when `CASCADE_STANDALONE=true`) |
| `CASCADE_PUBLIC_URL` | unset | Canonical external URL displayed in External access |
| `DOMAIN` | unset | Optional host fallback (`https://$DOMAIN`) used when `CASCADE_PUBLIC_URL` is unset |
| `CASCADE_CONFIG_FILE` | unset | Optional declarative `cascade_config.yaml` seeding upstreams & settings |

#### `CASCADE_CONFIG_FILE` YAML Schema

Environment variables always take precedence over values in `CASCADE_CONFIG_FILE`:

```yaml
standalone: true
admin_user: admin
admin_password_md5: 21232f297a57a5a743894a0e4a801fc3 # if CASCADE_ADMIN_PASSWORD_MD5 is unset
admin_key: my-secret                                  # if CASCADE_ADMIN_KEY is unset
routing_strategy: least_latency                       # round_robin | least_latency
health:
  interval_secs: 30                                   # min 5
  failure_threshold: 2                                # min 1
  timeout_secs: 5                                     # clamped 1..30
upstreams:
  - role: main                                        # main|auxiliary|ocr|image|embeddings|rerank|extraction|transcription|speech|rag_worker
    id: local-ollama
    label: Local Ollama
    endpoint_url: http://localhost:11434/v1           # rewritten if CASCADE_HOST_GATEWAY=true
    health_url: http://localhost:11434/health         # optional override
    bearer_token: ""                                  # optional
    engine: ollama                                    # optional UI engine label
    model: llama3.2                                   # optional upstream model override
    weight: 1
    max_context_length: 131072
    enabled: true
  - role: rag_worker
    endpoint_url: http://gpu-node:8000/jobs
    provider: runpod
    cost_per_hour: 0.44
```

### Static Fallbacks & Model Identity

| Variable | Default | Purpose |
|---|---|---|
| `LARGE_TEXT_URL` | `http://inference-server:8080/v1/chat/completions` | Main chat fallback |
| `LARGE_MLLM_URL` | `http://inference-server:8080/v1/chat/completions` | Main multimodal fallback |
| `SMALL_MLLM_URL` | `http://auxiliary-server:8080/v1/chat/completions` | Auxiliary fallback |
| `OCR_URL` | `http://ocr-server:8082/v1/chat/completions` | OCR fallback (discovery enabled only when explicitly set) |
| `INFERENCE_URL` | `http://netai-inference:8080` | Legacy/fallback base inference URL |
| `MULTIMODAL_CAPABILITY_URL` | `http://inference-server:18081/multimodal-capability` | Capability probe URL (skipped in standalone mode unless set) |
| `EMBEDDINGS_URL` / `RERANK_URL` | `http://embeddings:8801` | Embeddings & rerank fallbacks (with optional `EMBEDDINGS_API_KEY` / `RERANK_API_KEY`) |
| `TTS_URL` / `STT_URL` | `http://speech-tts:8800/v1/audio` · `http://speech-stt:5092/v1/audio` | Audio fallbacks (with optional `POCKET_API_KEY` / `STT_API_KEY`) |
| `STT_REALTIME_URL` | `ws://speech-stt:5093/v1/realtime` | Realtime STT WebSocket upstream |
| `IMAGE_GENERATION_URL` / `VIDEO_GENERATION_URL` | `http://localhost:8080/v1/images/generations` · `.../video/generations` | Media generation fallbacks |
| `LLAMA_API_KEY` | unset | Bearer token for static local upstreams |
| `CASCADE_MODEL_NAME` | `cascade-hybrid-v1` | Unified model ID advertised on `/v1/models` |
| `MAIN_MODEL_NAME` / `SMALL_MODEL_NAME` / `OCR_MODEL_NAME` | `Qwythos-9B-v2` / `LFM2.5-2.6B` / `PaddleOCR-VL-1.6` | Per-role fallback model labels (`.env.example` sets `llama3.2` for standalone chat) |
| `TTS_MODEL_NAME` / `STT_MODEL_NAME` / `IMAGE_MODEL_NAME` | `pocket-tts` / `parakeet-tdt-0.6b-v3` / `z-image-turbo` | Per-role fallback media/audio model labels |

### Routing, Vision, Extraction, Media & Limits

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_ROUTING_STRATEGY` | `round_robin` | `round_robin` (weighted) or `least_latency` (EMA) |
| `CASCADE_DEFAULT_ROUTE` | unset | Pin all chat calls to `inference` or `auxiliary` |
| `CASCADE_HYBRID_AUTO` | `false` | Route short plain prompts to `auxiliary` automatically |
| `CASCADE_HYBRID_AUX_MAX_CHARS` | `600` | Max user message length for simple-prompt routing (`0` disables the length cap) |
| `ROUTER_THRESHOLD` | `0.5` | Complexity score threshold on the `auto` & hybrid paths |
| `CONFIDENCE_THRESHOLD` | `0.7` | Logprob confidence threshold before rerouting to `main` |
| `ROUTE_TOOLS_TO_LARGE` | `true` | Force tool-carrying requests to `main` |
| `MARKER_MODE` | `substring` | `substring` or `prefix` matching for system-prompt OCR/compression markers |
| `LARGE_MODEL_MULTIMODAL` | auto (`true` in standalone) | Strict `"true"` check when set; defaults to `true` in standalone when `MULTIMODAL_CAPABILITY_URL` is unset. When `false`, images offload to `auxiliary` or run the vision pre-pass when tools are present |
| `CASCADE_VISION_PREPASS` | `true` | Two-stage vision pre-pass when `LARGE_MODEL_MULTIMODAL=false` and images + tools are present |
| `CASCADE_FILE_BASE_URL` | `http://netai-librechat:3080` | Base URL for resolving relative `/images/...` and file URLs during image inlining |
| `CASCADE_ALLOW_PRIVATE_IMAGE_URLS` | `false` | Allow image downloader to fetch private/loopback IP URLs when `"true"` |
| `MAX_CONCURRENT_IMAGES` | `4` | Max concurrent outbound image downloads |
| `CASCADE_MAX_OUTPUT_TOKENS` | unset | Hard clamp ceiling for `max_tokens` |
| `CIRCUIT_BREAKER_THRESHOLD` | `5` | Failures within reset window before opening a backend's circuit breaker |
| `CIRCUIT_BREAKER_RESET_SECS` | `60` | Circuit breaker failure window / cooldown duration in seconds |
| `CASCADE_EXTRACTION_STRATEGY` | `priority` | `priority` or `round_robin` selection across `/extraction/v1/chat/completions` backends |
| `EXTRACT_CLOUD_URL` / `_MODEL` / `_API_KEY` | unset | Optional cloud backend URL, model, and API key for `/extraction/v1` |
| `EXTRACT_FALLBACK_URL` | `http://auxiliary-server:8080` | Local fallback URL for `/extraction/v1/chat/completions` |
| `CASCADE_MAIN_CAPABILITIES` / `CASCADE_AUX_CAPABILITIES` | `chat,streaming,tools,vision` / `chat,streaming` | Capability flags on `/v1/models` |
| `CASCADE_MODEL_CAPABILITIES` / `CASCADE_MODELS_DENY` | unset | Per-model JSON capability overrides & comma-separated `/v1/models` deny list |
| `CASCADE_IMAGE_MODE` | `local_free` | `local` (strict on-prem), `local_free`, or `free` |
| `POLLINATIONS_TOKEN` / `POLLINATIONS_IMAGE_URL` | unset / `https://image.pollinations.ai` (`https://gen.pollinations.ai/image` when token set) | Optional Pollinations auth token & image endpoint |
| `HEALTH_CHECK_INTERVAL_SECS` / `_TIMEOUT_SECS` / `_FAILURE_THRESHOLD` | `30` / `5` / `2` | Background health prober cadence |
| `CASCADE_DB` | `/data/cascade.db` (`./cascade.db` standalone if no `/data`) | SQLite database path |
| `CASCADE_USAGE_ENABLED` / `_RETENTION_DAYS` | `true` / `30` | SQLite usage ledger & retention |
| `CASCADE_USAGE_FLUSH_SECS` / `_MAX_PENDING_ROWS` | `5` / `100000` | Billing webhook batch flush interval (seconds) & max queued undelivered rows |
| `CASCADE_USAGE_WEBHOOK_URL` / `_KEY` | unset | Async billing webhook shipping |
| `CASCADE_TENANT_MAX_CONCURRENCY` / `_BY_PLAN` / `_QUEUE_WAIT_SECS` | `0` (off) / unset / `30` | Per-tenant fair-share concurrency gate |
| `CASCADE_MODELS_DIR` | auto (`./models/gguf`, `../models/gguf`, `~/.cache/llama.cpp`) | Path-separated list of directories scanned for local `.gguf` files (sibling `mmproj` paired automatically) |
| `CASCADE_LLAMA_SERVER_BIN` | unset | Explicit `llama-server` executable path (overrides managed install & `PATH`) |
| `CASCADE_LOCAL_DATA_DIR` | `/data/local-engine` or `./.cascade-local` | Storage directory for one-click downloaded `llama.cpp` runtime binaries |
| `HF_TOKEN` | unset | Optional Hugging Face token for gated GGUF search and `llama-server -hf` downloads |
| `RUST_LOG` | `info` | Tracing log filter |

### Notebook Hosting (Kaggle / Colab MCP)

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_NOTEBOOKS_ENABLED` | `false` | Enable the notebook manager, MCP adapters, and `/web/api/notebooks*` mutations |
| `KAGGLE_MCP_COMMAND` / `KAGGLE_MCP_ARGS` | `kaggle-mcp` / empty | MCP server command (and JSON/space-separated args) for the Kaggle adapter |
| `COLAB_MCP_COMMAND` / `COLAB_MCP_ARGS` | `colab-mcp` / empty | MCP server command (and args) for the Colab adapter |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | unset | Kaggle credentials passed to the MCP server; never returned by the API |
| `COLAB_ACCESS_TOKEN` | unset | Colab runtime/session token passed to the MCP server |
| `CASCADE_NOTEBOOK_QUOTA_HOURS` | `30` (Kaggle) | Default free GPU-hour budget per provider period (`0` disables the watcher) |
| `CASCADE_NOTEBOOK_QUOTA_WARN_PCT` | `80` | Warn threshold as a percentage of the free-hour budget |
| `CASCADE_NOTEBOOK_QUOTA_STOP_NEW_PCT` | `90` | Refuse new notebook launches at/above this usage |
| `CASCADE_NOTEBOOK_QUOTA_STOP_PCT` | `95` | Auto-stop threshold; running notebooks are drained and stopped at/above this usage |
| `CASCADE_NOTEBOOK_QUOTA_CHECK_SECS` | `60` | Quota watcher and notebook heartbeat interval |
| `CASCADE_NOTEBOOK_PUBLIC_URL_TEMPLATE` | unset | Optional tunnel template, e.g. `https://{port}.{host}`; otherwise the notebook prints its own public URL |

### Optional NetAI Stack Integrations

*(Disabled automatically when `CASCADE_STANDALONE=true` unless explicitly set.)*

| Variable | Purpose |
|---|---|
| `GPU_PROVISIONER_URL` / `GPU_PROVISIONER_ADMIN_KEY` | GPU Fleet passthrough (`/web/api/provisioner/*`; falls back to `GPU_PROVISIONER_API_KEY` / `KNOWLEDGE_API_KEY`) |
| `STACK_HEALTH_URL` / `KNOWLEDGE_PROXY_SECRET` | Local Engine telemetry (`/web/api/host-engine/*`) & trusted proxy secret (`x-knowledge-proxy-secret`) |
| `BILLING_URL` | External user-scoped `nbk_…` API key CRUD |

---

## Development & Testing

```bash
cargo build                        # debug build
cargo test                         # unit + integration tests (no live LLM required)
cargo clippy --all-targets         # lints
cargo fmt --check                  # formatting
scripts/smoke.sh <url> --key <k> --all   # live endpoint smoke test against a running instance
scripts/build-linux-compat.sh      # release binary for Ubuntu 22.04+ (via Docker)
```

---

## License

Cascade LLM is released under the MIT License. See [`LICENSE`](LICENSE).

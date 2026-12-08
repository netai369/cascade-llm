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
  <img src="https://img.shields.io/badge/Docs-EN%20%C2%B7%20DE%20%C2%B7%20FR%20%C2%B7%20IT%20%C2%B7%20ES-6366f1" alt="Multilingual Docs EN DE FR IT ES">
</p>

**One Rust binary. Your entire AI stack.** Cascade LLM is a self-hosted, multi-modal AI gateway and standalone AI workstation. Point OpenAI SDKs, Anthropic clients (including Claude Code), voice pipelines, and RAG agents at **one stable endpoint** — then let Cascade route, balance, health-check, adapt, and meter every call across local GPUs, free Kaggle/Colab notebooks, and cloud providers, with a built-in **Studio** and **Admin Web Console** backed by embedded **SQLite**.

<p align="center">
  <a href="#quick-start"><strong>Quick Start</strong></a> ·
  <a href="#documentation--help-en--de--fr--it--es"><strong>Docs &amp; Help (5 Languages)</strong></a> ·
  <a href="#built-in-studio--admin-console"><strong>Studio &amp; Console</strong></a> ·
  <a href="#core-capabilities"><strong>Capabilities</strong></a> ·
  <a href="#api-overview"><strong>API</strong></a> ·
  <a href="docs/configuration.md"><strong>Configuration</strong></a>
</p>

---

## Documentation & Help (EN · DE · FR · IT · ES)

Complete user/admin guides and FAQ/troubleshooting manuals are available in five languages — both in the repository and embedded directly in the console's **Help & Docs (`#help`)** view:

| Language | User & Admin Guide | Help, FAQ & Troubleshooting |
|---|---|---|
| **English** | [`docs/en/guide.md`](docs/en/guide.md) | [`docs/en/help.md`](docs/en/help.md) |
| **Deutsch** | [`docs/de/guide.md`](docs/de/guide.md) | [`docs/de/help.md`](docs/de/help.md) |
| **Français** | [`docs/fr/guide.md`](docs/fr/guide.md) | [`docs/fr/help.md`](docs/fr/help.md) |
| **Italiano** | [`docs/it/guide.md`](docs/it/guide.md) | [`docs/it/help.md`](docs/it/help.md) |
| **Español** | [`docs/es/guide.md`](docs/es/guide.md) | [`docs/es/help.md`](docs/es/help.md) |

---

## Quick Start

### Option A: One-line installer (recommended)

Installs Cascade LLM, generates random admin/API keys in `.env`, creates launcher scripts (`start.sh`/`stop.sh`), starts the gateway, and opens the console at **<http://localhost:3000>**.

```bash
# Linux, macOS & WSL2
curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh | bash

# With options (default --dir $HOME/.cascade-llm, --port 3000)
curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh \
  | bash -s -- --dir ~/cascade-llm --port 3000
```

Options: `--dir <path>`, `--port <port>`, `--version <tag>`, `--from-source`, `--no-start`.

### Option B: macOS Apple Silicon (MLX Omni — Chat, Vision, STT & TTS with one model)

Clone, install [`Neywa-Labs/mlx-vlm`](https://github.com/Neywa-Labs/mlx-vlm), build Cascade LLM, and launch `LiquidAI/LFM3-Omni-2B-MLX-4bit` + the gateway in one line:

```bash
git clone https://github.com/netai369/cascade-llm.git && cd cascade-llm && ./scripts/setup_mac_mlx.sh && ./scripts/start_mac_native.sh
```

Stop both services with `./scripts/stop_mac_native.sh`. Override defaults via `.env` (`CASCADE_MLX_MODEL`, `CASCADE_MLX_PORT`, `CASCADE_PORT`).

### Option C: Claude Code, OpenCode & Antigravity

Paste this prompt into **Claude Code**, **OpenCode**, or **Antigravity** to install and start Cascade LLM automatically:

> Clone `https://github.com/netai369/cascade-llm`, run `./scripts/setup_mac_mlx.sh && ./scripts/start_mac_native.sh` on macOS (or `./install.sh` on Linux), and verify `http://127.0.0.1:3000/health` returns `ok`.

Once running, point **Claude Code** or **OpenCode** at the local gateway:

```bash
# Claude Code (Anthropic Messages API)
export ANTHROPIC_BASE_URL=http://127.0.0.1:3000
export ANTHROPIC_API_KEY="${CASCADE_API_KEY:-local}"
claude

# OpenCode / OpenAI-compatible clients
export OPENAI_BASE_URL=http://127.0.0.1:3000/v1
export OPENAI_API_KEY="${CASCADE_API_KEY:-local}"
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex

# Install inside WSL2 instead
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1))) -Wsl
```

### Option D: Docker Compose or Source

- **Docker Compose:**
  1. `cp .env.example .env`
  2. Set `CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5` (generate with `printf '%s' 'pw' | md5sum | awk '{print $1}'` on Linux or `md5 -q -s 'pw'` on macOS) or `CASCADE_ADMIN_KEY`.
  3. `docker compose up -d --build` (Compose sets `CASCADE_HOST_GATEWAY=true` so `localhost` upstreams map to `host.docker.internal`).
- **From source (Rust toolchain required):**
  ```bash
  cp .env.example .env   # configure admin auth and optional static upstreams
  cargo build --release && ./target/release/cascade-llm
  ```

### First API calls

```bash
# OpenAI Chat Completions
curl http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer $CASCADE_API_KEY" \
  -d '{"model":"cascade-hybrid-v1","messages":[{"role":"user","content":"Hello from Cascade!"}]}'

# Anthropic Messages API
curl http://localhost:3000/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" -H "x-api-key: $CASCADE_API_KEY" \
  -d '{"model":"cascade-hybrid-v1","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'
```

*(Auth headers are optional unless `CASCADE_API_KEY` is set alongside `CASCADE_STANDALONE=true`.)*

---

## Built-in Studio & Admin Console

Served directly from the binary at `/`, `/web/`, and `/cascade/` with zero CDN dependencies, dark/light themes, and a language switcher:

<p align="center">
  <img src="docs/assets/cascade_hud.jpg" alt="Cascade LLM Live Topology HUD showing real-time endpoint ingress, routing strategy, active backends, and interactive request flow pulses" width="100%">
</p>

- **Studio**: **Chat** (SSE streaming, browser-local `localStorage` sessions), **Image** (prompt, size, seed, gallery), **Transcribe** (mic/upload, Whisper STT across 100 languages), and **Speech** (Supertonic 3 TTS with 10 voices across 31 languages).
- **Operate**: **Overview** (counters, origins, fallbacks, routing self-test), **HUD Topology** (live canvas with drag/zoom/pan and end-to-end **Send Ping** bar), **Backends** (10 dynamic role pools), **Local engine** (hardware scan, `llama.cpp` + HF GGUF launcher, one-click STT/TTS/Image services), **Cloud notebooks** (Kaggle & Colab MCP), and optional **GPU fleet** (`GPU_PROVISIONER_URL`).
- **Supply / Connect / Configure / Support**: **Providers** (create, test, edit, discover, key rotation), **Models** (live active roles + `/v1/models` catalog), **External access** (OpenAI/Anthropic base URLs, Claude Code snippets, `CASCADE_API_KEY`), **Routing** (live thresholds & hybrid rules), **Diagnostics** (`/extraction/v1`, Prometheus `/web/metrics`), and **Help & Docs** (`#help` in EN/DE/FR/IT/ES).

---

## Core Capabilities

- **One-stop local AI**: Detects NVIDIA/AMD/Intel/Apple GPUs, installs `llama.cpp`, searches Hugging Face GGUFs, and toggles supervised local services on demand (`CASCADE_ENABLE_SERVICES=stt,tts,image` for headless boot; isolated `uv` Python 3.12):

  | Service | Endpoint | Engine / Model | Footprint |
  |---|---|---|---|
  | **Chat** | `/v1/chat/completions` | `llama.cpp` (`llama-server`, local or Hugging Face GGUF) | your GGUFs |
  | **Speech-to-text** | `/v1/audio/transcriptions` | Whisper large-v3-turbo German on Sherpa-ONNX (CPU int8, 100 languages) | ~1.1 GB |
  | **Text-to-speech** | `/v1/audio/speech` | Supertonic 3 on Sherpa-ONNX (CPU int8, 31 languages, streaming) | ~350 MB |
  | **Image generation** | `/v1/images/generations` | [POCKET Z-Image Turbo](https://huggingface.co/FINAL-Bench/POCKET-Zimage-CPU) via `stable-diffusion.cpp` (CPU only) | ~6.4 GB |

- **Free GPU notebooks via MCP**: Launch **Kaggle** (`KGAT_` + MCP) and **Google Colab** (OAuth + MCP) notebooks, auto-discover tunnels, assign to roles (`main`, `auxiliary`, `ocr`, `image`, `transcription`, `speech`), track free-tier hours, and auto-stop idle/over-quota instances. See [`docs/notebooks-mcp.md`](docs/notebooks-mcp.md).
- **Multi-protocol & intelligent routing**: OpenAI Chat/Embeddings/Rerank/Audio/Images/Video/Realtime WS + Anthropic `/v1/messages` (`claude-netai-*` aliases) + `/v1/rag/extract` + `/extraction/v1/chat/completions`. Supports `round_robin` / `least_latency` pools, two-stage vision pre-pass, audio bridge, intent bypass, tool-aware routing, confidence rerouting, and Pollinations adapters.
- **Standalone security & metering**: Fail-closed MD5/key admin auth (`HttpOnly` session cookie + CSRF + IP rate limit), `CASCADE_API_KEY` enforcement, header sanitization, SQLite usage ledger + webhook shipping, per-tenant fair-share gate (`429 Retry-After`), and Prometheus metrics.

---

## Architecture

```mermaid
flowchart LR
    Clients[OpenAI / Anthropic / Claude Code<br/>Voice WS / RAG / Built-in Studio] --> AUTH[Auth & Fair-Share Gate]
    subgraph Cascade["Cascade LLM (Single Rust Binary)"]
        AUTH --> BRIDGE[Vision Pre-Pass & Audio Bridge]
        BRIDGE --> RTR[Hybrid & Complexity Router]
        RTR --> REG[10-Role Registry + Health Prober]
        API[Axum HTTP/WS] --> MTR[Usage Meter] --> DB[(SQLite)]
        LOCAL[Local llama.cpp & Services] --> REG
        NB[Kaggle / Colab MCP Manager] --> REG
    end
    REG --> Upstreams[Local Engines · Cloud APIs · Media · OCR · RAG]
```

---

## API Overview

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (SSE streaming + reasoning passthrough) |
| `POST` | `/v1/messages`, `/v1/messages/count_tokens` | Anthropic Messages API & token estimator |
| `GET` | `/v1/models`, `/v1/models/:id`, `/models`, `/model` | Unified capability discovery (OpenAI + Anthropic aliases) |
| `POST` | `/v1/embeddings`, `/v1/rerank` | Embeddings & cross-encoder rerank proxies |
| `POST` | `/v1/audio/speech`, `/transcriptions`, `/diarize` | TTS, STT & speaker diarization |
| `GET` (WS) | `/v1/realtime` | Realtime STT WebSocket proxy |
| `POST` | `/v1/images/generations`, `/v1/video/generations` | Image & video generation |
| `POST` | `/v1/rag/extract`, `/extraction/v1/chat/completions` | RAG worker pool & knowledge extraction |
| `GET` | `/health`, `/metrics`, `/web/metrics` | Health snapshot & Prometheus metrics |
| `GET` | `/`, `/web/`, `/web/docs/:name`, `/web/docs/:lang/:name` | Admin Web Console, Studio & embedded docs (`en\|de\|fr\|it\|es`) |
| `POST` | `/web/api/auth/login`, `/web/api/auth/logout` | MD5 password / admin-key session auth |
| `PUT` / `DELETE` | `/web/api/upstreams/{role}` | Register or remove upstream nodes (admin) |
| `GET` / `POST` | `/api/v1/admin/upstreams`, `.../probe`, `.../refresh-models` | Registry telemetry, health sweep & model refresh (admin) |
| `POST` | `/api/v1/inference-nodes/{id}/activate`, `.../deactivate` | Toggle node pool membership (admin) |
| `GET`–`DELETE` | `/web/api/providers`, `/providers/:id`, `/providers/discover`, `.../test` | Manage & probe gateway providers |
| `GET` / `PUT` | `/web/api/settings`, `/web/api/routing-strategy` | Live routing/audio config & strategy (`round_robin` \| `least_latency`) |
| `GET`–`DELETE` | `/web/api/notebooks`, `/credentials`, `/launch`, `/:id/{ipynb,endpoint,stop,role}`, `DELETE /:id`, `/quota/tick` | Manage Kaggle / Colab notebooks & quota (admin) |
| `POST` | `/web/api/services/{stt\|tts\|image}/{enable\|disable}` | Toggle one-stop local services (admin) |
| `POST`–`DELETE` | `/web/api/local-engine/{install,launch,hardware/refresh,dirs,instances/:id}` | Manage local `llama.cpp` runtime & models (admin) |
| `GET` | `/api/v1/admin/usage` | Usage metering summary (admin) |

---

## Configuration

Copy `.env.example` to `.env` (process environment variables always override `.env` and `CASCADE_CONFIG_FILE`). Essential variables:

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_STANDALONE` | `false` | Enables standalone UI, auth guards, and disables external stack defaults |
| `CASCADE_PORT` | `3000` | Listen port (`CASCADE_HOST` defaults to `0.0.0.0`) |
| `CASCADE_ADMIN_USER` / `CASCADE_ADMIN_PASSWORD_MD5` | `admin` / unset | Console MD5 login credentials |
| `CASCADE_ADMIN_KEY` | unset | Header secret (`x-cascade-admin-key`) for admin API calls |
| `CASCADE_API_KEY` | unset | Optional client key required on `/v1/*` when `CASCADE_STANDALONE=true` |
| `CASCADE_HOST_GATEWAY` | `false` (`true` in Compose) | Rewrites `localhost` / `127.0.0.1` upstream URLs to `host.docker.internal` |
| `CASCADE_ROUTING_STRATEGY` | `round_robin` | `round_robin` (weighted) or `least_latency` (EMA) |
| `CASCADE_HYBRID_AUTO` | `false` | Route short plain single-turn prompts to `auxiliary` automatically |
| `CASCADE_ENABLE_SERVICES` | unset | Headless seed for one-click services (`stt`, `tts`, `image`, or `all`) |
| `CASCADE_DB` | `/data/cascade.db` (`./cascade.db` standalone) | SQLite database path |
| `CASCADE_CONFIG_FILE` | unset | Optional declarative `cascade_config.yaml` seeding settings & upstreams |

All environment variables and the `cascade_config.yaml` schema are documented in [`docs/configuration.md`](docs/configuration.md).

---

## Technical Reference Index

- [`docs/configuration.md`](docs/configuration.md) — Full environment variable reference & `cascade_config.yaml` schema
- [`docs/routing-settings.md`](docs/routing-settings.md) — `inspect_route`, adaptive routing, confidence gating & reasoning passthrough
- [`docs/dynamic-upstreams.md`](docs/dynamic-upstreams.md) — 10-role registry REST API, health prober & Pollinations adapter
- [`docs/anthropic-api.md`](docs/anthropic-api.md) — Anthropic `/v1/messages` translation & Claude Code aliases
- [`docs/notebooks-mcp.md`](docs/notebooks-mcp.md) — Kaggle & Colab MCP hosting, quota watcher & `/web/api/notebooks*` API
- [`docs/kaggle-llm-test.md`](docs/kaggle-llm-test.md) — End-to-end Kaggle T4 hosting runbook
- [`docs/native-macos-gateway.md`](docs/native-macos-gateway.md) — Apple Silicon native MLX / `llama.cpp` setup

---

## Development, Testing & License

```bash
cargo build                                  # debug build
cargo test                                   # unit + integration tests (no live LLM required)
cargo clippy --all-targets                   # lints
cargo fmt --check                            # formatting
scripts/smoke.sh <url> --key <k> --all       # live endpoint smoke suite
scripts/build-linux-compat.sh                # Ubuntu 22.04+ release binary via Docker
```

Released under the MIT License. See [`LICENSE`](LICENSE).

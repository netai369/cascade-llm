**Language:** **English** | [Deutsch](../de/guide.md) | [Français](../fr/guide.md) | [Italiano](../it/guide.md) | [Español](../es/guide.md) · **See also:** [Help, FAQ & Troubleshooting](help.md)

# Cascade LLM — User & Admin Guide

Cascade LLM is a single-binary Rust AI gateway and standalone AI workstation. It exposes OpenAI-compatible (`/v1/*`), Anthropic-compatible (`/v1/messages`), audio, image, embeddings, rerank, and RAG endpoints behind one stable address, together with an embedded Web Console and Studio at `/`, `/web/`, or `/cascade/`.

---

## 1. Console Overview & Deployment Modes

Cascade operates in two modes controlled by `CASCADE_STANDALONE`:

- **Standalone mode (`CASCADE_STANDALONE=true`)**: Everything runs inside the single binary with SQLite persistence (`./cascade.db` or `/data/cascade.db`), a built-in dark/light theme, a language selector (`EN / DE / FR / IT / ES`), local `llama.cpp` + one-click services, and MD5/key authentication. Stack sidecar tabs (`GPU fleet` and host-engine telemetry) remain hidden unless `GPU_PROVISIONER_URL` or `STACK_HEALTH_URL` are explicitly configured.
- **NetAI Stack mode (`CASCADE_STANDALONE=false`)**: Serves as the central gateway inside NetAI Stack SE (proxied by Caddy under `/cascade/*`), connecting to the stack's GPU provisioner, host engine telemetry, and per-user billing portal (`nbk_...` keys).

The left sidebar groups all features into six areas:

- **Studio**: `#chat`, `#image`, `#transcribe`, `#speech`
- **Operate**: `#overview`, `#hud`, `#backends`, `#engine`, `#fleet` *(optional)*, `#notebooks`
- **Supply**: `#providers`, `#models`
- **Connect**: `#access`
- **Configure**: `#routing`, `#diagnostics`
- **Support**: `#help` (multilingual guide, FAQ, and technical references)

---

## 2. Installation & Authentication

### Quick installation options

- **One-line installer (Linux / macOS / WSL2)**:
  `curl -fsSL https://raw.githubusercontent.com/netai369/cascade-llm/main/install.sh | bash`
  Options (`bash -s --`): `--dir <path>` (default `$HOME/.cascade-llm`), `--port <port>` (default `3000`), `--version <tag>`, `--from-source`, `--no-start`.
- **Windows (PowerShell)**:
  `irm https://raw.githubusercontent.com/netai369/cascade-llm/main/install.ps1 | iex` (pass `-Wsl` to install inside WSL2).
- **Docker Compose**: Copy `.env.example` to `.env`, configure admin credentials, and run `docker compose up -d --build`. Note that Compose sets `CASCADE_HOST_GATEWAY=true` so `localhost` / `127.0.0.1` upstream URLs resolve to `host.docker.internal`.
- **From source**: `cp .env.example .env`, then `cargo build --release && ./target/release/cascade-llm`.

### Configuring admin & client authentication

Admin mutation endpoints (and console read routes when `CASCADE_STANDALONE=true`) fail closed (`403` / `401`) until authentication is configured in `.env`:

1. **Console login (`CASCADE_ADMIN_USER` + `CASCADE_ADMIN_PASSWORD_MD5`)**:
   - Linux: `printf '%s' 'your-strong-password' | md5sum | awk '{print $1}'`
   - macOS: `md5 -q -s 'your-strong-password'`
   - Issues an `HttpOnly; SameSite=Lax` cookie (`cascade_admin_session`) valid for `CASCADE_SESSION_TTL_SECS` (default `86400`s).
2. **Script / header admin key (`CASCADE_ADMIN_KEY`)**: Send `x-cascade-admin-key: <secret>` for automated API calls or `scripts/smoke.sh`.
3. **Optional client API key (`CASCADE_API_KEY`)**: When set in standalone mode, `/v1/*`, `/models`, `/model`, `/extraction/v1/*`, and `/web/extraction/v1/*` require `Authorization: Bearer <key>`, `x-api-key: <key>`, `?api_key=<key>` (WebSocket `/v1/realtime` only), or an active admin browser session.

---

## 3. Studio (Chat, Image, Transcribe, Speech)

The **Studio** views are production clients that call the exact same gateway endpoints your apps use:

- **Chat (`#chat`)**: Multi-session chat stored locally in your browser (`localStorage` — never uploaded to a third party). Supports SSE streaming, system prompts, model/route selection, and safe Markdown rendering.
- **Image (`#image`)**: Prompt, resolution, seed, and gallery view calling `POST /v1/images/generations`.
- **Transcribe (`#transcribe`)**: Upload audio files or record from your microphone (`POST /v1/audio/transcriptions`), with auto-detect or explicit selection across **100 languages** and output formats (`json`, `verbose_json`, `text`, `srt`, `vtt`).
- **Speech (`#speech`)**: Text-to-speech (`POST /v1/audio/speech`) powered by Supertonic 3 with **10 Supertonic voices** (`F1`–`F5`, `M1`–`M5`) plus OpenAI and language aliases across **31 languages**, WAV/MP3 output, speed control (`0.5`–`2.0`), sample fill text, and in-browser playback/download.

---

## 4. Local Engine & One-Click Services (`#engine`)

Open **Local engine** (`#engine`) to run models locally without Docker or manual Python setup:

### Local `llama.cpp` runtime & models
1. **Hardware detection**: Inspects CPU, RAM, and NVIDIA (`CUDA`), AMD (`ROCm`), Intel (`SYCL`), `Vulkan`, or Apple (`Metal`) acceleration.
2. **Runtime install**: Click **Install / update llama.cpp** (or set `CASCADE_LLAMA_SERVER_BIN` to an existing `llama-server`).
3. **Model selection**:
   - Scans `CASCADE_MODELS_DIR` (defaults: `./models/gguf`, `../models/gguf`, `./models`, `~/.cache/llama.cpp`) for `.gguf` files and pairs sibling `mmproj` vision projectors automatically.
   - Search **Hugging Face GGUF** repositories directly from the UI (set `HF_TOKEN` for gated models).
4. **Launch**: Pick a target router role (`main`, `auxiliary`, `ocr`, `embeddings`, `rerank`, `extraction`, `rag_worker`), context window, and GPU layers (`-ngl`), then launch. Running instances are health-checked and registered immediately.

### One-click Endpoint Services
Toggle local audio and image services directly inside **Endpoint services**:

| Service | Endpoint | Model / Engine | Footprint |
|---|---|---|---|
| **Speech-to-text** (`stt`) | `/v1/audio/transcriptions` | Whisper large-v3-turbo (German fine-tune) on Sherpa-ONNX (CPU int8) | ~1.1 GB |
| **Text-to-speech** (`tts`) | `/v1/audio/speech` | Supertonic 3 on Sherpa-ONNX (CPU int8, 31 languages) | ~350 MB |
| **Image generation** (`image`) | `/v1/images/generations` | POCKET Z-Image Turbo (`Q4_0`) on `stable-diffusion.cpp` (CPU only) | ~6.4 GB |

Python services run inside an isolated `uv`-managed Python 3.12 environment under `CASCADE_LOCAL_DATA_DIR` without touching system Python. For headless boot, set `CASCADE_ENABLE_SERVICES=stt,tts,image` (or `all`).

---

## 5. Providers vs. Backends

These two console pages serve distinct layers:

| Aspect | Providers (`#providers`) | Backends (`#backends`) |
|---|---|---|
| **Purpose** | High-level setup for cloud/local chat LLM providers | Low-level node registry across all 10 routing roles |
| **Roles** | `main` or `auxiliary` chat roles (plus stack-provisioned APIs) | `main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image` |
| **Validation** | Runs a live chat test before storing; syncs to registry via `sync_provider_node` | Direct upsert into role pool with continuous background health probing |
| **Best for** | Connecting NVIDIA NIM, OpenRouter, OpenAI, Anthropic, Gemini, Ollama, or local chat servers | Multi-node pooling, weights, custom/internal paths, non-chat media/OCR/RAG roles |

**Rule of thumb:** Want to connect a chat model API? Use **Providers**. Want fine-grained pool weights or non-chat roles? Use **Backends**.

---

## 6. Step-by-Step Provider Setup (`#providers`)

Open **Providers** (`#providers`), click **+ Add Gateway Provider**, fill in the fields, click **Test connection**, then **Save provider**.

### API key rules
- Keys are stored server-side; the UI shows masked state only (`****abcd`).
- Never paste a masked placeholder (`***...`) back into the key input — the server rejects masked strings.
- A leading `Bearer ` prefix is accepted and automatically stripped.
- When editing an existing provider, leaving the API key field blank keeps the currently stored key.

### Common provider presets

- **NVIDIA NIM**: Type `OpenAI-compatible`, Base URL `https://integrate.api.nvidia.com/v1`, Model e.g. `meta/llama-3.1-8b-instruct`.
- **OpenRouter**: Base URL `https://openrouter.ai/api/v1`, Model e.g. `openai/gpt-4o-mini` or `anthropic/claude-3.5-sonnet`.
- **OpenAI**: Type `OpenAI`, Base URL `https://api.openai.com/v1`, Model e.g. `gpt-4o-mini`.
- **Anthropic**: Type `Anthropic`, Base URL `https://api.anthropic.com`, Model e.g. `claude-3-5-sonnet-latest`.
- **Gemini**: Type `Gemini`, keep default Gemini endpoint shown or your OpenAI-compatible Gemini endpoint, Model e.g. `gemini-2.5-flash`.
- **Ollama / Local `llama.cpp`**: Type `Ollama` or `Local (llama.cpp)`, Base URL `http://127.0.0.1:11434/v1` (or `:8080/v1`). **Docker users:** inside a container `127.0.0.1` is the container itself — use `http://host.docker.internal:PORT/v1` or let `CASCADE_HOST_GATEWAY=true` rewrite `localhost`.
- **Pollinations**: Register under **Backends** with `provider: "pollinations"` for text (`https://text.pollinations.ai/openai`, model `openai`) or free image generation (`https://image.pollinations.ai`, model `flux`).

---

## 7. Backends & Dynamic Upstream Roles (`#backends`)

All requests check active, healthy nodes in the **Backends** registry before falling back to static `.env` URLs:

| Canonical role | Aliases | Endpoints served | Health probe |
|---|---|---|---|
| `main` | `inference` | `/v1/chat/completions`, `/v1/messages` | `/health` |
| `auxiliary` | `aux` | Fast/compression chat, vision offload | `/health` |
| `ocr` | `vision` | Document / file attachment chat payloads | `/health` |
| `extraction` | — | `/extraction/v1/chat/completions` | `/health` |
| `rag_worker` | `rag` | `/v1/rag/extract` (`503` if none active) | `/health` |
| `embeddings` | `embedding` | `/v1/embeddings` | `/v1/models` |
| `rerank` | `reranker` | `/v1/rerank` | `/v1/models` |
| `transcription` | `stt` | `/v1/audio/transcriptions` | `/v1/models` |
| `speech` | `tts` | `/v1/audio/speech` | `/v1/models` |
| `image` | `img` | `/v1/images/generations` | `/v1/models` |

Switch pool selection between **`round_robin`** (weighted) and **`least_latency`** (EMA, automatically warming up unmeasured nodes). Use **Probe all now** and **Refresh model names** to inspect live status, or toggle individual nodes active/inactive for zero-downtime maintenance.

---

## 8. Cloud Notebooks — Kaggle & Google Colab MCP (`#notebooks`)

Use **Cloud notebooks** (`#notebooks`) to run free remote GPUs (`T4`, `T4x2`, `P100`, `L4`, `A100`) and register their tunnel endpoints into the gateway registry automatically:

1. **Kaggle setup**:
   - Generate a `KGAT_...` token in Kaggle account settings.
   - Enter your Kaggle **Username**, **API key** (`KGAT_...`), and optional MCP URL (`https://www.kaggle.com/mcp`), then click **Save Kaggle credentials**.
2. **Google Colab setup**:
   - MCP URL: `https://colaboratory.googleapis.com/mcp` (OAuth scope: `https://www.googleapis.com/auth/colaboratory`).
   - Enter your account label and OAuth access token, then click **Save Colab credentials**.
3. **Quota & idle auto-stop**:
   - Configure **Idle timeout** (default `900` seconds = 15 minutes) and **Auto-stop** to protect free-tier hours (default `30`h/week for Kaggle).
4. **Launch & manage**:
   - Choose provider, role (`main`, `auxiliary`, `ocr`, `image`, `transcription`, `speech`), accelerator, and Hugging Face GGUF model, then click **Launch notebook**.
   - Switch roles live, download the generated `.ipynb`, manually attach an endpoint URL if needed, stop runtimes, or **Delete** / **Clear stopped** instances when done.

---

## 9. Models (`#models`) & HUD Topology (`#hud`)

- **Models (`#models`)**: Displays **Active roles** (live-probed from each active node) and **Advertised models** (the `/v1/models` discovery list). To switch which model serves a role, edit it in **Providers**, **Backends**, or **Local engine** — then click **Reload** on **Models** to confirm.
- **HUD Topology (`#hud`)**: Interactive live canvas of ingress routes, the Cascade core, and active backends. Use the **Send Ping** bar (or click targets) to run real end-to-end checks for chat, Anthropic Messages, TTS (plays returned audio), STT/diarization (`test-ping.wav`), embeddings, rerank, extraction, and model discovery. Reasoning models that return `reasoning_content` are supported cleanly.

---

## 10. Routing (`#routing`), External Access (`#access`) & Diagnostics (`#diagnostics`)

- **Routing (`#routing`)**: Adjust live settings (persisted in SQLite):
  - **Complexity threshold** (`ROUTER_THRESHOLD`, default `0.5`) & **Confidence threshold** (`CONFIDENCE_THRESHOLD`, default `0.7`)
  - **Route tools to main** (`ROUTE_TOOLS_TO_LARGE`, default `true`)
  - **Default route** (`""` Auto | `inference` | `auxiliary`)
  - **Hybrid routing** (`CASCADE_HYBRID_AUTO`) & **Simple-prompt length budget** (`CASCADE_HYBRID_AUX_MAX_CHARS`, default `600`, `0` disables)
  - **Marker matching** (`substring` | `prefix`)
  - Inspect `x-cascade-route` and `x-cascade-node` response headers to trace every decision.
- **External access (`#access`)**: Copy the exact OpenAI base URL (`/v1`), Anthropic base URL (`/`), API endpoint matrix, and ready-to-paste **Claude Code** snippets (`claude-netai-hybrid`, `claude-netai-main`, `claude-netai-aux` aliases), plus reveal/copy `CASCADE_API_KEY`.
- **Diagnostics (`#diagnostics`)**: Inspect direct bindings, `/extraction/v1` backends, parsed Prometheus counters (`/web/metrics`), and raw JSON endpoints (`/health`, `/metrics`).

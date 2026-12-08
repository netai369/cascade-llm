# Cascade LLM — Configuration Reference

Process and container environment variables always take precedence over `.env`, which in turn takes precedence over `CASCADE_CONFIG_FILE` and SQLite defaults.

---

## 1. Standalone, Server & Authentication

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_ENV_FILE` | `.env` | Path to optional `.env` file loaded before Tokio starts |
| `CASCADE_STANDALONE` | `false` | Disables NetAI-Stack sidecar defaults (`GPU_PROVISIONER_URL`, `STACK_HEALTH_URL`, `BILLING_URL`, multimodal probe) and enables standalone theme & auth guards |
| `CASCADE_HOST` | `0.0.0.0` | Listen IP address |
| `CASCADE_PORT` (or `PORT`) | `3000` | Listen port (`docker-compose.yml` maps `${CASCADE_PORT:-3000}:3000`) |
| `CASCADE_HOST_GATEWAY` | `false` (`true` in Compose) | Rewrites `localhost` / `127.0.0.1` / `[::1]` upstream URLs to `host.docker.internal` |
| `CASCADE_ADMIN_USER` | `admin` | Username for console MD5 password login |
| `CASCADE_ADMIN_PASSWORD_MD5` | unset | 32-char MD5 hex digest for console login (mutations fail closed until this or `CASCADE_ADMIN_KEY` is set) |
| `CASCADE_SESSION_TTL_SECS` | `86400` | Admin session cookie (`cascade_admin_session`) lifetime in seconds (clamped `60`–`2592000`) |
| `CASCADE_ADMIN_KEY` | unset | Header secret (`x-cascade-admin-key`) for programmatic admin API calls |
| `CASCADE_API_KEY` | unset | Optional client secret enforced on `/v1/*`, `/models`, `/model`, `/extraction/v1/*`, `/web/extraction/v1/*` when `CASCADE_STANDALONE=true` |
| `CASCADE_PUBLIC_URL` | unset | Canonical external URL displayed in External access & used for notebook callbacks |
| `DOMAIN` | unset | Optional host fallback (`https://$DOMAIN`) when `CASCADE_PUBLIC_URL` is unset |
| `CASCADE_CONFIG_FILE` | unset | Optional declarative YAML file (`cascade_config.yaml`) seeding settings & upstreams |

### `CASCADE_CONFIG_FILE` YAML Schema

Environment variables always override values from this file:

```yaml
standalone: true
admin_user: admin
admin_password_md5: 21232f297a57a5a743894a0e4a801fc3 # used only if CASCADE_ADMIN_PASSWORD_MD5 is unset
admin_key: my-secret                                  # used only if CASCADE_ADMIN_KEY is unset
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

---

## 2. Static Fallbacks & Model Identity

Registry nodes added in the UI or via `PUT /web/api/upstreams/{role}` always take precedence over these static fallback URLs:

| Variable | Default | Purpose |
|---|---|---|
| `LARGE_TEXT_URL` | `http://inference-server:8080/v1/chat/completions` | Static `main` text chat fallback |
| `LARGE_MLLM_URL` | `http://inference-server:8080/v1/chat/completions` | Static `main` multimodal chat fallback |
| `SMALL_MLLM_URL` | `http://auxiliary-server:8080/v1/chat/completions` | Static `auxiliary` fallback |
| `OCR_URL` | `http://ocr-server:8082/v1/chat/completions` | Static `ocr` fallback (OCR discovery enabled only when explicitly set) |
| `INFERENCE_URL` | `http://netai-inference:8080` | Legacy/fallback base inference URL |
| `MULTIMODAL_CAPABILITY_URL` | `http://inference-server:18081/multimodal-capability` | Main model capability probe URL (skipped in standalone mode unless set) |
| `EMBEDDINGS_URL` / `EMBEDDINGS_API_KEY` | `http://embeddings:8801` / unset | Fallback embeddings upstream and optional bearer key |
| `RERANK_URL` / `RERANK_API_KEY` | `http://embeddings:8801` / unset | Fallback reranker upstream and optional bearer key |
| `TTS_URL` / `POCKET_API_KEY` | `http://speech-tts:8800/v1/audio` / unset | Fallback TTS upstream and optional bearer key |
| `STT_URL` / `STT_API_KEY` | `http://speech-stt:5092/v1/audio` / unset | Fallback STT/diarization upstream and optional bearer key |
| `STT_REALTIME_URL` | `ws://speech-stt:5093/v1/realtime` | Realtime STT WebSocket upstream (`/v1/realtime`) |
| `IMAGE_GENERATION_URL` | `http://localhost:8080/v1/images/generations` | Static image generation fallback |
| `VIDEO_GENERATION_URL` | `http://localhost:8080/v1/video/generations` | Static video generation fallback |
| `LLAMA_API_KEY` | unset | Bearer token sent to static local LLM upstreams |
| `CASCADE_MODEL_NAME` | `cascade-hybrid-v1` | Unified model ID advertised on `/v1/models` and stamped into responses |
| `MAIN_MODEL_NAME` / `SMALL_MODEL_NAME` / `OCR_MODEL_NAME` | `Qwythos-9B-v2` / `LFM2.5-2.6B` / `PaddleOCR-VL-1.6` | Fallback model labels (`.env.example` sets `llama3.2` for standalone chat) |
| `TTS_MODEL_NAME` / `STT_MODEL_NAME` / `IMAGE_MODEL_NAME` | `pocket-tts` / `parakeet-tdt-0.6b-v3` / `z-image-turbo` | Fallback audio & image model labels |

---

## 3. Routing, Vision, Extraction, Media & Health

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_ROUTING_STRATEGY` | `round_robin` | Node selection across pools: `round_robin` (weighted) or `least_latency` (EMA) |
| `CASCADE_DEFAULT_ROUTE` | unset | Pin chat traffic to `inference` or `auxiliary` (`""` / `auto` = dynamic) |
| `CASCADE_HYBRID_AUTO` | `false` | Route short plain single-turn prompts to `auxiliary` automatically |
| `CASCADE_HYBRID_AUX_MAX_CHARS` | `600` | Max user prompt chars eligible for hybrid aux routing (`0` disables check) |
| `ROUTER_THRESHOLD` | `0.5` | Complexity score threshold (`0.0`–`1.0`) for `auto` and hybrid paths |
| `CONFIDENCE_THRESHOLD` | `0.7` | Mean logprob confidence threshold before non-streaming small→large reroute |
| `ROUTE_TOOLS_TO_LARGE` | `true` | Force requests with `tools`/`functions` to `main` |
| `MARKER_MODE` | `substring` | System-prompt marker matching: `substring` or `prefix` |
| `LARGE_MODEL_MULTIMODAL` | auto (`true` in standalone) | When `false`, images offload to `auxiliary` or trigger the two-stage vision pre-pass |
| `CASCADE_VISION_PREPASS` | `true` | Enable two-stage vision pre-pass when `LARGE_MODEL_MULTIMODAL=false` and images + tools are sent |
| `CASCADE_FILE_BASE_URL` | `http://netai-librechat:3080` | Base URL for resolving relative `/images/...` paths during image inlining |
| `CASCADE_ALLOW_PRIVATE_IMAGE_URLS` | `false` | Allow outbound image downloader to fetch private/loopback IP URLs (`true`/`false`) |
| `MAX_CONCURRENT_IMAGES` | `4` | Max concurrent outbound image downloads |
| `CASCADE_MAX_OUTPUT_TOKENS` | unset | Hard clamp ceiling for client `max_tokens` before forwarding upstream |
| `CIRCUIT_BREAKER_THRESHOLD` | `5` | Consecutive failures within reset window before opening a backend circuit breaker |
| `CIRCUIT_BREAKER_RESET_SECS` | `60` | Circuit breaker failure window / cooldown in seconds |
| `CASCADE_EXTRACTION_STRATEGY` | `priority` | `/extraction/v1/chat/completions` selection: `priority` or `round_robin` |
| `EXTRACT_CLOUD_URL` / `_MODEL` / `_API_KEY` | unset | Optional cloud backend for `/extraction/v1/chat/completions` |
| `EXTRACT_FALLBACK_URL` | `http://auxiliary-server:8080` | Local fallback URL for `/extraction/v1/chat/completions` |
| `CASCADE_MAIN_CAPABILITIES` / `CASCADE_AUX_CAPABILITIES` | `chat,streaming,tools,vision` / `chat,streaming` | Comma-separated `/v1/models` capability flags |
| `CASCADE_MODEL_CAPABILITIES` | unset | JSON map of per-model capability overrides, e.g. `{"my-model":{"vision":false}}` |
| `CASCADE_MODELS_DENY` | unset | Comma-separated model IDs excluded from `/v1/models` |
| `CASCADE_IMAGE_MODE` | `local_free` | Image routing policy: `local` (strict on-prem), `local_free`, or `free` |
| `POLLINATIONS_TOKEN` / `POLLINATIONS_IMAGE_URL` | unset / `https://image.pollinations.ai` (`https://gen.pollinations.ai/image` when token set) | Optional Pollinations auth token and image endpoint override |
| `HEALTH_CHECK_INTERVAL_SECS` / `_TIMEOUT_SECS` / `_FAILURE_THRESHOLD` | `30` / `5` / `2` | Background upstream health prober interval, timeout (`1`–`30`s), and demotion threshold |

---

## 4. Persistence, Usage Metering & Fair-Share Limits

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_DB` | `/data/cascade.db` (`./cascade.db` if `/data` absent) | SQLite database path for settings, providers, nodes, notebooks, keys, and usage |
| `CASCADE_USAGE_ENABLED` | `true` | Enable SQLite usage ledger recording (`false` disables) |
| `CASCADE_USAGE_RETENTION_DAYS` | `30` | Retention period (days) for delivered or local usage records |
| `CASCADE_USAGE_FLUSH_SECS` | `5` | Billing webhook batch flush interval in seconds |
| `CASCADE_USAGE_MAX_PENDING_ROWS` | `100000` | Max queued undelivered usage rows retained if webhook is unreachable |
| `CASCADE_USAGE_WEBHOOK_URL` / `CASCADE_USAGE_WEBHOOK_KEY` | unset | Optional async usage webhook target URL and bearer/API secret |
| `CASCADE_TENANT_MAX_CONCURRENCY` | `0` (disabled) | Default per-tenant concurrent LLM request cap (`429 Retry-After` on overflow) |
| `CASCADE_TENANT_CONCURRENCY_BY_PLAN` | unset | Plan limits, e.g. `starter=2,professional=4,enterprise=16` |
| `CASCADE_TENANT_QUEUE_WAIT_SECS` | `30` | Bounded queue wait before returning `429 Too Many Requests` |
| `RUST_LOG` | `info` | `tracing_subscriber` filter (e.g. `info`, `cascade_llm=debug`) |

---

## 5. Local Engine, Managed Services & Cloud Notebooks

| Variable | Default | Purpose |
|---|---|---|
| `CASCADE_MODELS_DIR` | auto (`./models/gguf`, `../models/gguf`, `./models`, `~/.cache/llama.cpp`) | Path-separated (`:` Unix, `;` Windows) directories scanned for `.gguf` files (auto-pairs sibling `mmproj`) |
| `CASCADE_LLAMA_SERVER_BIN` | unset | Explicit path to `llama-server` (skips managed download & `PATH` lookup) |
| `CASCADE_LOCAL_DATA_DIR` | `/data/local-engine` or `./.cascade-local` | Storage root for downloaded `llama.cpp`, `uv` Python 3.12, and optional STT/TTS/Image services |
| `CASCADE_ENABLE_SERVICES` | unset | Comma-separated services to install/start on first boot (`stt`, `tts`, `image`, or `all`) |
| `CASCADE_SD_SERVER_BIN` | unset | Explicit path to `stable-diffusion.cpp` `sd-server` binary |
| `HF_TOKEN` | unset | Optional Hugging Face token for gated GGUF search and `llama-server -hf` downloads |
| `CASCADE_HF_API_BASE` | `https://huggingface.co` | Hugging Face API base URL override |
| `CASCADE_LLAMA_RELEASES_URL` | GitHub `ggml-org/llama.cpp` latest release API | Override release metadata URL for managed `llama.cpp` installs |

> **Cloud Notebooks (Kaggle / Colab MCP):** Provider credentials (`username`, `api_key`, `mcp_url`, `rest_url`), weekly free-hour quota (default `30`h for Kaggle), and idle auto-stop (default `900`s) are stored encrypted/server-side in SQLite and managed through the **Cloud notebooks** console view or `PUT /web/api/notebooks/credentials`. Set `CASCADE_PUBLIC_URL` when exposing the gateway so notebook completion/tunnel callbacks can reach it. See [notebooks-mcp.md](notebooks-mcp.md).

---

## 6. Optional NetAI Stack Integrations

Disabled automatically when `CASCADE_STANDALONE=true` unless explicitly set:

| Variable | Purpose |
|---|---|
| `GPU_PROVISIONER_URL` | Base URL for GPU Fleet passthrough (`/web/api/provisioner/*`; non-standalone default `http://netai-gpu-provisioner:8091`) |
| `GPU_PROVISIONER_ADMIN_KEY` | Auth key for GPU provisioner mutations (falls back to `GPU_PROVISIONER_API_KEY`, then `KNOWLEDGE_API_KEY`) |
| `STACK_HEALTH_URL` | Host engine telemetry URL (`/web/api/host-engine/*`; non-standalone default `http://stack-health-api:8083`) |
| `KNOWLEDGE_PROXY_SECRET` | Shared secret (`x-knowledge-proxy-secret`) validating internal proxy requests and billing headers |
| `BILLING_URL` | External user-scoped `nbk_…` personal API key service (non-standalone default `http://billing:8099`) |

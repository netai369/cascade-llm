# AGENTS.md — cascade-llm

Single-binary Rust Axum AI gateway (Rust 2021, multithreaded Tokio, v0.6.0). Runs standalone (built-in Studio, local `llama.cpp` + services, Kaggle/Colab notebooks) or as the central LLM entrypoint for NetAI-Stack-SE. Branch: `main`.

Build & verify: `cargo build`, `cargo test`, `cargo clippy --all-targets`, `cargo fmt --check`, `scripts/smoke.sh <url> --key <k> --all`.

## Architecture

```
client ──► /v1/chat/completions | /v1/messages | /v1/messages/count_tokens
             └─► auth & fair-share gate ─► audio bridge & vision pre-pass ─► inspect_route
                   ├─ headers / CASCADE_DEFAULT_ROUTE pin / body+metadata hints
                   ├─ agent-compression markers (MARKER_MODE) ─────────► auxiliary
                   ├─ doc/OCR payload + active `ocr` node ──────────────► ocr
                   └─ hybrid/adaptive auto or default ──────────────────► main / auxiliary
           /v1/images/generations, /v1/video/generations ─► image role (fallback IMAGE_GENERATION_URL / Pollinations)
           /v1/audio/{speech,transcriptions,diarize}, /v1/realtime (WS) ─► speech / transcription (or TTS_URL / STT_URL / STT_REALTIME_URL)
           /v1/embeddings, /v1/rerank ─► embeddings / rerank roles (or EMBEDDINGS_URL / RERANK_URL)
           /v1/rag/extract ─► rag_worker pool (503 if none); /extraction/v1/chat/completions ─► extraction pool
           /, /web/, /cascade/ ─► embedded SPA console (src/web/app.html) + /web/docs/:name & /web/docs/:lang/:name
```

## Module Map (`src/lib.rs`)

- **Core**: `main.rs` (bootstrap, `.env` load, SQLite restore), `router.rs` (Axum routes, body caps, CSRF, login rate-limit, billing header strip), `config.rs` (`AppConfig`, `CASCADE_CONFIG_FILE` YAML seeds), `state.rs` (`GatewayState`, `inspect_route`, circuit breaker, session cache, SSE normalization, complexity router), `handlers.rs` (chat/admin/provider/settings/docs HTTP handlers), `types.rs` (OpenAI schemas & capability catalog), `db.rs` (SQLite persistence).
- **Routing & Protocols**: `registry.rs` (`UpstreamRegistry` across 10 canonical roles: `main`, `auxiliary`, `ocr`, `extraction`, `rag_worker`, `embeddings`, `rerank`, `transcription`, `speech`, `image`; weighted `round_robin` / `least_latency` EMA; health prober), `anthropic.rs` (`/v1/messages` + `count_tokens` + `claude-*` discovery aliases), `intent_routing.rs`, `language.rs`, `audio_bridge.rs`, `embeddings.rs`, `audio.rs`, `media.rs`, `realtime.rs`.
- **Auth, Fairness & Telemetry**: `auth.rs` (MD5 admin login, `HttpOnly` session cookies, CSRF origin check, per-IP login rate-limit, `CASCADE_API_KEY`), `access.rs` (external access metadata & metered key CRUD), `tenant_limit.rs` (per-tenant concurrency gate `429 Retry-After`), `usage.rs` (SQLite usage ledger + async webhook shipping), `cascade_features.rs` (Prometheus `/metrics` & `/web/metrics`).
- **Local & Cloud Compute**: `local_runtime.rs` (`llama-server` installer/launcher & slot lifecycle), `hardware.rs` (CPU/GPU/VRAM probe), `hf.rs` (local GGUF scanner & Hugging Face search), `services.rs` (supervised Whisper STT, Supertonic 3 TTS, POCKET Z-Image Turbo child processes via `uv` Python 3.12 / `sd-server`), `notebooks.rs` (Kaggle/Colab MCP + REST lifecycle, quota watcher, idle auto-stop), `engine.rs` (`STACK_HEALTH_URL` passthrough), `provisioner.rs` (allowlisted `GPU_PROVISIONER_URL` passthrough).
- **Console & Embedded Docs**: `src/web/app.html` (embedded via `include_str!`; Studio: Chat, Image, Transcribe, Speech; Operate: Overview, HUD Topology, Backends, Local engine, GPU fleet, Cloud notebooks; Supply: Providers, Models; Connect: External access; Configure: Routing, Diagnostics; Support: Help & Docs), `docs/{en,de,fr,it,es}/{guide,help}.md` & `docs/*.md` (embedded in `handlers.rs`).

## Invariants & Conventions

- **Dynamic upstreams**: Registry nodes always take priority over static env fallbacks (`LARGE_TEXT_URL`, `SMALL_MLLM_URL`, etc.), enabling zero-downtime hot swaps. Responses tag `x-cascade-route` and `x-cascade-node`. Health prober runs `/health` for chat/OCR/extraction/RAG nodes and `/v1/models` for audio/image/vector nodes (falling back across 404/405; any HTTP `<500` counts as alive).
- **Provider ⇄ registry sync**: Handled exclusively by `handlers::sync_provider_node` across create, edit, and boot-time restore so disabled providers never reappear in routing pools on restart.
- **Console invariants (`src/web/app.html`)**:
  - Every API request must go through `gw()` / `API.u()` (Caddy serves `/cascade/*` by rewriting to `/web*`; relative `fetch()` URLs break under `/cascade/`).
  - Zero external CDN assets (charts and icons are inline SVG) and never assign `innerHTML` with API, upstream, or doc data — build DOM with `el()` / `textContent` / `renderMarkdownInto()`.
  - Preserve `<!--NETAI_THEME_START-->`..`<!--NETAI_THEME_END-->` and `<!--NETAI_LOGO_START-->`..`<!--NETAI_LOGO_END-->` markers (stripped at serve time when `CASCADE_STANDALONE=true`).
- **Security**: Never serialize bearer tokens, API keys, or MCP credentials unmasked; admin mutations fail closed (`403`) until `CASCADE_ADMIN_PASSWORD_MD5` or `CASCADE_ADMIN_KEY` is set; strip client auth (`authorization`, `cookie`, `x-api-key`, `x-cascade-admin-key`) and hop-by-hop headers before forwarding upstream; strip untrusted `X-Billing-*` / `X-Knowledge-User-Tenant` headers in standalone mode.
- **Deploy / rebuild after code edits**:
  - Standalone host binary: `cargo build --release`, replace binary, restart via `./start.sh`.
  - NetAI-Stack-SE Docker: `scripts/compose-up.sh build llm-gateway && scripts/compose-up.sh up -d --no-deps llm-gateway`.
  - Running processes do not reload code automatically; always `curl` updated endpoints after rebuilding.
- **Tests & metrics**: Keep unit tests inline next to source and black-box HTTP tests in `tests/` (booting `router::build_router` on ephemeral ports). Pre-seed any new backend metric labels in `cascade_features::MetricsRegistry::init`. Keep comments sparse (why, not what).
- **Git workflow**: Always create a dedicated feature branch for the session's work and commit changes only after tests pass.
- **Test discipline**: Never leave failing tests behind; if a test cannot be solved at the moment, stop and explicitly inform the user with the failure details and blocker.

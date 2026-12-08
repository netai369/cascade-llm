**Language:** **English** | [Deutsch](../de/help.md) | [Français](../fr/help.md) | [Italiano](../it/help.md) | [Español](../es/help.md) · **See also:** [User & Admin Guide](guide.md)

# Cascade LLM — Help, FAQ & Troubleshooting

---

## 1. Quick Verification Checklist

After installing or updating Cascade LLM, verify everything in six steps:

1. **Authentication**: Confirm `CASCADE_ADMIN_PASSWORD_MD5` or `CASCADE_ADMIN_KEY` is set in `.env` and you can sign in to `/web/`.
2. **Backend / Provider**: In **Providers** (`#providers`), run **Test connection** and confirm a valid reply; or in **Local engine** (`#engine`), verify your local `llama-server` / Endpoint Services show `running`.
3. **Active roles**: Open **Models** (`#models`), click **Reload**, and check that **Active roles** lists the expected model for `main` (and `auxiliary` / audio / image if used).
4. **Live ping**: Open **HUD Topology** (`#hud`), run a **Send Ping** test on **Main LLM** (and TTS/STT if enabled), and verify `200 OK` with a real answer.
5. **Studio check**: Send a short prompt in **Studio → Chat** (`#chat`) and verify streaming tokens appear cleanly.
6. **CLI smoke suite** *(optional)*: Run `scripts/smoke.sh http://127.0.0.1:3000 --key "$CASCADE_ADMIN_KEY" --all`.

---

## 2. Frequently Asked Questions (FAQ)

**When should I use Providers vs. Backends?**
Use **Providers** (`#providers`) to connect a standard chat API (OpenAI, Anthropic, Gemini, NVIDIA NIM, OpenRouter, Ollama, local `llama.cpp`) for `main` or `auxiliary`. Use **Backends** (`#backends`) when you need multi-node pools with weights, custom paths, or specialized roles (`ocr`, `image`, `embeddings`, `rerank`, `transcription`, `speech`, `extraction`, `rag_worker`).

**How do I switch the model used by a role?**
The **Models** (`#models`) page is read-only telemetry. Change the active model in **Providers** (edit provider model + role), **Backends** (activate/deactivate or add nodes), or **Local engine** (launch another GGUF), then return to **Models** and click **Reload**.

**Where are Studio chat conversations stored?**
In your browser's `localStorage` only. Cascade does not store Studio chat history on the server (only aggregate metering counters if `CASCADE_USAGE_ENABLED=true`).

**Can I run Cascade without a dedicated GPU?**
Yes. You can: (a) run CPU or quantized GGUF models in **Local engine** (`#engine`), (b) enable CPU-only Endpoint Services (Whisper int8 STT, Supertonic 3 int8 TTS, POCKET Z-Image Turbo CPU), (c) connect cloud providers (`#providers`), or (d) launch free GPU notebooks on Kaggle or Colab (`#notebooks`).

**How do I use Claude Code or Anthropic SDKs with Cascade?**
Open **External access** (`#access`) and copy the **Anthropic / Claude Code** environment snippet (`ANTHROPIC_BASE_URL` pointing to Cascade's origin without `/v1`, plus `ANTHROPIC_API_KEY`). Use model IDs `claude-netai-hybrid` (auto routing), `claude-netai-main` (pin `main`), or `claude-netai-aux` (pin `auxiliary`).

**Are API keys and Kaggle/Colab tokens ever sent back to the browser?**
No. Provider keys, node bearer tokens, and notebook credentials are stored server-side in SQLite and returned masked (`****abcd`) or as boolean status flags. Only `CASCADE_API_KEY` has an explicit admin-gated reveal control in **External access**.

**How does `localhost` work when Cascade runs in Docker?**
Inside a Docker container, `127.0.0.1` points to the container itself, not your host machine. Docker Compose sets `CASCADE_HOST_GATEWAY=true`, which rewrites `localhost` / `127.0.0.1` / `[::1]` upstream URLs to `host.docker.internal` automatically.

**I edited source code or pulled updates — why do new routes return 404?**
A running binary or Docker container does not reload code from disk. Rebuild and restart (`cargo build --release` + `./start.sh`, or `docker compose up -d --build`), then `curl` the updated endpoint.

---

## 3. Troubleshooting Common Errors

| Symptom / Error | Likely Cause | Fix |
|---|---|---|
| `"Please enter the full API key, not the masked placeholder"` | A masked value (`***...` / `****abcd`) was pasted into an API key field | Paste the complete, unmasked API key. When editing an existing provider without changing its key, leave the key field blank. |
| API key starts with `Bearer ` | Copied full header value | Safe — Cascade strips a leading `Bearer ` prefix automatically. |
| `401 Unauthorized` on `/v1/*` | `CASCADE_API_KEY` is set in standalone mode and missing/wrong | Pass `Authorization: Bearer $CASCADE_API_KEY` or `x-api-key: $CASCADE_API_KEY`. |
| `403 Forbidden` on admin routes | Neither `CASCADE_ADMIN_PASSWORD_MD5` nor `CASCADE_ADMIN_KEY` is configured, or CSRF origin mismatch | Configure admin credentials in `.env` and restart, send `x-cascade-admin-key`, or sign in via the console login form from the same origin. |
| `404 Not Found` on provider test / chat | Wrong Base URL (e.g. missing `/v1` or extra path) or wrong model ID | Verify provider URL/model ID (use **Load models** discovery in **Providers**). If a new gateway endpoint 404s, rebuild & restart the binary/container. |
| `429 Too Many Requests` | Too many failed console logins from your IP, or tenant hit `CASCADE_TENANT_MAX_CONCURRENCY` | Wait ~60s after failed logins, or respect the `Retry-After` header / raise `CASCADE_TENANT_CONCURRENCY_BY_PLAN`. |
| `503 Service Unavailable` / connection refused | Upstream server is down, demoted by health prober, `rag_worker` missing, or `127.0.0.1` used inside Docker | Check the upstream process, click **Probe all now** in **Backends** (`#backends`), register a `rag_worker` for `/v1/rag/extract`, or switch `127.0.0.1` to `host.docker.internal` in Docker. |
| Local `llama-server` OOM or fails to start | Context window (`-c`) or GPU layers (`-ngl`) exceed VRAM | Lower **Context tokens** (e.g. `4096`) or reduce **GPU layers** (`-ngl`), or pick a smaller GGUF quant (`Q4_K_M`). Check instance logs in `#engine`. |
| POCKET Z-Image service feels slow | CPU-only diffusion (`stable-diffusion.cpp`) | Expected on older CPUs (can take ~2 minutes per step at 256 px). Use a GPU node or `provider: "pollinations"` for fast image generation. |
| Cloud notebook fails to launch or authenticate | Kaggle token does not start with `KGAT_`, wrong MCP URL/OAuth scope, or free quota limit reached | Use a Kaggle `KGAT_` API token (`https://www.kaggle.com/mcp`), verify Colab OAuth token (`https://colaboratory.googleapis.com/mcp`), and check **Free hours & idle auto-stop** in `#notebooks`. |
| HUD ping returns empty text for a reasoning model | Reasoning model spent `max_tokens` inside `reasoning_content` or gateway build predates fallback | Update/rebuild the gateway (current builds extract `reasoning_content` and supply sufficient tokens). |

---

## 4. Console Section Quick Map

| Tab | Hash | What you do there |
|---|---|---|
| **Chat** | `#chat` | Interactive chat UI stored in browser `localStorage` |
| **Image** | `#image` | Generate images via `/v1/images/generations` |
| **Transcribe** | `#transcribe` | Speech-to-text across 100 languages (mic or file upload) |
| **Speech** | `#speech` | Supertonic 3 TTS across 31 languages & multiple voices |
| **Overview** | `#overview` | Health snapshot, per-endpoint counters, fallbacks, routing self-test |
| **HUD Topology** | `#hud` | Live visual routing graph and end-to-end Send Ping tester |
| **Backends** | `#backends` | Register/probe/weight nodes across all 10 roles, set routing strategy |
| **Local engine** | `#engine` | Hardware scan, `llama.cpp` install, Hugging Face GGUF launch, STT/TTS/Image toggles |
| **GPU fleet** | `#fleet` | Optional NetAI GPU provisioner instances, offers, budget & spend |
| **Cloud notebooks** | `#notebooks` | Kaggle & Colab MCP credentials, notebook launch, quota & idle auto-stop |
| **Providers** | `#providers` | Add, test, edit, rotate keys, and discover models for chat providers |
| **Models** | `#models` | Live per-role active models and `/v1/models` capability catalog |
| **External access** | `#access` | Copy OpenAI / Anthropic base URLs, endpoint matrix, and API keys |
| **Routing** | `#routing` | Tune thresholds, default route, hybrid auto routing, and markers |
| **Diagnostics** | `#diagnostics` | Direct bindings, `/extraction/v1` pool, Prometheus metrics, raw links |
| **Help & Docs** | `#help` | Built-in multilingual documentation, FAQ, and technical references |

---

## 5. Technical References

- [Configuration Reference (All Env Vars & YAML Schema)](../configuration.md)
- [Routing & Reasoning Settings](../routing-settings.md)
- [Dynamic Upstreams & Node Management](../dynamic-upstreams.md)
- [Anthropic Messages API Compatibility](../anthropic-api.md)
- [Kaggle & Colab Notebook Backends (MCP)](../notebooks-mcp.md)
- [Native macOS Inference Setup](../native-macos-gateway.md)

# Cascade LLM — Setup Manual (User & Admin)

This manual covers day-to-day setup for the Cascade LLM gateway console: how to connect model providers, how to add backend nodes, how to configure cloud notebooks (Google Colab / Kaggle), how to use the Models catalog, and how to verify routing with HUD Topology.

> Console location: open the gateway root (`/`, `/web/`, or `/cascade/` in a proxied deployment). The navigation is the left sidebar.

---

## 1) Providers vs. Backends (important difference)

These two areas look similar but serve different purposes.

### Providers (`#providers`)
- **What it is:** A managed, user-friendly way to register a hosted or local *LLM provider* for the gateway’s **main/auxiliary chat roles**.
- **Use it for:** NVIDIA NIM, OpenRouter, OpenAI, Anthropic, Gemini, Pollinations, or a local OpenAI-compatible endpoint you want to use as main/aux.
- **What happens on save:** The gateway validates the provider (test call), stores it, and reconciles/syncs it into the routing pool for the selected role (`main` or `auxiliary`).
- **Key handling:** API keys are stored server-side. The UI shows masked status only. When editing, leaving the key field blank keeps the existing stored key. When testing, the UI also reuses the stored key if you didn’t type a new one.
- **Best for:** Normal chat model setup and quick role switching.

### Backends / Add upstream node (`#backends`)
- **What it is:** Low-level upstream node registry for *any supported role/pool* (main, auxiliary, ocr, image, rag_worker, embeddings, rerank, speech, transcription, etc., depending on deployment).
- **Use it for:** Direct node registration, custom/internal endpoints, non-chat roles, multi-node pools, weights/priorities, and manual operational control.
- **What happens on save:** A node is upserted into the registry pool for the chosen role. Routing picks healthy registry nodes first (static config is fallback).
- **Key handling:** Bearer/token is stored as part of the node config (masked in listings). 
- **Best for:** Advanced routing, specialized roles (OCR/image/embeddings/rerank/audio), or when you need exact node-level control.

**Rule of thumb:** 
- Want to “add an LLM provider for chat”? Use **Providers**.
- Want to “add a specific upstream node/pool for a role (including non-chat)”? Use **Backends**.

---

## 2) Step-by-step API setup (Providers)

Open **Providers** in the sidebar (`#providers`), click **Add provider**, fill the form, then **Test connection** and **Save**.

### Common fields
- **Name:** Friendly label (e.g., `NVIDIA Main`).
- **Provider type:** Select the matching type (affects base URL defaults/normalization).
- **Base URL:** API base URL (the gateway normalizes common suffixes like `/chat/completions`).
- **API key:** Paste the full key. (Do **not** paste a masked placeholder like `***abcd`; the server will reject masked placeholders. A pasted `Bearer ...` prefix is accepted/stripped.)
- **Models:** One or more model IDs (comma/newline separated in the UI).
- **Use as:** `main` or `auxiliary` (chat role).
- **Enabled:** On/off.

### A. NVIDIA NIM
1. Go to **Providers → Add provider**.
2. **Provider type:** `nvidia_nim` (or the NVIDIA/NIM option shown).
3. **Base URL:** `https://integrate.api.nvidia.com/v1` (default NIM OpenAI-compatible base).
4. **API key:** your NVIDIA API key (full key).
5. **Models:** e.g. `meta/llama-3.1-8b-instruct` (use the exact NIM model id you have access to).
6. **Use as:** `main` (or `auxiliary`).
7. Click **Test connection** (should return a short answer). Then **Save**.
8. Verify in **HUD Topology** (see section 6) and/or **Models**.

**Troubleshooting:** 401/403 = bad key or no model access; 404 = wrong base URL/model id; timeout = network/provider issue.

### B. OpenRouter
1. **Provider type:** `openrouter`.
2. **Base URL:** `https://openrouter.ai/api/v1`.
3. **API key:** your OpenRouter key.
4. **Models:** e.g. `openai/gpt-4o-mini`, `anthropic/claude-3.5-sonnet` (OpenRouter model IDs).
5. **Use as:** `main` or `auxiliary`. Test → Save.

### C. OpenAI
1. **Provider type:** `openai`.
2. **Base URL:** `https://api.openai.com/v1`.
3. **API key:** your OpenAI API key.
4. **Models:** e.g. `gpt-4o-mini`.
5. **Use as:** `main` or `auxiliary`. Test → Save.

### D. Anthropic
1. **Provider type:** `anthropic`.
2. **Base URL:** `https://api.anthropic.com` (gateway handles provider-specific wiring).
3. **API key:** your Anthropic API key.
4. **Models:** e.g. `claude-3-5-sonnet-latest` (exact available model id).
5. **Use as:** `main` or `auxiliary`. Test → Save.

### E. Gemini
1. **Provider type:** `gemini`.
2. **Base URL:** the Gemini API base configured for the provider type (use the default shown in the form unless you have a specific endpoint).
3. **API key:** your Google AI/Gemini API key.
4. **Models:** e.g. `gemini-1.5-flash` (exact model id).
5. **Use as:** `main` or `auxiliary`. Test → Save.

### F. Pollinations
1. **Provider type:** `pollinations`.
2. **Base URL:** Pollinations endpoint (use the default shown; Pollinations is OpenAI-compatible for text and has image support via the gateway adapter).
3. **API key:** optional/depending on the endpoint configuration (leave blank if not required).
4. **Models:** e.g. `openai` or the specific Pollinations model id.
5. **Use as:** typically `main` or `auxiliary` for text. Test → Save.

### G. Local llama.cpp (OpenAI-compatible server)
1. Start your local server (example): `llama-server -m model.gguf --host 0.0.0.0 --port 8080` (or your preferred llama.cpp server mode).
2. In **Providers → Add provider**:
   - **Provider type:** `local` / `openai_compatible` (choose the local/custom OpenAI-compatible option).
   - **Base URL:** `http://host.docker.internal:8080/v1` (from inside Docker) or `http://127.0.0.1:8080/v1` (native/local). Use the address reachable *from the gateway container*.
   - **API key:** usually none (leave blank) unless you fronted it with auth.
   - **Models:** the model name your server exposes (often `default` or the served model id).
   - **Use as:** `main` or `auxiliary`.
3. Test → Save.

**Docker note:** If the gateway runs in Docker, `127.0.0.1` points to the container itself, not your host. Use `host.docker.internal` or the host LAN IP.

---

## 3) Step-by-step Cloud Notebooks setup

Open **Cloud notebooks** in the sidebar (`#notebooks`). This section manages server-side credentials and managed notebook runtimes (start/stop, quota, idle auto-stop). Secrets are stored server-side; the UI shows masked status only.

### A. Google Colab MCP
Colab uses an MCP endpoint with Google OAuth.

1. In **Cloud notebooks → Provider credentials → Google Colab**:
   - **MCP server URL:** `https://colaboratory.googleapis.com/mcp`
   - **OAuth scope:** `https://www.googleapis.com/auth/colaboratory`
   - **Execution-mode allowlist:** keep `auto` (recommended) unless you need to restrict modes.
2. Provide the required OAuth credential/token as prompted by the deployment (server-side). The UI will not echo secrets back.
3. Click **Save Colab credentials**.
4. Use **Start runtime** / instance controls (and the **MCP smoke** / launch actions where available) to verify the notebook runtime can execute.
5. When finished, **Stop** the runtime to avoid idle cost/quota usage (idle auto-stop is also available).

**Notes:**
- If the MCP URL/scope are wrong, launch/smoke will fail with auth or endpoint errors.
- The allowlist controls which execution modes are permitted; `auto` is the safe default.

### B. Kaggle MCP
Kaggle uses an MCP endpoint with a Kaggle API token.

1. Create a Kaggle API token in your Kaggle account settings (token typically starts with `KGAT_`).
2. In **Cloud notebooks → Provider credentials → Kaggle**:
   - **MCP server URL:** `https://www.kaggle.com/mcp`
   - **API token:** paste the full `KGAT_...` token.
   - **Allowed notebook slug:** (optional) restrict which notebook may be used.
   - **Max runtime / idle auto-stop:** set quota/guardrails as needed.
3. Click **Save Kaggle credentials**.
4. Start a runtime / run an MCP smoke test to confirm access.
5. Stop runtimes when done.

**Security:** Treat `KGAT_` tokens as secrets. Only paste the full token into the credential field (never a masked placeholder).

---

## 4) Models page (`#models`)

The **Models** page is an **active/available catalog view** — it shows:
- **Active roles:** the model actually responding for each role (probed live from the role’s endpoint). This is the source of truth for “what is currently serving this role”.
- **Advertised models:** the list the gateway advertises on `/v1/models` (the discovery surface clients pick from).

### How to switch the model for a role
You do **not** switch the active role model on the Models page itself. Change it via the configuration that feeds the role:
1. **Providers (`#providers`):** set a provider’s **Use as** (main/auxiliary), enable it, and set its model list / preferred model. This is the normal way for chat roles.
2. **Backends (`#backends`):** add/enable/disable nodes for a role, adjust priority/weight, or point a role at a specific upstream. This is the node-level way (and the way for non-chat roles).
3. **Local Engine (`#engine`):** if you use the built-in/local engine, select/load the model there; the engine exposes roles locally.

After changes, return to **Models** and click **Reload** (and/or check **Active roles**) to confirm the active model/endpoint.

---

## 5) HUD Topology live ping (`#hud`)

**HUD Topology** gives a live, visual ping of the routing graph.
- Click a node/endpoint to run a real request (“live ping”).
- It shows status (OK/error), latency, the actual route/header, and the answer preview.
- For chat/extraction pings, the gateway sends a small prompt and expects a short reply. Reasoning models (which may emit `reasoning_content`/`reasoning` before or instead of `content`, and may need more tokens) are supported by the ping.

**How to use it:**
1. Open **HUD Topology**.
2. Click the target node (main/aux/extraction/etc.).
3. Confirm **200 OK**, a sensible latency, and a real answer (not raw truncated JSON).
4. If a ping fails, check the related Provider/Backend config, API key, base URL, and the Diagnostics/Logs.

---

## 6) Quick verification checklist
- Provider saved and **Test connection** succeeds.
- **Models → Active roles** shows the expected model for the role.
- **HUD Topology** live ping returns `200 OK` with an answer.
- For notebooks: credentials saved (masked), MCP smoke/start succeeds, runtime stopped when idle.

## 7) Common issues
- **“Please enter the full API key, not the masked placeholder”** — you pasted a masked value (`***…`). Paste the real key.
- **Key starts with `Bearer `** — accepted; the gateway strips the prefix.
- **401/403** — wrong/missing key or no access to the model.
- **404** — wrong base URL or model id.
- **Connection error from Docker** — `127.0.0.1` is the container; use `host.docker.internal` / reachable host IP.
- **Cloud notebooks auth fails** — verify MCP URL, OAuth scope (Colab), or `KGAT_` token (Kaggle) and that the credential was saved server-side.
- **HUD ping shows odd output for reasoning models** — ensure you’re on a build with the reasoning-content fallback and sufficient max_tokens (this release). Rebuild/redeploy the gateway image after source changes.

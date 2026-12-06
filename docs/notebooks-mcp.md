# Kaggle & Colab Notebook Backends (MCP)

Cascade can turn free GPU notebooks on **Kaggle** and **Google Colab** into
ordinary upstream nodes. A notebook is launched through an **MCP** (Model
Context Protocol) server, an inference server is started inside it, its public
endpoint is discovered and health-checked, and the endpoint is registered into
the normal upstream registry — with the role you choose (`main`, `auxiliary`,
`ocr`, `embeddings`, …). A quota watcher tracks free GPU hours and stops
notebooks before the provider's free tier is exhausted.

This document covers:

- the Kaggle and Colab MCP adapters,
- automatic notebook hosting and its lifecycle,
- role assignment and pooling,
- the free-hours quota watcher and auto-stop policy,
- the complete `/web/api/notebooks*` API.

The notebook manager is optional. It is disabled until
`CASCADE_NOTEBOOKS_ENABLED=true` (or `enabled: true` in
`PUT /web/api/notebooks/settings`). All notebook endpoints are admin-only and
accept either `x-cascade-admin-key` or an authenticated admin console session.

---

## How it works

```mermaid
flowchart LR
    UI[Studio / Admin Console] --> API[/web/api/notebooks*]
    API --> NM[Notebook Manager<br/>SQLite state + reconciler]

    NM -->|MCP stdio / HTTP| KM[Kaggle MCP server]
    NM -->|MCP stdio / HTTP| CM[Colab MCP server]

    KM --> KN[Kaggle notebook<br/>GPU runtime]
    CM --> CN[Colab notebook<br/>GPU runtime]

    KN --> IS1[llama.cpp / vLLM /<br/>Whisper / embeddings server]
    CN --> IS2[llama.cpp / vLLM /<br/>Whisper / embeddings server]

    IS1 -->|health + models| NM
    IS2 -->|health + models| NM
    NM -->|register node| REG[Upstream Registry]
    REG --> RT[Gateway Router]
    RT --> V1[/v1/chat/completions<br/>/v1/audio/*<br/>/v1/embeddings ...]

    QW[Free-hours quota watcher] -->|usage, burn rate| NM
    QW -->|warn / stop_new / auto-stop| NM
```

The gateway is an **MCP client**, not an MCP server. It starts each configured
MCP server as a child process (stdio transport) or connects to it over
Streamable HTTP, discovers its tools, and drives the notebook lifecycle through
a small provider adapter. The notebook itself is just a machine that eventually
prints a public OpenAI-compatible endpoint.

The notebook manager never proxies inference traffic itself. Once a notebook is
healthy, it is registered as a regular registry node, so routing, health
probing, latency EMA, circuit breaking, and usage metering behave exactly as
they do for a local GPU or a cloud API.

---

## Requirements

- A running Cascade binary with outbound HTTPS access.
- An MCP server for each provider you want to use:
  - Kaggle: a Kaggle MCP server with notebook/kernel create, start, status,
    logs, and stop tools.
  - Colab: a Colab MCP server with session create, start, status, logs, and
    stop tools.
  - The MCP command is configurable; Cascade does not bundle or require a
    specific vendor package.
- Provider credentials:
  - Kaggle: `KAGGLE_USERNAME` + `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`), and a
    Kaggle account eligible for GPU notebooks.
  - Colab: a Colab session/access token understood by your MCP server.
- Allow outbound access to the provider APIs and to the tunnel host used by
  your templates (for example `trycloudflare.com` or `ngrok.io`).

### Enable the manager

```bash
CASCADE_NOTEBOOKS_ENABLED=true
KAGGLE_MCP_COMMAND=kaggle-mcp
COLAB_MCP_COMMAND=colab-mcp
```

or, at runtime:

```bash
curl -X PUT http://localhost:3000/web/api/notebooks/settings \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "enabled": true,
    "check_secs": 60,
    "mcp_servers": {
      "kaggle": {
        "transport": "stdio",
        "command": "kaggle-mcp",
        "args": [],
        "env": {
          "KAGGLE_USERNAME": "your-user",
          "KAGGLE_KEY": "your-api-key"
        },
        "enabled": true
      },
      "colab": {
        "transport": "stdio",
        "command": "colab-mcp",
        "args": [],
        "env": {
          "COLAB_ACCESS_TOKEN": "your-session-token"
        },
        "enabled": true
      }
    }
  }'
```

Environment variables win over saved settings. A saved `mcp_servers` entry
whose `enabled` flag is `false` is ignored until re-enabled. On `GET`, every
secret (`KAGGLE_KEY`, `KAGGLE_API_TOKEN`, `COLAB_ACCESS_TOKEN`, tokens in
custom headers, and tunnel credentials) is replaced with `"***"`; the API never
returns the underlying value.

> `kaggle-mcp` and `colab-mcp` are placeholders for the MCP server commands you
> install. Point `command`/`args` at the server you trust; Cascade does not ship
> a provider-specific MCP implementation.

### Settings precedence

1. Process environment (`.env` or container environment).
2. Saved notebook settings (`PUT /web/api/notebooks/settings`).
3. Built-in defaults.

`PUT /web/api/notebooks/settings` is a full replacement for the fields it
contains. Omitted fields keep their current value; `null` resets a field to its
default where the field is nullable.

---

## MCP adapter contract

Cascade discovers tools with MCP `tools/list` and maps provider-specific tool
names through its adapter. A custom MCP server must expose the following
capabilities, either with these names or through an adapter you configure:

| Capability | Kaggle adapter calls | Colab adapter calls | Purpose |
|---|---|---|---|
| Create/launch | `create_notebook` | `create_session` | Create a notebook/session with a template, GPU type, and environment |
| Start | `start_notebook` | `start_session` | Start or resume execution |
| Status | `notebook_status` | `session_status` | Report state, GPU, uptime, and provider-reported usage |
| Logs | `notebook_logs` | `session_logs` | Fetch stdout/stderr for bootstrap sentinels and errors |
| Stop | `stop_notebook` | `stop_session` | Gracefully stop the runtime and release the GPU |
| List | `list_notebooks` | `list_sessions` | Reconcile Cascade records after a gateway restart |

If a provider MCP server uses different tool names, point Cascade at an adapter
script that exposes this contract. The adapter can be a thin MCP server that
forwards to the provider server.

### Transport

- `"stdio"` (default): Cascade spawns `command` with `args` and passes `env`.
  Arguments are passed as an array, never through a shell.
- `"http"`: Cascade connects to a Streamable HTTP MCP endpoint. Set `"url"` and
  optional `"headers"`. Header values are treated as secrets.

MCP server startup is lazy: the adapter is started the first time it is needed
and restarted on failure with bounded backoff. `GET /web/api/notebooks/providers`
reports `command_present`, `tool_count`, `last_error`, and the discovered tool
names (without credentials).

---

## Kaggle MCP

The Kaggle adapter is intended for **free GPU notebooks used as temporary
inference nodes**.

- **Launch**: creates a Kaggle notebook/kernel with the requested template and
  GPU accelerator (for example `T4x2` or `P100`), waits for the kernel to start,
  and runs the template's bootstrap cells.
- **Endpoint discovery**: reads the notebook logs for the Cascade ready
  sentinels (see below). Kaggle has no built-in public port forward, so the
  template must open a tunnel (Cloudflare Tunnel, ngrok, or an equivalent).
- **Status**: combines MCP status with an HTTP health probe. A provider-side
  timeout or kernel shutdown is treated as a normal stop, not a gateway error.
- **Stop**: calls `stop_notebook`, verifies the session is gone, then removes
  the registry node.
- **Quota**: Kaggle's free GPU allowance is account-scoped and typically
  expressed in GPU hours per week. Set the budget explicitly through
  `/web/api/notebooks/quota`; do not rely on a hard-coded value. Kaggle
  session length limits also apply, so a notebook may expire before its
  configured quota does. Cascade records that as `expired`, not `failed`.

Typical configuration:

```json
{
  "provider": "kaggle",
  "role": "main",
  "template": "llama-cpp",
  "gpu": "T4x2",
  "model": "bartowski/Qwen2.5-7B-Instruct-GGUF",
  "auto_stop": true,
  "quota_hours": 8
}
```

Kaggle notebooks are a good fit for `main`, `auxiliary`, `transcription`,
`embeddings`, and `image` roles when latency is not critical. They are a poor
fit for strict real-time workloads or anything that must survive a provider
preemption.

---

## Colab MCP

The Colab adapter targets a **Colab runtime/session** rather than a Kaggle
kernel.

- **Launch**: creates or attaches to a Colab session with the requested
  accelerator (`T4`, `L4`, `A100`, subject to availability) and runs the
  template cells.
- **Endpoint discovery**: Colab templates normally use the same tunnel
  sentinel contract as Kaggle. If your MCP server can expose a runtime port
  directly, set `public_url_template` or return the URL from the adapter.
- **Auth**: Colab's browser-oriented login flow is owned by the MCP server.
  Cascade only receives a token via `env` or `headers` and passes it through.
- **Status and reconnects**: free Colab runtimes can disconnect when idle or
  when the provider reclaims capacity. The reconciler marks the node
  `degraded`, removes it from routing (the circuit breaker may do this first),
  and restarts it if `auto_restart` is enabled.
- **Quota**: Colab's free tier is dynamic and is not a fixed number of hours.
  Configure a conservative `free_hours` value if you want the watcher to
  enforce a personal budget; leave it `null` to use only session-level
  `quota_hours` and burn-rate warnings.

Colab is best used for `auxiliary`, `ocr`, `embeddings`, `rerank`, and
experimentation. Long-lived `main` traffic should be pinned to a more stable
backend or pooled with local nodes.

---

## Notebook templates and bootstrap contract

A template is a small, provider-agnostic description of what to install and
what to run. Built-in templates:

| Template | Starts | Typical roles | Notes |
|---|---|---|---|
| `llama-cpp` | `llama-server` with a GGUF | `main`, `auxiliary` | Fastest path on T4/P100; CPU/GPU offload |
| `vllm` | vLLM OpenAI server | `main`, `auxiliary` | Needs a GPU with enough VRAM for the model |
| `embeddings` | OpenAI-compatible embeddings server | `embeddings` | Small, cheap, long-lived |
| `rerank` | Cross-encoder rerank server | `rerank` | Small, cheap, long-lived |
| `whisper` | Whisper/Sherpa-compatible transcription server | `transcription` | Audio uploads |
| `image` | Diffusion server | `image` | Slow on free GPUs; use for batch jobs |

A template must print these lines to stdout/stderr after the inference server
is healthy and the public URL is known:

```text
CASCADE_READY=1
CASCADE_ENDPOINT=https://example-tunnel.example.com/v1
CASCADE_HEALTH=https://example-tunnel.example.com/health
CASCADE_MODEL=Qwen2.5-7B-Instruct
```

- `CASCADE_ENDPOINT` is the OpenAI-compatible base used to build the registry
  node's `endpoint_url` for the role (`/chat/completions`, `/embeddings`,
  `/audio/transcriptions`, and so on).
- `CASCADE_HEALTH` is optional; when absent, Cascade derives the probe from the
  role (chat roles use `/health`, media/vector roles use `/v1/models`).
- `CASCADE_MODEL` is optional; when present it is stored as the node's model
  alias and advertised through `/v1/models`.
- Bootstrap output is capped and stored for `GET /web/api/notebooks/{id}/logs`.
  Secrets are redacted before storage.

The manager waits up to `boot_timeout_secs` (default `900`) for the sentinels
and a successful health probe. A timeout moves the notebook to `failed` and
stops the runtime unless `keep_on_failure` is set.

### Tunnels

Free notebook providers do not offer stable inbound networking. Use one of:

- **Cloudflare Tunnel** (`cloudflared tunnel --url http://127.0.0.1:8000`)
  for an ephemeral `trycloudflare.com` hostname.
- **ngrok** or a similar tunnel with a reserved domain for a stable URL.
- A provider-specific port-forward tool supported by your MCP server.

Tunnel URLs are discovered from the sentinels. They are stored as node
metadata, are visible only to admins, and are never echoed to inference
clients. The tunnel exposes only the inference port — never the Cascade admin
console, the MCP server, or notebook credentials.

---

## Automatic notebook hosting lifecycle

```text
queued
  └─ launching   MCP create + start
       └─ booting     install, download model, start server, open tunnel
            └─ probing     parse sentinels + health check
                 └─ registering  PUT /web/api/upstreams/{role}
                      └─ running  heartbeat + health + quota accounting
                           ├─ degraded   health failures / provider hiccup
                           ├─ stopping   drain + MCP stop
                           ├─ stopped    node removed, record kept
                           ├─ expired    provider ended the session
                           ├─ quota_blocked  watcher refused or stopped it
                           └─ failed     bootstrap or MCP error
```

### Create

1. Validate provider, role, template, GPU, and quota.
2. Persist a notebook record in SQLite with a generated id
   (`nb_<provider>_<random>`).
3. Ask the MCP adapter to create and start the notebook.
4. Poll status and logs until the ready sentinels appear.
5. Probe the endpoint using the role-aware health policy.
6. Register the node idempotently as `notebook-<provider>-<notebook-id>` with
   `provider` set to the notebook provider. Notebook nodes cost `0` in the
   registry and are tagged as ephemeral.
7. Mark the notebook `running` and start the heartbeat.

### Heartbeat and self-healing

Every `check_secs` (default `60`):

- refresh MCP status and provider-reported usage,
- probe the HTTP health endpoint,
- update the node's latency EMA and health state,
- extend the registry node's TTL if the notebook is alive,
- if the notebook is unreachable but the MCP server reports it running, mark
  `degraded` and retry with bounded backoff,
- if the provider reports it stopped, remove the node and mark `expired`,
- if `auto_restart` is enabled and the failure is recoverable, relaunch the
  same template up to `max_restarts`.

### Stop

`POST /web/api/notebooks/{id}/stop` and the quota watcher share the same
sequence:

1. Mark the notebook `stopping` so no new registrations happen.
2. Deactivate the registry node (`POST /api/v1/inference-nodes/{id}/deactivate`)
   so in-flight sessions drain while new traffic goes elsewhere.
3. Wait `drain_secs` (default `10`), then call the MCP stop tool.
4. Verify the session is gone; retry stop up to `stop_retries` (default `3`).
5. Delete the registry node and record final usage.
6. Mark `stopped` (or `failed` with the provider error).

`DELETE /web/api/notebooks/{id}` performs the same sequence and then removes
the notebook record. `?force=true` skips the graceful drain and retries.

### Reconcile after a gateway restart

On boot, and on `POST /web/api/notebooks/reconcile`, Cascade:

- lists live provider notebooks through MCP `list_notebooks` / `list_sessions`,
- matches them to saved records by notebook id,
- re-registers healthy notebooks whose registry nodes disappeared,
- marks records `stopped`/`expired` when the provider has no matching session,
- removes orphan registry nodes tagged with a notebook provider but with no
  live record.

This makes a gateway restart non-destructive: running free notebooks come back
into the pool without relaunching or losing GPU hours.

---

## Role assignment

Every notebook has exactly one role. The role determines which gateway routes
can select it and which health probe is used.

| Role | Routes served | Recommended template | Why |
|---|---|---|---|
| `main` | `/v1/chat/completions`, `/v1/messages` | `llama-cpp`, `vllm` | General chat and tools |
| `auxiliary` | short/simple chat, compression, vision fallback | `llama-cpp` | Cheap, fast small models |
| `ocr` | document/vision parsing | `llama-cpp`, `vllm` | VLM/OCR model |
| `extraction` | `/extraction/v1/chat/completions` | `llama-cpp`, `vllm` | Structured extraction |
| `rag_worker` | `/v1/rag/extract` | `vllm` | RAG jobs |
| `embeddings` | `/v1/embeddings` | `embeddings` | Vector embeddings |
| `rerank` | `/v1/rerank` | `rerank` | Cross-encoder reranking |
| `transcription` | `/v1/audio/transcriptions` | `whisper` | Speech-to-text |
| `speech` | `/v1/audio/speech` | `tts` (if available) | Text-to-speech |
| `image` | `/v1/images/generations` | `image` | Image generation |

Role aliases are normalized exactly like the upstream API:
`inference` → `main`, `aux` → `auxiliary`, `vision` → `ocr`, `stt` →
`transcription`, `tts` → `speech`, `embedding` → `embeddings`, `img` →
`image`, `rag` → `rag_worker`, `reranker` → `rerank`.

### Reassign a running notebook

```bash
curl -X POST http://localhost:3000/web/api/notebooks/nb_kaggle_abc123/assign \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"role":"auxiliary","weight":2,"model":"Qwen2.5-3B-Instruct"}'
```

Reassignment is atomic:

1. The old registry node is deactivated and removed.
2. The notebook's role and model alias are updated.
3. A new node is registered under the new role.
4. The endpoint URL and health URL are unchanged.

`weight` controls weighted round-robin (default `1`). `max_context_length` is
optional and is copied to the node. To pool several notebooks behind one role,
create or assign each one to that role; routing and health checking treat them
as a normal pool.

A notebook cannot serve two roles at once. If you need the same GPU for chat
and embeddings, run two notebooks or point the role at a second process.

---

## Free-hours quota watcher and auto-stop

Free GPU tiers are finite and provider-specific. The quota watcher prevents the
worst outcome — a notebook silently burning the last of your allowance after
you have stopped paying attention.

### What is tracked

Each quota record is keyed by `provider` + `account` and contains:

| Field | Meaning |
|---|---|
| `free_hours` | Budget for the current period; `null` means unmanaged |
| `period` | `week`, `month`, `day`, or `dynamic` |
| `period_start` / `period_end` | Current provider window |
| `used_hours` | Hours reported by the provider, or estimated from wall clock |
| `reserved_hours` | Hours reserved by running notebooks (`quota_hours` sum) |
| `remaining_hours` | `max(0, free_hours - used_hours - reserved_hours)` |
| `source` | `reported`, `estimated`, or `manual` |
| `last_checked` | Last successful refresh |

`used_hours` uses the larger of:

- the provider-reported usage from the MCP status tool, and
- Cascade's own estimate based on notebook start/stop timestamps.

The estimate protects against MCP servers that do not expose billing data. It
also means a clock skew or a forgotten stale record can over-count, so manual
correction is available through `PUT /web/api/notebooks/quota`.

### Burn rate and projections

On each check the watcher computes:

```text
burn_rate       = used_hours / elapsed_hours_since_period_start
projected_usage = used_hours + burn_rate * hours_until_period_end
```

If `projected_usage` exceeds `free_hours - safety_margin_hours`, the watcher
emits a warning even when current usage is below the warn threshold. This
catches fast-burning notebooks early.

### Thresholds and policies

Default policy:

| Threshold | Default | Action |
|---|---|---|
| Warn | `80%` of `free_hours` | Emit `notebook.quota.warning`; show a banner in the console |
| Stop new | `90%` | Refuse new notebook launches with `409 quota_blocked` |
| Auto-stop | `95%` | Drain and stop all running notebooks for that provider/account |
| Hard stop | `100%` (minus safety margin) | Immediate stop, no drain; repeated until confirmed |

Policies are configurable:

```json
{
  "quota": {
    "enabled": true,
    "check_secs": 60,
    "warn_percent": 80,
    "stop_new_percent": 90,
    "auto_stop_percent": 95,
    "safety_margin_hours": 1.0,
    "auto_stop": true,
    "stop_new_at_limit": true,
    "providers": {
      "kaggle": {
        "free_hours": 30,
        "period": "week",
        "period_reset": "monday 00:00 UTC"
      },
      "colab": {
        "free_hours": null,
        "period": "dynamic"
      }
    }
  }
}
```

Set `auto_stop` to `false` to receive warnings only. Setting `free_hours` to
`null` disables enforcement for that provider while still tracking usage. The
`CASCADE_NOTEBOOK_QUOTA_HOURS` environment variable seeds the default budget
for providers that do not have an explicit quota record.

### Auto-stop sequence

When the auto-stop threshold is crossed:

1. Mark the provider/account `quota_blocked` and stop accepting launches.
2. For each running notebook, in ascending `remaining_hours` order:
   - deactivate its registry node,
   - wait `drain_secs`,
   - call MCP stop,
   - verify and retry,
   - remove the node and finalize usage.
3. Recompute usage after each stop. Stop immediately if usage is already at or
   above the hard limit.
4. Emit `notebook.quota.autostopped` with the notebook ids and final hours.
5. Keep the `quota_blocked` state until the provider period resets or an admin
   calls `POST /web/api/notebooks/quota/reset`.

Auto-stop is idempotent: repeated watcher ticks do not re-stop a notebook that
is already `stopping` or `stopped`. If an MCP stop fails, the notebook stays
`degraded` with `last_error`, the node remains deactivated, and the watcher
retries with backoff.

### Multiple accounts

Use one quota record per provider/account and give each MCP server a stable
`account` label in settings. The watcher never sums unrelated accounts, and the
`quota` block on a notebook reports the account that owns it.

### Manual correction and reset

```bash
# Inspect all quota records
curl http://localhost:3000/web/api/notebooks/quota \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"

# Correct usage, or change the budget/period
curl -X PUT http://localhost:3000/web/api/notebooks/quota \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"provider":"kaggle","account":"default","free_hours":30,"used_hours":12.5}'

# Provider period rolled over; clear usage and unblock launches
curl -X POST http://localhost:3000/web/api/notebooks/quota/reset \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"provider":"kaggle","account":"default"}'
```

`quota/reset` only clears accounting and the blocked flag. It never bypasses a
provider's own limit and never starts a notebook.

---

## API reference

All endpoints require admin authentication:

- `x-cascade-admin-key: <CASCADE_ADMIN_KEY>`, or
- an authenticated `cascade_admin_session` cookie (with same-origin CSRF
  checks on mutations).

`/web/api/notebooks*` is mirrored at `/api/notebooks*` for deployments behind
Caddy's `/cascade/* → /web*` rewrite. `GET` responses never contain provider
secrets, MCP environment values, tunnel tokens, or notebook access tokens.

### Notebook object

```json
{
  "id": "nb_kaggle_01J8Z9K4",
  "provider": "kaggle",
  "account": "default",
  "role": "main",
  "state": "running",
  "template": "llama-cpp",
  "gpu": "T4x2",
  "model": "Qwen2.5-7B-Instruct",
  "endpoint_url": "https://example.trycloudflare.com/v1/chat/completions",
  "health_url": "https://example.trycloudflare.com/health",
  "node_id": "notebook-kaggle-01J8Z9K4",
  "weight": 1,
  "auto_stop": true,
  "auto_restart": true,
  "created_at": "2026-12-06T10:00:00Z",
  "started_at": "2026-12-06T10:01:10Z",
  "expires_at": "2026-12-06T18:01:10Z",
  "last_health_at": "2026-12-06T10:05:00Z",
  "quota": {
    "used_hours": 1.2,
    "reserved_hours": 8.0,
    "free_hours": 30.0,
    "remaining_hours": 20.8,
    "percent": 4.0
  },
  "last_error": null
}
```

### Endpoint summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/web/api/notebooks` | List notebooks (`?provider=`, `?role=`, `?state=`) |
| `POST` | `/web/api/notebooks` | Launch a notebook |
| `GET` | `/web/api/notebooks/{id}` | Notebook detail |
| `DELETE` | `/web/api/notebooks/{id}` | Stop and remove (`?force=true`) |
| `POST` | `/web/api/notebooks/{id}/start` | Start a stopped notebook |
| `POST` | `/web/api/notebooks/{id}/stop` | Graceful stop |
| `POST` | `/web/api/notebooks/{id}/restart` | Stop then start |
| `POST` | `/web/api/notebooks/{id}/assign` | Change role/weight/model |
| `POST` | `/web/api/notebooks/{id}/probe` | Force health + model probe |
| `GET` | `/web/api/notebooks/{id}/logs` | Bootstrap/runtime logs (`?tail=200`) |
| `GET` | `/web/api/notebooks/providers` | MCP server, account, and tool status |
| `GET` | `/web/api/notebooks/settings` | Read notebook settings (secrets masked) |
| `PUT` | `/web/api/notebooks/settings` | Update settings/MCP servers |
| `GET` | `/web/api/notebooks/quota` | Quota records |
| `PUT` | `/web/api/notebooks/quota` | Correct usage or change budgets |
| `POST` | `/web/api/notebooks/quota/reset` | Reset a provider period/blocked flag |
| `POST` | `/web/api/notebooks/reconcile` | Reconcile records with live provider sessions |

### Create a notebook

```http
POST /web/api/notebooks
x-cascade-admin-key: <ADMIN_KEY>
Content-Type: application/json
```

```json
{
  "provider": "kaggle",
  "role": "main",
  "template": "llama-cpp",
  "gpu": "T4x2",
  "model": "bartowski/Qwen2.5-7B-Instruct-GGUF",
  "weight": 1,
  "auto_stop": true,
  "auto_restart": true,
  "quota_hours": 8,
  "boot_timeout_secs": 900,
  "env": {
    "LLAMA_CTX": "8192"
  }
}
```

| Field | Required | Default | Notes |
|---|---|---|---|
| `provider` | yes | — | `kaggle` or `colab` |
| `role` | yes | — | One of the 10 upstream roles or an alias |
| `template` | no | `llama-cpp` | Built-in template id or a template object |
| `gpu` | no | provider default | Provider accelerator name |
| `model` | no | template default | HF repo id or GGUF repo id |
| `weight` | no | `1` | Registry weight |
| `auto_stop` | no | `true` | Allow the quota watcher to stop this notebook |
| `auto_restart` | no | `true` | Relaunch on recoverable failure |
| `quota_hours` | no | unset | Per-notebook cap; also contributes to `reserved_hours` |
| `boot_timeout_secs` | no | `900` | Sentinel + health deadline |
| `keep_on_failure` | no | `false` | Leave the runtime up after a failed bootstrap |
| `account` | no | `default` | Quota/account label |
| `env` | no | `{}` | Template variables; masked on read |

Returns `202 Accepted`:

```json
{
  "status": "ok",
  "notebook": {
    "id": "nb_kaggle_01J8Z9K4",
    "state": "queued",
    "provider": "kaggle",
    "role": "main"
  }
}
```

Errors:

| Status | Code | Meaning |
|---|---|---|
| `400` | `invalid_role` / `invalid_template` | Unknown role or template |
| `403` | `admin_required` | Missing/invalid admin auth |
| `409` | `quota_blocked` | Free-hours budget reached or launch blocked |
| `409` | `mcp_unavailable` | Provider MCP server cannot be started |
| `502` | `provider_error` | Provider rejected the launch |

### List and inspect

```bash
curl "http://localhost:3000/web/api/notebooks?provider=kaggle&state=running" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"

curl "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

The list response is `{"status":"ok","notebooks":[...]}`. It is ordered by
`created_at` descending and includes quota summaries, but not logs or secrets.

### Start, stop, restart

```bash
curl -X POST "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4/stop" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"

curl -X POST "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4/start" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"

curl -X POST "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4/restart" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

`start` on a `running` notebook returns `409 already_running`. `stop` on a
`stopped` notebook is idempotent and returns `200`. `restart` runs the full stop
sequence (including drain) before starting again.

### Assign a role

```bash
curl -X POST "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4/assign" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"role":"auxiliary","weight":2,"model":"Qwen2.5-3B-Instruct","max_context_length":32768}'
```

`role` is required; `weight`, `model`, and `max_context_length` are optional.
The registry node is moved atomically; if the new role is rejected, the old
node remains active.

### Probe and logs

```bash
curl -X POST "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4/probe" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"

# {"status":"ok","healthy":true,"latency_ms":412,"models":["Qwen2.5-7B-Instruct"]}

curl "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4/logs?tail=200" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

Logs are the last `tail` lines (default `200`, max `2000`) after secret
redaction. Bootstrap sentinels are included, which makes endpoint-discovery
failures debuggable.

### Delete

```bash
curl -X DELETE "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"

# Skip graceful drain and retries
curl -X DELETE "http://localhost:3000/web/api/notebooks/nb_kaggle_01J8Z9K4?force=true" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

Deletion stops the runtime, removes the registry node, and removes the record.
If the provider stop fails, the record is kept in `failed` with `last_error` so
it remains visible and retryable.

### Provider status

```bash
curl "http://localhost:3000/web/api/notebooks/providers" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

```json
{
  "status": "ok",
  "providers": [
    {
      "provider": "kaggle",
      "account": "default",
      "enabled": true,
      "transport": "stdio",
      "command_present": true,
      "tool_count": 6,
      "tools": ["create_notebook", "start_notebook", "notebook_status", "notebook_logs", "stop_notebook", "list_notebooks"],
      "last_error": null
    },
    {
      "provider": "colab",
      "account": "default",
      "enabled": true,
      "transport": "stdio",
      "command_present": false,
      "tool_count": 0,
      "last_error": "command not found: colab-mcp"
    }
  ]
}
```

### Settings

```bash
curl "http://localhost:3000/web/api/notebooks/settings" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

`GET` returns the effective settings with all secret values replaced by
`"***"`. `PUT` accepts a partial object:

```json
{
  "enabled": true,
  "check_secs": 60,
  "drain_secs": 10,
  "stop_retries": 3,
  "max_restarts": 2,
  "mcp_servers": {
    "kaggle": {
      "transport": "stdio",
      "command": "kaggle-mcp",
      "args": [],
      "env": {"KAGGLE_USERNAME": "your-user", "KAGGLE_KEY": "***"}
    }
  },
  "quota": {
    "enabled": true,
    "warn_percent": 80,
    "stop_new_percent": 90,
    "auto_stop_percent": 95,
    "auto_stop": true
  }
}
```

To keep an existing secret, omit it or send `"***"`. Sending an empty string
clears it.

### Quota

```bash
curl "http://localhost:3000/web/api/notebooks/quota" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

```json
{
  "status": "ok",
  "quota": [
    {
      "provider": "kaggle",
      "account": "default",
      "free_hours": 30.0,
      "period": "week",
      "period_start": "2026-12-01T00:00:00Z",
      "period_end": "2026-12-08T00:00:00Z",
      "used_hours": 12.5,
      "reserved_hours": 8.0,
      "remaining_hours": 9.5,
      "percent": 41.7,
      "burn_rate_hours_per_hour": 1.0,
      "projected_hours": 28.0,
      "blocked": false,
      "source": "reported",
      "last_checked": "2026-12-06T10:05:00Z"
    }
  ]
}
```

`PUT /web/api/notebooks/quota` accepts a single record or an array:

```json
{
  "provider": "kaggle",
  "account": "default",
  "free_hours": 30,
  "period": "week",
  "used_hours": 12.5,
  "source": "manual"
}
```

`POST /web/api/notebooks/quota/reset` accepts the same provider/account pair
and clears `used_hours`, `reserved_hours`, `blocked`, and the period window.

### Reconcile

```bash
curl -X POST "http://localhost:3000/web/api/notebooks/reconcile" \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

Returns a summary of `adopted`, `reregistered`, `removed_nodes`, and `expired`
notebooks. Safe to call at any time; it is also run automatically at boot.

---

## Studio and console workflow

The **Notebooks** area in the console is a thin front end over this API:

1. Open **Notebooks** and confirm both MCP providers report `command_present`.
2. Choose **Kaggle** or **Colab**, a template, a GPU, and a role.
3. Press **Launch**. The card shows the lifecycle state, live logs, and the
   bootstrap progress.
4. When the state reaches `running`, the role's active-model view and the
   Backends section show the new node. Send a test prompt from **Studio**.
5. Use **Assign role** to move the notebook between `main`, `auxiliary`, and
   the other roles without relaunching.
6. Watch the quota meter. It shows used, reserved, and remaining hours, plus a
   burn-rate projection for the current period.
7. **Stop** drains the node and releases the GPU. **Delete** also removes the
   saved record.

The console never displays provider keys, MCP environment values, or tunnel
credentials. A launched notebook's endpoint is shown because it is needed for
debugging, but it is admin-only and is not part of `/v1/models`.

---

## Security notes

- **Admin-only.** Every `/web/api/notebooks*` route requires admin auth.
- **Secrets stay server-side.** Kaggle keys, Colab tokens, MCP `env`, HTTP
  headers, and tunnel credentials are masked on reads and redacted from logs.
- **No shell interpolation.** `command` and `args` are executed as an argument
  vector. Avoid shell wrappers that reinterpret notebook-supplied strings.
- **MCP servers are trusted code.** Only configure commands you control. A
  malicious MCP server can read the environment you give it.
- **Notebook code is untrusted.** Treat logs and generated content as
  untrusted input. Do not paste provider keys into notebook cells; inject only
  short-lived template variables.
- **Tunnels are public.** Put a per-node `bearer_token` on the registry node if
  the inference server supports auth. Cascade strips client `Authorization`,
  `Cookie`, `x-api-key`, and `x-cascade-admin-key` before forwarding, so the
  gateway remains the trust boundary.
- **Egress.** Restrict outbound access to the provider APIs and the tunnel
  host you use. A notebook can otherwise reach anything the provider allows.
- **Provider terms.** Free tiers are for interactive/notebook use. Check the
  provider's terms before pointing production traffic at them.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `409 mcp_unavailable` | MCP command missing, not executable, or failed to start | Check `GET /web/api/notebooks/providers`; verify `command`/`args` and `PATH` |
| Notebook stuck in `booting` | Model download, install, or tunnel is slow | Read `GET /web/api/notebooks/{id}/logs`; raise `boot_timeout_secs`; check provider disk/GPU quotas |
| `no_public_endpoint` | Template did not print `CASCADE_ENDPOINT` or the tunnel failed | Verify the tunnel command and sentinel output in logs |
| `health_failed` after ready | Wrong port, model crash, or auth on the inference server | Probe manually from the notebook; check `CASCADE_HEALTH` and role probe path |
| `409 quota_blocked` | Warn/stop threshold reached | Wait for the provider reset, or correct usage with `PUT /web/api/notebooks/quota`, then `quota/reset` |
| Notebook flips to `degraded` | Provider idle timeout or network hiccup | Enable `auto_restart`; use a reserved tunnel; reduce idle time |
| `expired` instead of `failed` | Provider session limit reached | Expected on free tiers; relaunch or use a stable backend |
| Node disappears after gateway restart | Registry state was in memory and reconcile has not run | Call `POST /web/api/notebooks/reconcile`; check boot logs |
| 401 from the tunnel | Tunnel requires auth or expired | Recreate the tunnel; put auth on the node's `bearer_token` instead of the tunnel |
| Quota never updates | MCP status has no usage and wall-clock estimate is disabled | Set `source: "manual"` and correct `used_hours`; check watcher logs |

---

## Limitations

- **Best effort, no SLA.** Free notebook sessions are preempted, throttled, and
  time-limited. Cascade treats them as ephemeral capacity.
- **Free tiers change.** Kaggle and Colab can change GPU availability, session
  length, and quotas at any time. Keep budgets configurable and leave a safety
  margin.
- **One role per notebook.** Use multiple notebooks to serve multiple roles.
- **Tunnel latency.** Public tunnels add latency and jitter; pool a local node
  for latency-sensitive `main` traffic.
- **No quota bypass.** The watcher only stops Cascade-managed notebooks. A
  notebook started manually outside Cascade is invisible to it.
- **Provider auth is delegated.** Colab's browser-oriented login is handled by
  the MCP server; Cascade only stores the token it is given.
- **Bootstrap is template-defined.** Cascade does not inspect or trust notebook
  code; it waits for the sentinel contract and a health probe.

---

## Related documentation

- [Dynamic upstreams and roles](dynamic-upstreams.md) — registry, health
  probing, node activation, and role semantics.
- [Routing settings](routing-settings.md) — how `main` and `auxiliary` are
  selected per request.
- [Anthropic API](anthropic-api.md) — Claude-compatible routing over the same
  backends.
- [README](../README.md) — standalone quick start and the built-in Studio.

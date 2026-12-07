# Kaggle T4 LLM Hosting Test

End-to-end runbook for hosting an OpenAI-compatible LLM on a free Kaggle T4 /
T4x2 GPU through Cascade, then verifying it through `/v1/chat/completions`.

The implementation lives in `src/notebooks.rs`:

- `NotebooksManager::launch` — credential/provider dispatch.
- `NotebooksManager::render_llm_notebook_ipynb` — `.ipynb` generator
  (`llama-server` + `cloudflared`).
- `mcp_call` / `parse_mcp_sse_or_json` — Kaggle MCP client.
- `poll_kaggle_mcp_for_tunnel` / `extract_tunnel_url` — live kernel-log poller.
- `register_instance` / `registry_request` — UpstreamRegistry registration.
- `NotebooksManager::attach_endpoint` — marks the instance running.

General notebook documentation is in [notebooks-mcp.md](notebooks-mcp.md).

---

## Flow at a glance

```text
admin ── PUT /web/api/notebooks/credentials   (username + KGAT_ token)
      ── POST /web/api/notebooks/launch       (role, T4, model, ctx)
             │
             ▼
      NotebooksManager::launch
             │  KGAT_ token starts with "KGAT_"
             ├─► Kaggle MCP  https://www.kaggle.com/mcp
             │     JSON-RPC 2.0 tools/call "save_notebook"
             │     Accept: application/json, text/event-stream
             │        └─ Kaggle kernel (T4, GPU + internet, SaveAndRunAll)
             │              llama-server :8000
             │              cloudflared quick tunnel
             │              prints CASCADE_TUNNEL_URL=https://<id>.trycloudflare.com
             │
             └─► poll https://api.kaggle.com/v1/kernels/output
                   (Bearer KGAT_, every 10 s, up to 72 attempts)
                     └─ extract CASCADE_TUNNEL_URL
                           └─ attach_endpoint(id, url)
                                 └─ UpstreamRegistry.upsert_local_managed(role)
                                       role = auxiliary or main
                                          └─ POST /v1/chat/completions
```

---

## Prerequisites

- A Kaggle account with GPU notebooks enabled (Kaggle may require phone
  verification before a GPU accelerator can be selected).
- A Kaggle API token whose value starts with `KGAT_` (Kaggle → **Settings** →
  **API** → **Create New Token**). The legacy `KAGGLE_KEY`/`kaggle.json` key
  does not select the MCP path automatically.
- Your Kaggle username (the notebook owner used in the kernel slug).
- A running Cascade with `CASCADE_ADMIN_KEY` configured.
- Outbound HTTPS from the Cascade host to `www.kaggle.com`, `api.kaggle.com`,
  `github.com` (llama.cpp + cloudflared downloads), `huggingface.co` (GGUF),
  and `*.trycloudflare.com`.
- Optional: `CASCADE_API_KEY` if client API key enforcement is enabled.

---

## 1. Kaggle MCP authentication

Cascade stores Kaggle credentials through the admin notebooks API:

```bash
curl -X PUT http://localhost:3000/web/api/notebooks/credentials \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "kaggle": {
      "username": "your-kaggle-user",
      "api_key": "KGAT_xxxxxxxxxxxxxxxx"
    }
  }'
```

`POST` is accepted as well. The same route is mirrored at
`/api/notebooks/credentials`. `mcp_url` and `rest_url` may also be supplied:

```json
{
  "kaggle": {
    "username": "your-kaggle-user",
    "api_key": "KGAT_xxxxxxxxxxxxxxxx",
    "mcp_url": "https://www.kaggle.com/mcp",
    "rest_url": "https://www.kaggle.com/api/v1"
  }
}
```

When `mcp_url` is omitted and the key starts with `KGAT_`, Cascade selects
`https://www.kaggle.com/mcp` automatically. `rest_url` defaults to
`https://www.kaggle.com/api/v1`.

How the MCP call is made (`mcp_call` in `src/notebooks.rs`):

- `POST https://www.kaggle.com/mcp`
- `Authorization: Bearer <KGAT_ token>`
- `User-Agent: cascade-llm/0.6.0`
- `Accept: application/json, text/event-stream`
- Body is a JSON-RPC 2.0 request:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "save_notebook",
    "arguments": { "request": { "...": "..." } }
  }
}
```

The response may be plain JSON or an SSE stream; `parse_mcp_sse_or_json`
extracts the JSON payload from `data:` frames. A JSON-RPC `error` or a tool
result with `isError: true` becomes the instance's `last_error`. The HTTP
timeout is 30 seconds.

Credential errors returned by `launch`:

| Error | Cause |
|---|---|
| `Kaggle KGAT_ token is required for https://www.kaggle.com/mcp` | No `api_key`/`api_secret` configured |
| `Kaggle username is required to push a notebook via Kaggle MCP` | No `username` configured |

Secrets are persisted server-side and masked on every read: `GET
/web/api/notebooks` returns `has_api_key` plus a `****<last 4>` mask, never the
token itself.

---

## 2. `.ipynb` generation and `save_notebook`

### Launch request

```bash
curl -X POST http://localhost:3000/web/api/notebooks/launch \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "kaggle",
    "role": "auxiliary",
    "accelerator": "T4",
    "model": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "ctx_size": 4096
  }'
```

| Field | Notes |
|---|---|
| `provider` | `kaggle` (default) or `colab` |
| `role` | `main`, `auxiliary`, `ocr`, `image`, `transcription`, or `speech` |
| `accelerator` | `T4` (default), `T4x2`, `P100`, … |
| `model` | Hugging Face GGUF repo passed to `llama-server -hf`; default `Qwen/Qwen2.5-1.5B-Instruct-GGUF` |
| `ctx_size` | `--ctx-size`; default `4096` |
| `bearer_token` | Optional `--api-key` for `llama-server`; also stored on the registry node |
| `id` | Optional instance id / kernel slug; generated as `nb-kaggle-<epoch>` otherwise |

The response is `201` with an instance view. In the MCP path the instance starts
as `awaiting_tunnel`; on a `save_notebook` failure it becomes `error` with
`last_error` set.

### What the generated notebook does

`render_llm_notebook_ipynb` produces an `nbformat: 4` notebook with a markdown
cell and one code cell (kernelspec `Cascade LLM`, Python 3.10). The code cell:

1. Prepends `/tmp/cascade-bin` to `PATH`.
2. Prints GPU information from `nvidia-smi`.
3. Downloads `cloudflared-linux-amd64` from the Cloudflare GitHub release if
   `cloudflared` is not already on `PATH`.
4. Fetches the latest `ggml-org/llama.cpp` releases and extracts an
   `ubuntu-x64` archive, copying `llama-server` and its shared libraries into
   `/tmp/cascade-bin` (sets `LD_LIBRARY_PATH`).
5. Starts:

```text
llama-server -hf <model> --host 0.0.0.0 --port 8000 -ngl 99 --ctx-size <ctx>
             [--api-key <bearer_token>]
```

6. Waits for `http://127.0.0.1:8000/health` (up to 120 checks, 2 s apart).
7. Starts `cloudflared tunnel --url http://127.0.0.1:8000`, scans its output for
   `https://<random>.trycloudflare.com`, and prints the sentinel:

```text
CASCADE_TUNNEL_URL=https://<random>.trycloudflare.com
```

8. Keeps the notebook alive with `srv.wait()`.

### `save_notebook` arguments

Cascade calls the Kaggle MCP tool `save_notebook` with:

| Argument | Value |
|---|---|
| `slugNullable` | `<kaggle-username>/<instance-id>` |
| `newTitleNullable` | `<instance-id>` |
| `textNullable` | The generated `.ipynb` serialized as a JSON string |
| `languageNullable` | `python` |
| `kernelTypeNullable` | `notebook` |
| `isPrivateNullable` | `true` |
| `enableGpuNullable` | `true` |
| `enableInternetNullable` | `true` |
| `kernelExecutionTypeNullable` | `SaveAndRunAll` |
| `machineShapeNullable` | `NvidiaTeslaT4` (T4), `NvidiaTeslaT4x2` (T4x2), `NvidiaTeslaP100` (P100) |

On success the instance is persisted as `awaiting_tunnel` and a background
poller is spawned. The Kaggle kernel itself is visible in the Kaggle UI and
starts downloading the model immediately.

---

## 3. Live log polling and registry registration

### Polling

`poll_kaggle_mcp_for_tunnel` (the name predates the REST switch) polls the
Kaggle kernel APIs directly with the same `KGAT_` token:

```text
GET https://api.kaggle.com/v1/kernels/output?userName=<owner>&kernelSlug=<instance-id>
GET https://api.kaggle.com/v1/kernels/status?userName=<owner>&kernelSlug=<instance-id>
Authorization: Bearer <KGAT_ token>
User-Agent: cascade-llm/0.6.0
```

- Every 10 seconds, up to 72 attempts (about 12 minutes).
- The output response's `log` (or `logNullable`) field is inspected; raw body
  text is used as a fallback.
- `extract_tunnel_url` accepts only a line beginning with
  `CASCADE_TUNNEL_URL=` whose value starts with `http://` or `https://`
  (surrounding quotes are trimmed).
- If the status endpoint reports `error` or `cancelled`, the instance is marked
  `error` with `failureMessage`.

The first poll happens after 10 seconds, so allow for model download + server
startup before the tunnel appears.

### Registration

When the tunnel URL is found, `attach_endpoint`:

1. Validates the URL.
2. Sets `endpoint_url`, `status = running`, `started_at`, and clears
   `last_error`.
3. Calls `register_instance`.

`register_instance` builds a `RegisterUpstreamRequest`:

| Field | Value |
|---|---|
| `id` | Instance id (the kernel slug) |
| `endpoint_url` | `https://<random>.trycloudflare.com` |
| `engine` | `notebook-kaggle` |
| `provider` | `kaggle` |
| `weight` | `1` |
| `cost_per_hour` | `0.0` |
| `enabled` | `true` |
| `model` | Requested model alias, if any |
| `bearer_token` | Only when a token was supplied |

and calls `UpstreamRegistry::upsert_local_managed(role, request)`. The
registry normalizes a bare tunnel origin for chat roles, so the effective node
endpoint becomes:

```text
https://<random>.trycloudflare.com/v1/chat/completions
```

With `role = "auxiliary"` the notebook joins the auxiliary pool; with
`role = "main"` it joins the main pool. From that point it is an ordinary
registry node: health probing, weighted round-robin, latency EMA, circuit
breaking, and `x-cascade-node` tagging all apply.

### Inspect / manage

```bash
# Instance snapshot: providers, quota, instances
curl http://localhost:3000/web/api/notebooks \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"

# Reassign role (re-bases the endpoint path for the new role)
curl -X POST http://localhost:3000/web/api/notebooks/<instance-id>/role \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"role":"main"}'

# Attach a different tunnel manually
curl -X POST http://localhost:3000/web/api/notebooks/<instance-id>/endpoint \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
  -H "Content-Type: application/json" \
  -d '{"endpoint_url":"https://<random>.trycloudflare.com"}'

# Stop: removes the registry node and marks the instance stopped
curl -X POST http://localhost:3000/web/api/notebooks/<instance-id>/stop \
  -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY"
```

---

## 4. Test through Cascade

Send a normal OpenAI Chat Completions request. Use the route hint that matches
the role the notebook was registered under:

```bash
curl -s http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $CASCADE_API_KEY" \
  -H "x-cascade-route: auxiliary" \
  -d '{
    "model": "cascade-hybrid-v1",
    "messages": [
      { "role": "user", "content": "tell me a story about a bear" }
    ]
  }'
```

- `x-cascade-route: auxiliary` (aliases `aux`, `auxiliary-server`, `small`)
  selects the auxiliary pool. Omit it, or use `inference` / `main`, to hit the
  main pool.
- If `CASCADE_API_KEY` is unset, drop the `Authorization` header.
- Check the response headers `x-cascade-route` and `x-cascade-node` to confirm
  the Kaggle node served the request.
- Streaming (`"stream": true`) is also supported and normalized by the
  gateway.

Minimal health check of the tunnel itself from the Cascade host:

```bash
curl -s https://<random>.trycloudflare.com/health
curl -s https://<random>.trycloudflare.com/v1/models
```

If the notebook was launched with a `bearer_token`, direct tunnel calls need
`Authorization: Bearer <bearer_token>`; Cascade adds it for the registry node.

---

## Live Verification Results

> **Colab T4 (hosted MCP) verified end-to-end on `2026-12-07`.** Kaggle batch GPU runs (`nb-kaggle-1796568702`, `nb-kaggle-1796578317`, `nb-kaggle-1796637099`) were previously queued on Kaggle's batch GPU queue.

| Field | Observed (Colab T4 MCP) |
|---|---|
| Date | `2026-12-07` |
| Instance / Runtime | `nb-colab-1796673677` (`runtimes/r-2831f64e-189b-42c2-8fc2-1037ec6c2e93`) |
| Provider / MCP | `colab` (`https://colaboratory.googleapis.com/mcp`) |
| Accelerator | `T4` |
| Model / `ctx_size` | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` / `4096` |
| Registry role / status | `auxiliary` / `running` → `stopped` (`active_seconds: 115`, `delete_runtime` verified) |
| `x-cascade-route` / `x-cascade-node` | `auxiliary-server` / `nb-colab-1796673677` |
| Tokens | `36` prompt + `384` completion (`420` total) |

### Observed tunnel URL

```text
https://watts-steering-shipped-kingdom.trycloudflare.com
```

### Latency

| Measurement | Value |
|---|---|
| Tunnel discovery (launch → `ntfy.sh` attach) | `32.8 s` (`20:01:17Z` → `20:01:49Z`) |
| Chat completion, prompt eval (`36` tokens) | `1318 ms` (`27.31 tok/s`) |
| Chat completion, generation (`384` tokens) | `54162 ms` (`7.07 tok/s`) |
| Chat completion, total end-to-end | `55767 ms` |

### Model response

Prompt: `tell me a story about a bear`

```text
Once upon a time, there was a bear named Billy. Billy was a large and majestic creature, known for his incredible strength and size. He lived in a forest deep in the mountains, where he spent his days catching fish and berries for his meals.
One day, Billy received a letter from a group of explorers who had recently discovered a hidden cave system in the mountains. The explorers were in need of a guide to help them navigate the treacherous terrain and find their way to their camp. Billy, being a natural leader and a skilled guide, was eager to help them.
The explorers were grateful for Billy's assistance and invited him to join their expedition. Billy eagerly accepted and set out with them, led by their experienced leader, Tom.
As they journeyed through the mountains, Billy showed the explorers how to navigate the terrain and how to safely cross the dangerous rapids. They were all amazed by Billy's knowledge and his ability to lead them through the unknown.
After several days of traveling, the explorers reached their camp. They were all overjoyed to have found a guide who could help them explore the hidden cave system. They thanked Billy and Tom for their help and wished them all the best in their future adventures.
Billy was overjoyed by the success of the expedition, and he was also happy that he was able to help the explorers find their way to their camp. He spent the rest of the day exploring the caves with them, showing them the hidden wonders of the underground world.
The explorers returned to their camp, excited to tell their friends and family all about the amazing adventures they had been on. They all congratulated Billy on a job well done and invited him to join them in future expeditions. Billy eagerly accepted the invitation and was grateful for the opportunity to continue helping those who wished to explore the mountains and the hidden world of the caves.
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `400 Kaggle KGAT_ token is required` | No Kaggle key configured | `PUT /web/api/notebooks/credentials` with a `KGAT_` token |
| `400 Kaggle username is required` | Missing owner | Set `kaggle.username` |
| `save_notebook` error in `last_error` | MCP auth/tool failure | Check the token, that the Kaggle account can create GPU notebooks, and the MCP URL |
| Stuck in `awaiting_tunnel` | Kernel still installing/downloading, or the notebook failed | Open the kernel on Kaggle and read its log; look for `CASCADE_TUNNEL_URL=` |
| `error` with `failureMessage` | Kaggle kernel errored/cancelled | Fix the kernel error (disk, GPU quota, model repo) and relaunch |
| Tunnel URL found but `/v1/models` fails | `llama-server` crashed after the tunnel opened | Check the Kaggle log; reduce model size or `ctx_size` |
| Requests never reach the node | Wrong role/pool | Register under `main`, or send `x-cascade-route: auxiliary` |
| 401 from the tunnel | `llama-server --api-key` enabled | Pass the same `bearer_token` to the launch request |
| Poller times out after ~12 min | Slow model download or startup | Use a smaller GGUF, pre-warm the kernel, or rely on the manual `endpoint` attach |

---

## Notes and limitations

- The free T4 is shared and preemptible; Kaggle session limits apply. Treat the
  node as ephemeral capacity.
- The quick tunnel has no uptime guarantee and a new hostname on every run.
- The tunnel exposes the inference port publicly. Use `bearer_token` and keep
  the gateway as the trust boundary.
- The poller reads kernel output only; it does not stream logs into Cascade.
  Use the Kaggle UI for live kernel output.
- One notebook serves one role at a time. Use the `role` endpoint to move it,
  or run a second notebook.

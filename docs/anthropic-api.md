# Anthropic-compatible Messages API

The gateway exposes an Anthropic Messages API next to its OpenAI-compatible
API. Anthropic clients (Claude Code, the Anthropic SDKs, etc.) can point at the
gateway and their requests are translated into the internal OpenAI chat
shape, routed by the same dispatcher, and translated back.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/messages` | Messages API (buffered + streaming) |
| POST | `/v1/messages/count_tokens` | Approximate input-token count |
| GET | `/v1/models`, `/v1/models/:id` | Anthropic-shaped alias discovery (when `anthropic-version` header is sent) |

## Authentication & Example

In standalone mode (`CASCADE_STANDALONE=true`), when `CASCADE_API_KEY` is set,
`x-api-key` (or `Authorization: Bearer`) **must match `CASCADE_API_KEY`**,
otherwise the gateway returns `401 authentication_error`. When `CASCADE_API_KEY`
is unset, any `x-api-key` value is accepted for open local access.

```bash
curl -s http://localhost:3000/v1/messages \
  -H 'content-type: application/json' \
  -H "x-api-key: ${CASCADE_API_KEY:-local}" \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "claude-3-5-sonnet-20241022",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

Streaming (`"stream": true`) emits the standard Anthropic SSE event protocol:
`message_start`, `content_block_start`, `content_block_delta`,
`content_block_stop`, `message_delta`, `message_stop`.

## Model Discovery Aliases & Role Routing

When `GET /v1/models` or `GET /v1/models/:id` receives an `anthropic-version`
header, the gateway returns Anthropic-format model entries for three aliases:

- `claude-netai-hybrid` — unified gateway identity (uses standard routing rules)
- `claude-netai-main` — pins routing to `main` (`inference`)
- `claude-netai-aux` — pins routing to `auxiliary`

*(Clients such as Claude Code with `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`
filter out model IDs that do not start with `claude` or `anthropic`.)*

On `POST /v1/messages`, unless an explicit `x-cascade-route` header is present:

- `claude-netai-aux`, `*-aux`, and `*-small` route to the `auxiliary` role.
- `claude-netai-main` and `*-main` route to `main` (`inference`).
- Any `claude*` or `anthropic*` model name (or empty string) is retargeted
  upstream to `CASCADE_MODEL_NAME` (default `cascade-hybrid-v1`), while explicit
  non-Claude model names are forwarded as-is.

The requested `model` is always echoed back unchanged in the Anthropic response.
`x-cascade-route`, `x-cascade-node`, `x-confidence`, and `x-model-name` response
headers are preserved on both buffered and streaming responses.

## Translation

Inbound (Anthropic → internal OpenAI):

- `system` (string or text blocks) → a `system` message.
- `messages[].content` strings or blocks:
  - `text` → text content
  - `image` (`base64` or `url` source) → OpenAI `image_url` (including images nested inside `tool_result`)
  - `document` (`text`, `content`, `base64`, or `url` source) → text or OpenAI `file` part
  - `tool_use` (assistant) → OpenAI `tool_calls`
  - `tool_result` (user) → a `tool` role message with `tool_call_id`
  - `thinking` / `redacted_thinking` in multi-turn history → skipped cleanly rather than injected as visible assistant text
- `tools[].input_schema` → `function.parameters`; `tool_choice` types
  `auto`/`any`/`none`/`tool` map to `auto`/`required`/`none`/named function.
- `stop_sequences` → `stop`; `max_tokens` → `max_tokens` (default `4096`); `top_p` and `top_k` are forwarded upstream.
- `metadata.user_id` → `user`.

Outbound (internal OpenAI → Anthropic):

- `message.reasoning_content` / `reasoning` (and streaming `delta.reasoning_content` / `delta.reasoning`) → Anthropic `thinking` block / `thinking_delta` SSE events **without a `signature` field** (OpenAI-compatible backends do not produce cryptographic Anthropic thinking signatures).
- `message.content` → a `text` block; `tool_calls` → `tool_use` blocks with the
  parsed JSON arguments as `input`.
- `finish_reason`: `stop`/`content_filter` → `end_turn`, `length` →
  `max_tokens`, `tool_calls`/`function_call` → `tool_use`.
- `usage.prompt_tokens`/`completion_tokens` → `input_tokens`/`output_tokens`.

## Notes

- `count_tokens` is an estimate (~4 characters per token plus ~1000 tokens per
  image) over the full translated prompt (`system`, `messages`, `tools`,
  `tool_calls`) because the gateway does not run the model tokenizer; it is
  suitable for client-side budgeting, not exact accounting.

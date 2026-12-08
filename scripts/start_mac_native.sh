#!/usr/bin/env bash
# Default macOS Apple Silicon launcher:
#   1. Ensures Neywa-Labs/mlx-vlm venv & .env exist (via setup_mac_mlx.sh)
#   2. Starts scripts/mlx_vlm_omni_server.py on :8080 (LiquidAI/LFM3-Omni-2B-MLX-4bit)
#   3. Starts cascade-llm on :3000 and registers main/auxiliary/speech/transcription
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This launcher targets macOS; use Docker Compose or install.sh on Linux." >&2
  exit 2
fi

if [[ ! -x "$ROOT/models/cascade-local/mlx-vlm-venv/bin/python" ]] || [[ ! -f "$ROOT/.env" ]]; then
  "$ROOT/scripts/setup_mac_mlx.sh"
fi

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

export CASCADE_HOST_GATEWAY=false
export CASCADE_STANDALONE="${CASCADE_STANDALONE:-true}"
export CASCADE_HOST="${CASCADE_HOST:-127.0.0.1}"
export CASCADE_PORT="${CASCADE_PORT:-3000}"
export CASCADE_DB="${CASCADE_DB:-$ROOT/data/cascade.db}"
export CASCADE_LOCAL_DATA_DIR="${CASCADE_LOCAL_DATA_DIR:-$ROOT/models/cascade-local}"
export CASCADE_ADMIN_USER="${CASCADE_ADMIN_USER:-admin}"
export CASCADE_ADMIN_KEY="${CASCADE_ADMIN_KEY:-$(openssl rand -hex 24)}"
if [[ -z "${CASCADE_ADMIN_PASSWORD_MD5:-}" ]]; then
  export CASCADE_ADMIN_PASSWORD_MD5="$(md5 -q -s "${CASCADE_ADMIN_PASSWORD:-cascade-local-login}")"
fi

MLX_PORT="${CASCADE_MLX_PORT:-8080}"
MLX_MODEL="${CASCADE_MLX_MODEL:-LiquidAI/LFM3-Omni-2B-MLX-4bit}"
VENV_PY="$ROOT/models/cascade-local/mlx-vlm-venv/bin/python"

mkdir -p "$(dirname "$CASCADE_DB")"

# Default all LLM + Audio routes to the local MLX Omni server.
export INFERENCE_URL="${INFERENCE_URL:-http://127.0.0.1:${MLX_PORT}}"
export LARGE_TEXT_URL="${LARGE_TEXT_URL:-http://127.0.0.1:${MLX_PORT}/v1/chat/completions}"
export LARGE_MLLM_URL="${LARGE_MLLM_URL:-http://127.0.0.1:${MLX_PORT}/v1/chat/completions}"
export SMALL_MLLM_URL="${SMALL_MLLM_URL:-http://127.0.0.1:${MLX_PORT}/v1/chat/completions}"
export OCR_URL="${OCR_URL:-http://127.0.0.1:${MLX_PORT}/v1/chat/completions}"
export STT_URL="${STT_URL:-http://127.0.0.1:${MLX_PORT}/v1/audio/transcriptions}"
export TTS_URL="${TTS_URL:-http://127.0.0.1:${MLX_PORT}/v1/audio/speech}"
export MAIN_MODEL_NAME="${MAIN_MODEL_NAME:-$MLX_MODEL}"
export SMALL_MODEL_NAME="${SMALL_MODEL_NAME:-$MLX_MODEL}"

if curl -fsS "http://127.0.0.1:${MLX_PORT}/v1/models" >/dev/null 2>&1; then
  echo "[mac] MLX server already listening on 127.0.0.1:${MLX_PORT}"
else
  echo "[mac] Starting mlx_vlm_omni_server.py ($MLX_MODEL) on 127.0.0.1:${MLX_PORT}..."
  nohup "$VENV_PY" "$ROOT/scripts/mlx_vlm_omni_server.py" \
    --model "$MLX_MODEL" --host 127.0.0.1 --port "$MLX_PORT" \
    > /tmp/cascade-mlx-omni.log 2>&1 </dev/null &
  echo $! > /tmp/cascade-mlx-omni.pid
  for _ in $(seq 1 45); do
    if curl -fsS "http://127.0.0.1:${MLX_PORT}/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

# Register MLX Omni nodes once the gateway is up (background helper).
(
  BASE="http://${CASCADE_HOST}:${CASCADE_PORT}"
  for _ in $(seq 1 30); do
    if curl -fsS "$BASE/health" >/dev/null 2>&1; then
      for pair in \
        "main|mlx-main|LFM3-Omni (MLX)" \
        "auxiliary|mlx-aux|LFM3-Omni Aux (MLX)" \
        "speech|mlx-speech|LFM3-Omni Speech (MLX)" \
        "transcription|mlx-stt|LFM3-Omni STT (MLX)"
      do
        IFS="|" read -r role id label <<< "$pair"
        curl -fsS -X PUT "$BASE/web/api/upstreams/$role" \
          -H "x-cascade-admin-key: $CASCADE_ADMIN_KEY" \
          -H 'content-type: application/json' \
          -d "{\"id\":\"$id\",\"endpoint_url\":\"http://127.0.0.1:${MLX_PORT}/v1\",\"engine\":\"vmlx\",\"label\":\"$label\",\"model\":\"$MLX_MODEL\"}" \
          >/dev/null 2>&1 || true
      done
      break
    fi
    sleep 1
  done
) &

echo "[mac] Starting cascade-llm on http://${CASCADE_HOST}:${CASCADE_PORT}"
echo "[mac] Backend: $MLX_MODEL via Neywa-Labs/mlx-vlm on 127.0.0.1:${MLX_PORT}"
if [[ -x "$ROOT/target/release/cascade-llm" ]]; then
  exec "$ROOT/target/release/cascade-llm"
fi
exec cargo run --release

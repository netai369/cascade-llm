#!/usr/bin/env bash
# One-time (idempotent) setup for Cascade LLM on macOS Apple Silicon with
# Neywa-Labs/mlx-vlm + LiquidAI/LFM3-Omni-2B-MLX-4bit (Chat, Vision, STT, TTS).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "setup_mac_mlx.sh targets macOS; use install.sh or Docker Compose on Linux." >&2
  exit 2
fi

VENV_DIR="$ROOT/models/cascade-local/mlx-vlm-venv"
DEFAULT_MODEL="${CASCADE_MLX_MODEL:-LiquidAI/LFM3-Omni-2B-MLX-4bit}"
DEFAULT_PORT="${CASCADE_PORT:-3000}"
MLX_PORT="${CASCADE_MLX_PORT:-8080}"

if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "[setup] Installing uv via Homebrew..."
    brew install uv
  else
    echo "[setup] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

mkdir -p "$ROOT/models/cascade-local" "$ROOT/model" "$ROOT/data"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[setup] Creating Python 3.12 venv at $VENV_DIR..."
  uv venv --python 3.12 "$VENV_DIR"
fi

if ! "$VENV_DIR/bin/python" -c "import mlx_vlm" >/dev/null 2>&1; then
  echo "[setup] Installing Neywa-Labs/mlx-vlm (Chat, Vision, Audio/Omni)..."
  uv pip install --python "$VENV_DIR/bin/python" "git+https://github.com/Neywa-Labs/mlx-vlm"
else
  echo "[setup] mlx-vlm already installed in $VENV_DIR"
fi

if [[ ! -x "$ROOT/target/release/cascade-llm" ]] || [[ "${1:-}" == "--build" ]]; then
  if command -v cargo >/dev/null 2>&1; then
    echo "[setup] Building cascade-llm release binary..."
    cargo build --release
  else
    echo "[setup] Warning: cargo not found; start_mac_native.sh requires Rust or a prebuilt binary." >&2
  fi
fi

if [[ ! -f "$ROOT/.env" ]]; then
  ADMIN_KEY="${CASCADE_ADMIN_KEY:-$(openssl rand -hex 24)}"
  ADMIN_PASS="${CASCADE_ADMIN_PASSWORD:-cascade-local-login}"
  ADMIN_MD5="$(md5 -q -s "$ADMIN_PASS")"
  cat > "$ROOT/.env" <<EOF
CASCADE_STANDALONE=true
CASCADE_HOST=127.0.0.1
CASCADE_PORT=$DEFAULT_PORT
CASCADE_HOST_GATEWAY=false
CASCADE_DB=$ROOT/data/cascade.db
CASCADE_LOCAL_DATA_DIR=$ROOT/models/cascade-local
CASCADE_ADMIN_USER=admin
CASCADE_ADMIN_PASSWORD_MD5=$ADMIN_MD5
CASCADE_ADMIN_KEY=$ADMIN_KEY
CASCADE_MLX_MODEL=$DEFAULT_MODEL
CASCADE_MLX_PORT=$MLX_PORT
EOF
  echo "[setup] Created $ROOT/.env (admin user: admin / password: $ADMIN_PASS)"
else
  echo "[setup] Keeping existing $ROOT/.env"
fi

echo "[setup] Done. Start Cascade + MLX Omni with: ./scripts/start_mac_native.sh"

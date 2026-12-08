#!/usr/bin/env bash
# Stop the native macOS MLX Omni server and cascade-llm gateway.
set -euo pipefail

if [[ -f /tmp/cascade-mlx-omni.pid ]]; then
  kill "$(cat /tmp/cascade-mlx-omni.pid)" 2>/dev/null || true
  rm -f /tmp/cascade-mlx-omni.pid
fi
pkill -f "mlx_vlm_omni_server.py" 2>/dev/null || true
pkill -f "target/release/cascade-llm" 2>/dev/null || true
echo "Stopped cascade-llm and mlx_vlm_omni_server."

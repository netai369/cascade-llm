#!/usr/bin/env bash
# Build a Linux release binary that runs on Ubuntu 22.04+ (glibc 2.35, OpenSSL 3).
# Output: dist/cascade-llm-linux-x86_64
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
docker run --rm -v "$PWD":/src -v cascade-cargo-cache:/root/.cargo -v cascade-target-u22:/target \
  -e CARGO_TARGET_DIR=/target -w /src ubuntu:22.04 bash -euc '
    if ! command -v cargo >/dev/null; then
      export DEBIAN_FRONTEND=noninteractive
      apt-get update -qq && apt-get install -y -qq curl build-essential pkg-config libssl-dev ca-certificates >/dev/null
      curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
    fi
    . /root/.cargo/env
    cargo build --release
    cp /target/release/cascade-llm /src/dist/cascade-llm-linux-x86_64
  '
ls -la dist/cascade-llm-linux-x86_64

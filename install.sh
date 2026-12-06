#!/usr/bin/env bash
set -euo pipefail

REPO="netai369/cascade-llm"
DEFAULT_DIR="$HOME/.cascade-llm"
DEFAULT_PORT=3000
DEFAULT_VERSION="latest"

DIR="$DEFAULT_DIR"
PORT="$DEFAULT_PORT"
VERSION="$DEFAULT_VERSION"
FROM_SOURCE=0
NO_START=0
PORT_EXPLICIT=0

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Cascade LLM installer

Usage: install.sh [options]

Options:
  --dir PATH       Install directory (default: \$HOME/.cascade-llm)
  --port PORT      Listen port (default: 3000)
  --version TAG    Release tag to install (default: latest)
  --from-source    Build from source instead of downloading a release binary
  --no-start       Install only; do not start the gateway
  --help, -h       Show this help

Environment:
  CASCADE_BINARY_PATH  Copy this executable instead of downloading/building
  CASCADE_REPO_DIR     Source checkout used for --from-source / fallback builds

Examples:
  curl -fsSL https://raw.githubusercontent.com/$REPO/main/install.sh | bash
  curl -fsSL https://raw.githubusercontent.com/$REPO/main/install.sh | bash -s -- --port 8080
  ./install.sh --from-source --dir /opt/cascade-llm
EOF
}

need_value() {
  [[ $# -ge 2 && -n "$2" ]] || fail "$1 requires a value"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)
      need_value "$@"
      DIR="$2"
      shift 2
      ;;
    --dir=*)
      DIR="${1#*=}"
      shift
      ;;
    --port)
      need_value "$@"
      PORT="$2"
      PORT_EXPLICIT=1
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      PORT_EXPLICIT=1
      shift
      ;;
    --version)
      need_value "$@"
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --from-source)
      FROM_SOURCE=1
      shift
      ;;
    --no-start)
      NO_START=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      fail "unknown option: $1 (see --help)"
      ;;
  esac
done

[[ -n "$DIR" ]] || fail "--dir must not be empty"
[[ -n "$VERSION" && "$VERSION" != *[[:space:]]* ]] || fail "--version must be a single non-empty tag"

valid_port() {
  [[ "$1" =~ ^[0-9]+$ ]] && (( 10#$1 >= 1 && 10#$1 <= 65535 ))
}
valid_port "$PORT" || fail "invalid port: $PORT (expected 1-65535)"

case "$DIR" in
  "~") DIR="$HOME" ;;
  "~/"*) DIR="$HOME/${DIR#\~/}" ;;
esac
[[ "$DIR" = /* ]] || DIR="$PWD/$DIR"

OS=""
ARCH=""
ASSET=""
WSL=0
WSL2=0

detect_platform() {
  local machine
  machine="$(uname -m)"
  case "$(uname -s)" in
    Linux)
      OS="linux"
      if grep -qiE '(microsoft|wsl)' /proc/version 2>/dev/null; then
        WSL=1
        if grep -qiE '(microsoft-standard|wsl2)' /proc/version 2>/dev/null; then
          WSL2=1
        fi
      fi
      ;;
    Darwin)
      OS="macos"
      ;;
    *)
      fail "unsupported operating system: $(uname -s) (supported: Linux, macOS, WSL2)"
      ;;
  esac

  case "$machine" in
    x86_64|amd64)
      ARCH="x86_64"
      ;;
    arm64|aarch64)
      if [[ "$OS" == "macos" ]]; then ARCH="arm64"; else ARCH="aarch64"; fi
      ;;
    *)
      fail "unsupported architecture: $machine (supported: x86_64, arm64/aarch64)"
      ;;
  esac

  if [[ "$OS" == "linux" ]]; then
    ASSET="cascade-llm-linux-$ARCH"
  else
    ASSET="cascade-llm-macos-$ARCH"
  fi
}

platform_label() {
  if (( WSL2 == 1 )); then
    printf '%s/%s (WSL2)\n' "$OS" "$ARCH"
  elif (( WSL == 1 )); then
    printf '%s/%s (WSL)\n' "$OS" "$ARCH"
  else
    printf '%s/%s\n' "$OS" "$ARCH"
  fi
}

http_get() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL -H 'Accept: application/vnd.github+json' \
      -H 'User-Agent: cascade-llm-installer' "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- --header='Accept: application/vnd.github+json' \
      --header='User-Agent: cascade-llm-installer' "$1"
  else
    fail "curl or wget is required to download Cascade LLM"
  fi
}

http_download() {
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --connect-timeout 15 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$2" "$1"
  else
    fail "curl or wget is required to download Cascade LLM"
  fi
}

http_ok() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 -o /dev/null "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -T 2 -O /dev/null "$1"
  else
    return 1
  fi
}

port_in_use() {
  local p="$1"
  if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then
    return 0
  fi
  if command -v lsof >/dev/null 2>&1; then
    if lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then
      return 0
    fi
  fi
  return 1
}

find_free_port() {
  local p="$1"
  local limit=$((p + 200))
  while port_in_use "$p"; do
    p=$((p + 1))
    if (( p > 65535 || p > limit )); then
      fail "could not find a free port near $1"
    fi
  done
  printf '%s\n' "$p"
}

gen_secret() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  elif [[ -r /dev/urandom ]] && command -v od >/dev/null 2>&1; then
    od -An -N32 -tx1 /dev/urandom | tr -d ' \n'
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import secrets; print(secrets.token_hex(32))'
  else
    fail "cannot generate a secret (need openssl, /dev/urandom+od, or python3)"
  fi
}

install_binary() {
  local src="$1"
  [[ -s "$src" ]] || return 1
  install -m 0755 "$src" "$DIR/cascade-llm"
}

download_release() {
  local asset="$1"
  local api json url tmp
  if [[ "$VERSION" == "latest" ]]; then
    api="https://api.github.com/repos/$REPO/releases/latest"
  else
    api="https://api.github.com/repos/$REPO/releases/tags/$VERSION"
  fi

  json="$(http_get "$api" 2>/dev/null)" || return 1
  url="$(printf '%s\n' "$json" \
    | sed -n 's/.*"browser_download_url"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | grep "/${asset}\$" \
    | head -n 1 || true)"
  [[ -n "$url" ]] || return 1

  tmp="$TMP_DIR/$asset"
  say "Downloading $asset ($VERSION)"
  http_download "$url" "$tmp" || return 1
  install_binary "$tmp" || return 1
}

install_rust() {
  command -v cargo >/dev/null 2>&1 && return 0
  say "cargo not found; installing a minimal Rust toolchain via rustup"
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://sh.rustup.rs | sh -s -- -y --profile minimal
  else
    fail "curl or wget is required to install Rust"
  fi
  if [[ -f "$HOME/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    . "$HOME/.cargo/env"
  fi
  export PATH="$HOME/.cargo/bin:$PATH"
  command -v cargo >/dev/null 2>&1 || fail "rustup finished but cargo is still not on PATH"
}

build_from_source() {
  local src target_dir built
  if [[ -n "${CASCADE_REPO_DIR:-}" ]]; then
    src="$CASCADE_REPO_DIR"
    [[ -f "$src/Cargo.toml" ]] || fail "CASCADE_REPO_DIR=$src does not contain Cargo.toml"
  else
    command -v git >/dev/null 2>&1 || fail "git is required to build from source"
    src="$TMP_DIR/source"
    say "Cloning https://github.com/$REPO.git"
    if [[ "$VERSION" == "latest" ]]; then
      git clone --depth 1 "https://github.com/$REPO.git" "$src"
    else
      git clone --depth 1 --branch "$VERSION" "https://github.com/$REPO.git" "$src"
    fi
  fi

  install_rust

  say "Building Cascade LLM from source (this can take several minutes)"
  if ! ( cd "$src" && cargo build --release --bin cascade-llm ); then
    fail "source build failed (Linux needs build-essential, pkg-config and libssl-dev; macOS needs Xcode Command Line Tools)"
  fi

  target_dir="${CARGO_TARGET_DIR:-$src/target}"
  [[ "$target_dir" = /* ]] || target_dir="$src/$target_dir"
  built="$target_dir/release/cascade-llm"
  [[ -x "$built" ]] || fail "build succeeded but $built is missing"
  install -m 0755 "$built" "$DIR/cascade-llm"
}

acquire_binary() {
  if [[ -n "${CASCADE_BINARY_PATH:-}" ]]; then
    if [[ -f "$CASCADE_BINARY_PATH" && -x "$CASCADE_BINARY_PATH" ]]; then
      say "Installing binary from CASCADE_BINARY_PATH=$CASCADE_BINARY_PATH"
      install -m 0755 "$CASCADE_BINARY_PATH" "$DIR/cascade-llm"
      return 0
    fi
    warn "CASCADE_BINARY_PATH=$CASCADE_BINARY_PATH is not an executable file; ignoring it"
  fi

  if (( FROM_SOURCE == 0 )); then
    if download_release "$ASSET"; then
      say "Installed release binary for $OS/$ARCH"
      return 0
    fi
    say "No usable release asset '$ASSET' found; falling back to a source build"
  fi

  build_from_source
}

read_env_port() {
  local file="$1"
  local line key value port=""
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*# ]] && continue
    if [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=[[:space:]]*([0-9]+)[[:space:]]*$ ]]; then
      key="${BASH_REMATCH[1]}"
      value="${BASH_REMATCH[2]}"
      if [[ "$key" == "CASCADE_PORT" ]]; then
        printf '%s\n' "$value"
        return 0
      fi
      if [[ "$key" == "PORT" && -z "$port" ]]; then
        port="$value"
      fi
    fi
  done <"$file"
  printf '%s\n' "$port"
}

write_start_script() {
  cat >"$DIR/start.sh" <<'START_SH'
#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/cascade-llm"
PIDFILE="$DIR/cascade-llm.pid"
LOG="$DIR/cascade-llm.log"

[[ -x "$BIN" ]] || { echo "error: $BIN is missing or not executable" >&2; exit 1; }

if [[ -f "$PIDFILE" ]]; then
  PID="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "${PID:-}" ]] && kill -0 "$PID" 2>/dev/null; then
    echo "cascade-llm is already running (pid $PID)"
    exit 0
  fi
  rm -f "$PIDFILE"
fi

cd "$DIR"
nohup "$BIN" >>"$LOG" 2>&1 &
PID=$!
echo "$PID" >"$PIDFILE"

sleep 1
if ! kill -0 "$PID" 2>/dev/null; then
  echo "error: cascade-llm failed to start; see $LOG" >&2
  tail -n 25 "$LOG" >&2 || true
  rm -f "$PIDFILE"
  exit 1
fi

echo "cascade-llm started (pid $PID)"
echo "  log: $LOG"
START_SH
  chmod 0755 "$DIR/start.sh"
}

write_stop_script() {
  cat >"$DIR/stop.sh" <<'STOP_SH'
#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="$DIR/cascade-llm.pid"

if [[ ! -f "$PIDFILE" ]]; then
  echo "cascade-llm is not running"
  exit 0
fi

PID="$(cat "$PIDFILE" 2>/dev/null || true)"
if [[ -z "${PID:-}" ]] || ! kill -0 "$PID" 2>/dev/null; then
  rm -f "$PIDFILE"
  echo "cascade-llm is not running (removed stale pid file)"
  exit 0
fi

kill "$PID" 2>/dev/null || true
for ((i = 0; i < 50; i++)); do
  kill -0 "$PID" 2>/dev/null || break
  sleep 0.2
done
if kill -0 "$PID" 2>/dev/null; then
  kill -9 "$PID" 2>/dev/null || true
fi
rm -f "$PIDFILE"
echo "cascade-llm stopped (pid $PID)"
STOP_SH
  chmod 0755 "$DIR/stop.sh"
}

wait_for_health() {
  local url="$1"
  local deadline=$((SECONDS + 15))
  while (( SECONDS < deadline )); do
    if http_ok "$url"; then
      return 0
    fi
    sleep 0.5
  done
  http_ok "$url"
}

print_installed() {
  say ""
  say "Cascade LLM installed in $DIR"
  say "  binary: $DIR/cascade-llm"
  say "  config: $ENV_FILE"
  say "  start:  $DIR/start.sh"
  say "  stop:   $DIR/stop.sh"
}

TMP_DIR=""
cleanup() {
  if [[ -n "${TMP_DIR:-}" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cascade-llm-install.XXXXXX")"
mkdir -p "$DIR/data" || fail "cannot create install directory: $DIR"
DIR="$(cd "$DIR" && pwd)"

detect_platform
say "Detected $(platform_label)"
say "Install directory: $DIR"

acquire_binary

ENV_FILE="$DIR/.env"
RUNTIME_PORT="$PORT"
if [[ -f "$ENV_FILE" ]]; then
  say "Keeping existing $ENV_FILE"
  env_port="$(read_env_port "$ENV_FILE")"
  if [[ -n "$env_port" ]]; then
    valid_port "$env_port" || fail "$ENV_FILE contains an invalid port: $env_port"
    RUNTIME_PORT="$env_port"
    if (( PORT_EXPLICIT == 1 )) && [[ "$env_port" != "$PORT" ]]; then
      warn "--port $PORT ignored because $ENV_FILE already sets PORT=$env_port"
    fi
  fi
else
  if (( NO_START == 0 )) && port_in_use "$PORT"; then
    if (( PORT_EXPLICIT == 1 )); then
      fail "port $PORT is already in use; stop the process or choose a free --port"
    fi
    RUNTIME_PORT="$(find_free_port "$PORT")"
    say "Port $PORT is busy; using $RUNTIME_PORT instead"
  fi

  ADMIN_KEY="$(gen_secret)"
  API_KEY="$(gen_secret)"
  {
    printf 'CASCADE_STANDALONE=true\n'
    printf 'PORT=%s\n' "$RUNTIME_PORT"
    printf 'HOST=0.0.0.0\n'
    printf 'CASCADE_DATA_DIR=%s\n' "$DIR"
    printf 'CASCADE_DATABASE_PATH=%s\n' "$DIR/cascade.db"
    printf 'CASCADE_ADMIN_KEY=%s\n' "$ADMIN_KEY"
    printf 'CASCADE_API_KEY=%s\n' "$API_KEY"
  } >"$ENV_FILE"
  chmod 0600 "$ENV_FILE"
  say "Wrote $ENV_FILE"
fi

write_start_script
write_stop_script
print_installed

if (( NO_START == 1 )); then
  say ""
  say "Start it with: $DIR/start.sh"
  say "Console:       http://127.0.0.1:$RUNTIME_PORT/web/"
  say "Admin key:     $ENV_FILE (CASCADE_ADMIN_KEY)"
  exit 0
fi

if port_in_use "$RUNTIME_PORT"; then
  existing_pid="$(cat "$DIR/cascade-llm.pid" 2>/dev/null || true)"
  if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
    say "Cascade LLM is already running; checking health"
  else
    fail "port $RUNTIME_PORT is already in use; stop the process or choose a free --port"
  fi
else
  "$DIR/start.sh"
fi

if wait_for_health "http://127.0.0.1:$RUNTIME_PORT/health"; then
  say ""
  say "Cascade LLM is running: http://127.0.0.1:$RUNTIME_PORT"
  say "Web console:            http://127.0.0.1:$RUNTIME_PORT/web/"
  say "Admin key location:     $ENV_FILE (CASCADE_ADMIN_KEY)"
  say "Logs:                   $DIR/cascade-llm.log"
  say "Stop:                   $DIR/stop.sh"
else
  say ""
  if [[ -f "$DIR/cascade-llm.log" ]]; then
    tail -n 30 "$DIR/cascade-llm.log" >&2 || true
  fi
  fail "gateway did not become healthy within 15s; see $DIR/cascade-llm.log"
fi

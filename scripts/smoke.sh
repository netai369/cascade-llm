#!/usr/bin/env bash
# Live endpoint smoke test for a running Cascade LLM (standalone or stack).
#
#   scripts/smoke.sh [BASE_URL] [--key ADMIN_KEY] [--chat] [--speech] [--image] [--notebooks] [--all]
#
# Always checks health, console, overview, local engine and services APIs.
# Optional probes (they need the matching model/service to be running):
#   --chat      POST /v1/chat/completions for the default, "aux" and "main" routes
#   --speech    TTS -> STT round trip: synthesize German text, transcribe it back
#   --image     POST /v1/images/generations (slow on CPU: ~1-3 minutes)
#   --notebooks GET /web/api/notebooks and /api/notebooks
# Exit code = number of failed checks. Needs only bash + curl.
set -u

BASE="http://127.0.0.1:3000"
KEY="${CASCADE_ADMIN_KEY:-}"
DO_CHAT=0 DO_SPEECH=0 DO_IMAGE=0 DO_NOTEBOOKS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --key) KEY="$2"; shift ;;
    --chat) DO_CHAT=1 ;;
    --speech) DO_SPEECH=1 ;;
    --image) DO_IMAGE=1 ;;
    --notebooks) DO_NOTEBOOKS=1 ;;
    --all) DO_CHAT=1 DO_SPEECH=1 DO_IMAGE=1 DO_NOTEBOOKS=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    http*) BASE="${1%/}" ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

AUTH=()
[ -n "$KEY" ] && AUTH=(-H "x-cascade-admin-key: $KEY")
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
PASS=0 FAIL=0

ok()   { PASS=$((PASS + 1)); printf '  \033[32mPASS\033[0m %s\n' "$1"; }
bad()  { FAIL=$((FAIL + 1)); printf '  \033[31mFAIL\033[0m %s\n' "$1"; }
check() { # name expected_status curl-args...
  local name="$1" want="$2"; shift 2
  local code; code=$(curl -s -o "$TMP/body" -w '%{http_code}' --max-time "${T:-30}" "$@")
  if [ "$code" = "$want" ]; then ok "$name"; else bad "$name (HTTP $code, wanted $want: $(head -c 160 "$TMP/body"))"; fi
}
has() { grep -q "$1" "$TMP/body"; }

echo "Cascade smoke test → $BASE"
echo "[core]"
check "GET /health" 200 "$BASE/health"
check "GET /web/ console" 200 "${AUTH[@]}" "$BASE/web/"
has "Endpoint services" && ok "console ships the services panel" || bad "console missing services panel"
check "GET /web/api/overview" 200 "${AUTH[@]}" "$BASE/web/api/overview"
check "GET /v1/models" 200 "${AUTH[@]}" "$BASE/v1/models"

echo "[local engine]"
check "GET /web/api/local-engine/status" 200 "${AUTH[@]}" "$BASE/web/api/local-engine/status"
has recommended_backend && ok "hardware detected (recommended_backend present)" || bad "no recommended_backend"
check "GET /web/api/local-engine/catalog" 200 "${AUTH[@]}" "$BASE/web/api/local-engine/catalog"
check "GET /web/api/local-engine/instances" 200 "${AUTH[@]}" "$BASE/web/api/local-engine/instances"
check "GET /web/api/hf/search" 200 "${AUTH[@]}" "$BASE/web/api/hf/search?q=qwen3&limit=3"

echo "[services]"
check "GET /web/api/services" 200 "${AUTH[@]}" "$BASE/web/api/services"
for id in stt tts image; do has "\"id\":\"$id\"" && ok "service '$id' listed" || bad "service '$id' missing"; done
T=15 check "unknown service rejected" 404 -X POST "${AUTH[@]}" "$BASE/web/api/services/nope/enable"
if [ -n "$KEY" ]; then
  T=15 check "service toggle requires admin key" 403 -X POST "$BASE/web/api/services/stt/disable"
fi

if [ "$DO_NOTEBOOKS" = 1 ]; then
  echo "[notebooks]"
  check "GET /web/api/notebooks" 200 "${AUTH[@]}" "$BASE/web/api/notebooks"
  check "GET /api/notebooks" 200 "${AUTH[@]}" "$BASE/api/notebooks"
fi

if [ "$DO_CHAT" = 1 ]; then
  echo "[chat]"
  for route in "" aux main; do
    hdr=(); [ -n "$route" ] && hdr=(-H "x-cascade-route: $route")
    T=180 check "chat completion route='${route:-default}'" 200 "${AUTH[@]}" ${hdr[@]+"${hdr[@]}"} \
      -H 'content-type: application/json' \
      -d '{"model":"auto","max_tokens":24,"messages":[{"role":"user","content":"Say hi in one word."}]}' \
      "$BASE/v1/chat/completions"
    has '"content"' || bad "chat response has no content"
  done
fi

if [ "$DO_SPEECH" = 1 ]; then
  echo "[speech] TTS → STT round trip"
  if curl -s --max-time 120 "${AUTH[@]}" -H 'content-type: application/json' \
      -d '{"model":"supertonic-3-de","voice":"F2","input":"Guten Tag, dies ist ein Test von Cascade.","response_format":"wav"}' \
      -o "$TMP/speech.wav" "$BASE/v1/audio/speech" && [ "$(head -c 4 "$TMP/speech.wav")" = "RIFF" ]; then
    ok "TTS returned a WAV (RIFF) payload ($(wc -c < "$TMP/speech.wav") bytes)"
    T=300 check "STT /v1/audio/transcriptions" 200 "${AUTH[@]}" \
      -F file=@"$TMP/speech.wav" -F model=whisper-1 -F language=de "$BASE/v1/audio/transcriptions"
    if grep -qi "test" "$TMP/body"; then ok "round trip recovered the spoken text: $(head -c 120 "$TMP/body")"; else bad "transcript did not contain 'Test': $(head -c 160 "$TMP/body")"; fi
  else
    bad "TTS did not return a WAV payload"
  fi
fi

if [ "$DO_IMAGE" = 1 ]; then
  echo "[image] (CPU generation is slow)"
  T=900 check "POST /v1/images/generations" 200 "${AUTH[@]}" -H 'content-type: application/json' \
    -d '{"prompt":"a red apple on a wooden table, photorealistic","size":"512x512","n":1,"response_format":"b64_json"}' \
    "$BASE/v1/images/generations"
  has 'b64_json' && ok "image payload returned" || bad "no b64_json in image response"
fi

echo
echo "passed=$PASS failed=$FAIL"
exit "$FAIL"

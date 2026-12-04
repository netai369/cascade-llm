"""Supertonic 3 (Sherpa-ONNX) TTS service -- OpenAI-compatible, drop-in for the
PocketTTS cleanroom service on :8800 in NetAI-Stack-SE.

Compatibility surface (must match services/pocket-tts-cleanroom/server/app.py):
    GET  /health                 liveness + model/voice inventory
    GET  /v1/models              OpenAI-style model list
    GET  /v1/voices              voice aliases (OpenAI + F1-F5/M1-M5)
    POST /v1/audio/speech        {input, model?, voice?, lang?, response_format}
                                 pcm -> streaming s16le @24 kHz, 480-aligned
                                 wav -> buffered PCM_16 @ 24 kHz
                                 mp3 -> buffered (ffmpeg)
    POST /tts                    PocketTTS.cpp contract: streaming float32-LE @24 kHz
    GET  /metrics                ttfa / rtfx aggregates
    WS   /v1/audio/speech/stream streaming INPUT and OUTPUT (see protocol below)

Latency model: Supertonic is non-autoregressive and Sherpa's progress callback
fires once per generation, so there is no mid-utterance frame stream. Clause
pipelining (server/text_split.py) plus a short first clause is what bounds
time-to-first-audio.

WebSocket protocol (streaming in AND out):
    -> {"type":"text","text":"...","lang":"de","voice":"F1"}   (append; may repeat)
    -> {"type":"flush"}                                         (synth pending text)
    -> {"type":"close"}
    <- {"type":"audio","seq":0,"sample_rate":24000,"chars":37}  then a binary frame
    <- {"type":"done","seq":2,"total_sec":4.1}
    <- {"type":"error","detail":"..."}
"""

from __future__ import annotations

import io
import os
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from server.engine import (FRAME_SAMPLES, LANGUAGES, MODEL_SAMPLE_RATE, SAMPLE_RATE,
                           SupertonicEngine, to_s16le)
from server.text_split import split_clauses

MODEL_DIR = os.environ.get(
    "SHERPA_MODEL_DIR", "/app/models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11")
THREADS = int(os.environ.get("SHERPA_THREADS", "4"))
NUM_STEPS = int(os.environ.get("SHERPA_NUM_STEPS", "8"))
DEFAULT_LANG = os.environ.get("SHERPA_DEFAULT_LANG", "de")
DEFAULT_VOICE = os.environ.get("SHERPA_DEFAULT_VOICE", "F2")
# Per-language default voice. Supertonic has one multilingual speaker set, so
# the "best" style can differ per language; these let each language pick its
# own without touching the others. Fallback: SHERPA_DEFAULT_VOICE.
_LANG_VOICE_ENV = {"de": "SHERPA_VOICE_DE", "en": "SHERPA_VOICE_EN",
                   "fr": "SHERPA_VOICE_FR", "it": "SHERPA_VOICE_IT"}


def _default_voice_for(lang: str) -> str:
    return os.environ.get(_LANG_VOICE_ENV.get(lang, ""), DEFAULT_VOICE)
FIRST_CLAUSE_CHARS = int(os.environ.get("SHERPA_FIRST_CLAUSE_CHARS", "45"))
REST_CLAUSE_CHARS = int(os.environ.get("SHERPA_REST_CLAUSE_CHARS", "150"))
API_KEY = os.environ.get("SHERPA_API_KEY", "")
VOICE_MAP_FILE = os.environ.get("SHERPA_VOICE_MAP_FILE", "")

# Supertonic 3 ships 10 voice styles. Median-F0 classification on this host
# split them cleanly: sids 0-4 female, 5-9 male, in F1-F5 / M1-M5 order.
_BUILTIN_VOICES = {
    "f1": 0, "f2": 1, "f3": 2, "f4": 3, "f5": 4,
    "m1": 5, "m2": 6, "m3": 7, "m4": 8, "m5": 9,
    "alloy": 0, "nova": 1, "shimmer": 2, "ash": 3, "ballad": 4,
    "coral": 1, "marin": 0, "echo": 5, "fable": 6, "onyx": 7,
    "cedar": 8, "sage": 9, "verse": 9,
    # Names resolved by voice-chat-v2's POCKET_VOICE_MAP (gender-preserving).
    "sandra": 0, "hannah": 1, "ingrid": 2, "leonie": 3, "hokuspokus": 4,
    "alba": 0, "anna": 1, "cosette": 2, "mary": 3, "sarah": 4,
    "estelle": 0, "lea": 1, "beatris": 2, "despina": 0, "erinome": 2,
    "juergen": 5, "markus": 6, "otto": 7, "christian": 8, "leon": 9,
    "frank": 5, "jean": 6, "orus": 6, "achird": 7, "giovanni": 6, "gennaro": 8,
}
_VOICES: dict[str, int] = {}
for _entry in os.environ.get("SHERPA_VOICE_MAP", "").split(","):
    if "=" in _entry:
        _k, _v = _entry.split("=", 1)
        _VOICES[_k.strip().lower()] = int(_v.strip())
if VOICE_MAP_FILE and Path(VOICE_MAP_FILE).is_file():
    for _line in Path(VOICE_MAP_FILE).read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            try:
                _VOICES[_k.strip().lower()] = int(_v.strip())
            except ValueError:
                pass
for _k, _v in _BUILTIN_VOICES.items():
    _VOICES.setdefault(_k, _v)

_engine: SupertonicEngine | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _engine
    t0 = time.perf_counter()
    _engine = SupertonicEngine(MODEL_DIR, threads=THREADS, num_steps=NUM_STEPS,
                               default_lang=DEFAULT_LANG,
                               first_clause_chars=FIRST_CLAUSE_CHARS,
                               rest_clause_chars=REST_CLAUSE_CHARS)
    print(f"[sherpa-tts] loaded Supertonic in {time.perf_counter() - t0:.2f}s "
          f"threads={THREADS} steps={NUM_STEPS} speakers={_engine.num_speakers} "
          f"langs={LANGUAGES}", flush=True)
    # Warm the first clause path so the first real request does not pay it.
    if os.environ.get("SHERPA_PREWARM", "1") == "1":
        try:
            list(_engine.stream_clauses("Bereit.", DEFAULT_LANG, 0, request_id="warmup"))
            print("[sherpa-tts] prewarm ok", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[sherpa-tts] prewarm failed: {exc}", flush=True)
    yield


app = FastAPI(title="supertonic-3 sherpa tts", version="1.0", lifespan=lifespan)


def _check_auth(authorization: str | None) -> None:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="unauthorized")


def _normalize_lang(lang: str | None, model: str | None) -> str:
    """Accept plain codes, bundle-ish names (de_6l) and model ids."""
    for candidate in (lang, model):
        if not candidate:
            continue
        short = candidate.lower().split("-")[0].split("_")[0]
        if short in LANGUAGES:
            return short
    return DEFAULT_LANG


def _resolve_sid(voice: str | None) -> int:
    if voice is None or voice == "":
        voice = DEFAULT_VOICE
    v = str(voice).strip()
    if v.isdigit():
        return max(0, min(9, int(v)))
    hit = _VOICES.get(v.lower())
    if hit is not None:
        return hit
    return _VOICES.get(DEFAULT_VOICE.lower(), 0)


def _frame_samples(rate: int) -> int:
    """20 ms of audio at ``rate`` -- the alignment contract for streamed chunks."""
    return max(1, rate // 50)


def _align(x: np.ndarray, rate: int = SAMPLE_RATE) -> np.ndarray:
    frame = _frame_samples(rate)
    pad = (-x.size) % frame
    if pad:
        x = np.concatenate([x, np.zeros(pad, dtype=np.float32)])
    return x


def _target_rate(requested: int | None, buffered: bool) -> int:
    """Resolve the output sample rate.

    Policy:
      * explicit ``sample_rate`` always wins (telephony asks for 8000/16000 so
        the conversion happens here with an anti-aliasing filter instead of a
        naive linear decimation in the bridge)
      * **file-based responses (wav/mp3) default to the model's native rate**
        (44.1 kHz) -- a file consumer wants maximum quality, there is no
        latency or bandwidth reason to downsample it
      * streaming PCM and /tts keep the 24 kHz wire contract that the realtime
        pipeline and PocketTTS-compatible clients expect
    """
    if requested:
        if not (8000 <= requested <= 48000):
            raise HTTPException(status_code=400,
                                detail="sample_rate must be between 8000 and 48000")
        return int(requested)
    return MODEL_SAMPLE_RATE if buffered else SAMPLE_RATE


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1)
    model: str | None = None
    voice: str | None = None
    lang: str | None = None
    response_format: str = "pcm"     # pcm | wav | mp3
    speed: float = 1.0
    num_steps: int | None = None
    sample_rate: int | None = None   # native output rate (default 24000)


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1)
    voice: str | None = None
    model: str | None = None


def _wav_bytes(audio: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _mp3_bytes(wav_bytes: bytes) -> bytes:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "wav", "-i", "pipe:0",
         "-codec:a", "libmp3lame", "-q:a", "4", "-f", "mp3", "pipe:1"],
        input=wav_bytes, capture_output=True, timeout=120)
    if p.returncode != 0:
        raise HTTPException(status_code=500,
                            detail=f"mp3 transcode failed: {p.stderr.decode()[:200]}")
    return p.stdout


@app.get("/health")
async def health():
    assert _engine is not None
    return {
        "ok": True,
        "backend": "supertonic-sherpa",
        "engine": "supertonic3",
        "sample_rate": SAMPLE_RATE,
        "model_sample_rate": _engine.sample_rate,
        "num_steps": NUM_STEPS,
        "threads": THREADS,
        "languages": list(LANGUAGES),
        "multilingual": False,
        "streaming": True,
        "speakers": _engine.num_speakers,
        "default_lang": DEFAULT_LANG,
        "default_voice": DEFAULT_VOICE,
        # Capability probe for consumers (Podcast Studio hides its clone UI
        # when this is false): Supertonic preset voices cannot clone.
        "voice_cloning": False,
        "voices": sorted({v for v in _VOICES}),
    }


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [
        {"id": f"supertonic-3-{lang}", "object": "model", "owned_by": "supertone",
         "meta": {"language": lang, "sample_rate": SAMPLE_RATE}}
        for lang in LANGUAGES
    ]}


@app.get("/v1/voices")
async def voices():
    entries = [{"id": k.upper() if len(k) == 2 else k, "name": k,
                "gender": "F" if v <= 4 else "M", "sid": v}
               for k, v in sorted(_VOICES.items(), key=lambda kv: (kv[1], kv[0]))]
    return {"voices": entries}


@app.get("/metrics")
async def metrics():
    assert _engine is not None
    return _engine.metrics()


# ---------------------------------------------------------------------------
# Voice cloning: NOT available with Supertonic preset voices.
#
# The Pocket backend allowed uploading a reference WAV as a new voice. That
# requires a voice-embedding step (Supertone Voice Builder) which the open
# checkpoint does not ship. Fail loudly instead of 404-ing, so Podcast Studio
# shows an actionable message rather than a generic error.
# ---------------------------------------------------------------------------

_CLONE_UNSUPPORTED = (
    "voice cloning is not supported by the Supertonic preset-voice backend; "
    "use one of the fixed voices from /v1/voices (PocketTTS backend required "
    "for reference-WAV cloning)"
)


@app.post("/v1/voices/upload")
async def voices_upload():
    raise HTTPException(status_code=501, detail=_CLONE_UNSUPPORTED)


@app.post("/v1/voices/mix")
async def voices_mix():
    raise HTTPException(status_code=501, detail=_CLONE_UNSUPPORTED)


@app.delete("/v1/voices/{voice_id}")
async def voices_delete(voice_id: str):
    raise HTTPException(status_code=501, detail=_CLONE_UNSUPPORTED)


@app.post("/v1/audio/speech")
async def audio_speech(req: SpeechRequest, authorization: str | None = Header(None)):
    _check_auth(authorization)
    assert _engine is not None
    fmt = (req.response_format or "pcm").lower()
    if fmt not in ("pcm", "wav", "mp3"):
        raise HTTPException(status_code=400, detail=
            f"unsupported response_format '{req.response_format}' (pcm|wav|mp3)")
    lang = _normalize_lang(req.lang, req.model)
    sid = _resolve_sid(req.voice or _default_voice_for(lang))
    rate = _target_rate(req.sample_rate, buffered=fmt in ("wav", "mp3"))
    rid = uuid.uuid4().hex[:8]
    headers = {"X-Backend": "supertonic-sherpa", "X-Lang": lang,
               "X-Voice": str(sid), "X-Sample-Rate": str(rate),
               "X-Stage": str(req.model or "")}

    if fmt in ("wav", "mp3"):
        audio = _engine.synthesize(req.input, lang=lang, sid=sid, speed=req.speed,
                                   num_steps=req.num_steps, out_rate=rate)
        wav = _wav_bytes(audio, rate)
        if fmt == "mp3":
            return StreamingResponse(iter([_mp3_bytes(wav)]), media_type="audio/mpeg",
                                     headers=headers)
        return StreamingResponse(iter([wav]), media_type="audio/wav", headers=headers)

    def pcm_stream():
        for _clause, audio in _engine.stream_clauses(
                req.input, lang=lang, sid=sid, speed=req.speed,
                num_steps=req.num_steps, request_id=rid, out_rate=rate):
            yield to_s16le(_align(audio, rate))

    return StreamingResponse(
        pcm_stream(),
        media_type=f"audio/pcm;rate={rate};encoding=s16le",
        headers={**headers, "Cache-Control": "no-store"},
    )


@app.post("/tts")
async def tts(req: TtsRequest, authorization: str | None = Header(None)):
    """PocketTTS.cpp-compatible contract: raw float32-LE mono @ 24 kHz."""
    _check_auth(authorization)
    assert _engine is not None
    lang = _normalize_lang(None, req.model)
    sid = _resolve_sid(req.voice or _default_voice_for(lang))
    rid = uuid.uuid4().hex[:8]

    def f32_stream():
        for _clause, audio in _engine.stream_clauses(
                req.text, lang=lang, sid=sid, request_id=rid):
            yield _align(audio).astype("<f4").tobytes()

    return StreamingResponse(
        f32_stream(),
        media_type=f"audio/pcm;rate={SAMPLE_RATE};encoding=float;bits=32",
        headers={"X-Backend": "supertonic-sherpa", "X-Lang": lang,
                 "X-Voice": str(sid), "Cache-Control": "no-store"},
    )


@app.websocket("/v1/audio/speech/stream")
async def speech_stream(ws: WebSocket):
    """Streaming text in, streaming audio out.

    The client appends text as it becomes available (e.g. LLM tokens); the
    server synthesises every time a clause completes and pushes the audio
    immediately, so playback can start before the response text is finished.
    """
    assert _engine is not None
    await ws.accept()
    buffer = ""
    seq = 0
    total = 0.0
    lang = DEFAULT_LANG
    sid = _resolve_sid(DEFAULT_VOICE)

    async def emit(text: str) -> None:
        nonlocal seq, total
        audio = await _synth(text, lang, sid)
        if audio.size == 0:
            return
        await ws.send_json({"type": "audio", "seq": seq, "sample_rate": SAMPLE_RATE,
                            "chars": len(text), "audio_sec": round(audio.size / SAMPLE_RATE, 3)})
        await ws.send_bytes(to_s16le(_align(audio)))
        total += audio.size / SAMPLE_RATE
        seq += 1

    try:
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type")
            if kind == "text":
                lang = _normalize_lang(msg.get("lang"), None)
                sid = _resolve_sid(msg.get("voice"))
                buffer += msg.get("text", "")
                clauses = split_clauses(buffer, FIRST_CLAUSE_CHARS, REST_CLAUSE_CHARS)
                # Emit everything that is definitely complete; keep the tail.
                complete = clauses[:-1] if len(clauses) > 1 else []
                for clause in complete:
                    await emit(clause)
                if complete:
                    buffer = clauses[-1]
                elif buffer.rstrip().endswith((".", "!", "?", "…")):
                    for clause in clauses:
                        await emit(clause)
                    buffer = ""
            elif kind == "flush":
                text = buffer.strip()
                buffer = ""
                if text:
                    for clause in split_clauses(text, FIRST_CLAUSE_CHARS, REST_CLAUSE_CHARS):
                        await emit(clause)
            elif kind == "close":
                text = buffer.strip()
                if text:
                    for clause in split_clauses(text, FIRST_CLAUSE_CHARS, REST_CLAUSE_CHARS):
                        await emit(clause)
                await ws.send_json({"type": "done", "seq": seq,
                                    "total_sec": round(total, 3)})
                await ws.close()
                return
            else:
                await ws.send_json({"type": "error", "detail": f"unknown type {kind!r}"})
    except WebSocketDisconnect:
        return
    except Exception as exc:  # noqa: BLE001
        try:
            await ws.send_json({"type": "error", "detail": str(exc)[:300]})
        except Exception:  # noqa: BLE001
            pass


async def _synth(text: str, lang: str, sid: int) -> np.ndarray:
    import asyncio
    assert _engine is not None
    return await asyncio.to_thread(_engine.synthesize, text, lang, sid)
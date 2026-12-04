"""OpenAI-compatible /v1/audio/transcriptions on Sherpa-ONNX Whisper (standalone Cascade LLM service)."""

from __future__ import annotations

import asyncio
import hmac
import io
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from whisper_engine import SAMPLE_RATE, get_engine

API_KEY = os.environ.get("STT_API_KEY", "")
app = FastAPI(title="Cascade Sherpa-ONNX Whisper STT")


def _auth(authorization: str | None = Header(None)) -> None:
    if API_KEY and not hmac.compare_digest(authorization or "", f"Bearer {API_KEY}"):
        raise HTTPException(status_code=401, detail="unauthorized")


def _decode_16k_mono(raw: bytes, suffix: str) -> np.ndarray:
    if shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, f"in{suffix}")
            with open(src, "wb") as fh:
                fh.write(raw)
            res = subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", src, "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
                capture_output=True,
                timeout=300,
            )
            if res.returncode != 0:
                raise ValueError(res.stderr.decode(errors="replace").strip() or "ffmpeg failed")
            return np.frombuffer(res.stdout, dtype=np.float32).copy()
    data, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if rate != SAMPLE_RATE:
        n = int(len(mono) * SAMPLE_RATE / rate)
        mono = np.interp(np.linspace(0, len(mono) - 1, n), np.arange(len(mono)), mono).astype(np.float32)
    return mono


def _ts(sec: float, sep: str) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@app.get("/health")
def health() -> dict:
    eng = get_engine()
    return {"status": "healthy", "engine": "sherpa-onnx", "model": eng.model_id, "default_language": eng.default_language}


@app.get("/v1/models", dependencies=[Depends(_auth)])
def models() -> dict:
    eng = get_engine()
    now = int(time.time())
    return {"object": "list", "data": [{"id": i, "object": "model", "created": now, "owned_by": "sherpa-onnx"} for i in (eng.model_id, "whisper-1")]}


@app.post("/v1/audio/transcriptions", dependencies=[Depends(_auth)])
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(""),
    language: str | None = Form(None),
    response_format: str = Form("json"),
    prompt: str | None = Form(None),
):
    raw = await file.read()
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    try:
        audio = await asyncio.to_thread(_decode_16k_mono, raw, suffix)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"audio decode failed: {exc}") from exc
    result = await asyncio.to_thread(get_engine().transcribe_long, audio, language)
    segs = result["segments"]
    fmt = (response_format or "json").lower()
    if fmt == "text":
        return PlainTextResponse(result["text"])
    if fmt in ("srt", "vtt"):
        sep = "," if fmt == "srt" else "."
        blocks = [f"{i}\n{_ts(s['start'], sep)} --> {_ts(s['end'], sep)}\n{s['segment']}" for i, s in enumerate(segs, 1)]
        body = "\n\n".join(blocks) + "\n"
        return PlainTextResponse(body if fmt == "srt" else "WEBVTT\n\n" + body)
    if fmt == "verbose_json":
        return JSONResponse({"task": "transcribe", "language": result["language"], "duration": result["duration"], "text": result["text"], "segments": segs})
    return JSONResponse({"text": result["text"]})


if __name__ == "__main__":
    get_engine()
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "5092")), log_level="info")

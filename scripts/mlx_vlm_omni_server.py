#!/usr/bin/env python3
"""Launcher wrapper for `mlx_vlm.server` that adds `/v1/audio/speech` and
`/v1/audio/transcriptions` support for native Omni models (e.g. LFM3-Omni)
while preserving original `mlx-audio` behavior for dedicated STT/TTS models.
"""

from __future__ import annotations

import importlib
import os
import tempfile
import threading
from pathlib import Path
from typing import Optional

import anyio
import numpy as np
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

srv_app = importlib.import_module("mlx_vlm.server.app")
srv_audio = importlib.import_module("mlx_vlm.server.audio")
from mlx_vlm.generate import generate
from mlx_vlm.generate.audio import generate_audio

_METAL_LOCK = threading.Lock()
_ORIG_SPEECH = srv_audio.audio_speech_endpoint
_ORIG_TRANSCRIPTIONS = srv_audio.audio_transcriptions_endpoint


def _resolve_omni_model(model_name: Optional[str]):
    """Return `(model, processor)` if `model_name` (or the preloaded chat model)
    is a native `mlx_vlm` Omni/Audio model, else `None`."""
    loaded_name = getattr(srv_app.runtime, "loaded_model", None)
    candidates = [c for c in (model_name, loaded_name) if c]
    for name in candidates:
        try:
            model, processor, _ = srv_app.get_cached_model(
                name, model_kind="text_generation"
            )
        except Exception as exc:
            print(f"[omni-patch] get_cached_model({name!r}) failed: {exc}", flush=True)
            continue
        model_type = str(getattr(getattr(model, "config", None), "model_type", "")).lower()
        print(f"[omni-patch] resolved {name!r}: model_type={model_type!r}, joint={getattr(model, 'joint_audio_text_generation', False)}", flush=True)
        if (
            getattr(model, "joint_audio_text_generation", False)
            or callable(getattr(model, "generate_audio", None))
            or model_type in ("lfm3_omni", "lfm3_audio", "d1_lfm3_omni")
        ):
            return model, processor
    return None


def _build_tts_system_prompt(voice: Optional[str], lang: Optional[str]) -> str:
    parts = ["Perform TTS."]
    v = (voice or "").strip()
    if v and v.lower() not in ("default", "auto", "neutral"):
        parts.append(f"Use a {v} voice.")
    l = (lang or "").strip()
    if l and l.lower() not in ("auto", ""):
        parts.append(f"Speak in language '{l}'.")
    return " ".join(parts)


async def _omni_speech_endpoint(payload: srv_audio.AudioSpeechRequest, request: Request):
    resolved = _resolve_omni_model(payload.model)
    if resolved is None:
        return await _ORIG_SPEECH(payload, request)

    if not payload.input or not payload.input.strip():
        raise HTTPException(status_code=400, detail="Missing input.")

    model, processor = resolved
    lang = None
    try:
        raw_body = await request.json()
        if isinstance(raw_body, dict):
            lang = raw_body.get("lang") or raw_body.get("language") or payload.lang_code
    except Exception:
        lang = payload.lang_code

    sys_prompt = _build_tts_system_prompt(payload.voice, lang)
    prompt = processor.apply_chat_template(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": payload.input.strip()},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    max_tokens = payload.max_tokens or 1200

    def _run():
        with _METAL_LOCK:
            res = generate_audio(
                model,
                processor,
                prompt,
                generation_mode="audio",
                max_tokens=max_tokens,
            )
            if res.audio is None or getattr(res.audio, "size", 0) == 0:
                raise ValueError("Omni model did not produce audio frames.")
            wav_np = np.asarray(res.audio, dtype=np.float32)
            return srv_audio._encode_audio(wav_np, res.sample_rate, payload.response_format)

    try:
        encoded = await anyio.to_thread.run_sync(_run)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Omni speech generation failed: {exc}")

    fmt = payload.response_format or "wav"
    media_type = "audio/mpeg" if fmt == "mp3" else f"audio/{fmt}"
    return Response(
        content=encoded,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename=speech.{fmt}"},
    )


async def _omni_transcriptions_endpoint(request: Request):
    # Cache body on Request so original endpoint can re-read form if not Omni.
    await request.body()
    form = await request.form()
    model_name = str(form.get("model") or "").strip() or None
    resolved = _resolve_omni_model(model_name)
    if resolved is None:
        return await _ORIG_TRANSCRIPTIONS(request)

    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        raise HTTPException(status_code=400, detail="Missing audio 'file' field.")

    raw_bytes = await upload.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    filename = getattr(upload, "filename", None) or "audio.wav"
    suffix = Path(filename).suffix.lower() or ".wav"
    language = str(form.get("language") or "").strip()
    user_prompt = str(form.get("prompt") or "").strip()
    response_format = str(form.get("response_format") or "json").strip().lower()

    instruction = "Transcribe the spoken audio verbatim. Output only the transcription text."
    if language and language.lower() != "auto":
        instruction += f" Language: {language}."
    if user_prompt:
        instruction += f" Context: {user_prompt}"

    model, processor = resolved
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": instruction}]}],
            tokenize=False,
            add_generation_prompt=True,
        )

        def _run():
            with _METAL_LOCK:
                res = generate(
                    model,
                    processor,
                    prompt,
                    audio=[tmp_path],
                    max_tokens=1024,
                    temperature=0.0,
                )
                return (getattr(res, "text", "") or "").strip()

        text = await anyio.to_thread.run_sync(_run)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Omni transcription failed: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if response_format == "text":
        return PlainTextResponse(text)
    return JSONResponse({"text": text})


def _patch_routes():
    fastapi_app = getattr(srv_app, "app", srv_app)
    replaced = {
        "/audio/speech",
        "/v1/audio/speech",
        "/audio/transcriptions",
        "/v1/audio/transcriptions",
    }
    fastapi_app.router.routes = [
        r for r in fastapi_app.router.routes if getattr(r, "path", None) not in replaced
    ]
    inf_router = getattr(srv_app, "inference_router", None)
    if inf_router is not None:
        inf_router.routes = [
            r for r in inf_router.routes if getattr(r, "path", None) not in replaced
        ]
    before_len = len(fastapi_app.router.routes)
    fastapi_app.post("/audio/speech", response_model=None)(_omni_speech_endpoint)
    fastapi_app.post("/v1/audio/speech", response_model=None, include_in_schema=False)(
        _omni_speech_endpoint
    )
    fastapi_app.post("/audio/transcriptions", response_model=None)(
        _omni_transcriptions_endpoint
    )
    fastapi_app.post(
        "/v1/audio/transcriptions", response_model=None, include_in_schema=False
    )(_omni_transcriptions_endpoint)
    added = fastapi_app.router.routes[before_len:]
    fastapi_app.router.routes = added + fastapi_app.router.routes[:before_len]


if __name__ == "__main__":
    import uvicorn

    _patch_routes()
    _orig_uvicorn_run = uvicorn.run
    _patched_app = getattr(srv_app, "app", srv_app)

    def _run_with_patched_app(app_target, *args, **kwargs):
        if isinstance(app_target, str) and "mlx_vlm.server" in app_target:
            app_target = _patched_app
        return _orig_uvicorn_run(app_target, *args, **kwargs)

    uvicorn.run = _run_with_patched_app
    from mlx_vlm.server.cli import main as cli_main

    cli_main()

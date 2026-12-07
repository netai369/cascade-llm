"""Supertonic 3 engine (Sherpa-ONNX) with pipelined clause synthesis.

Design notes:
  * one ONNX session per language is unnecessary -- Supertonic is a single
    multilingual checkpoint selected via ``extra={"lang": ...}``
  * ``generate()`` is blocking and not reentrant -> all calls serialise on a
    lock, exactly like the Pocket cleanroom engine
  * model output is 44.1 kHz; every consumer contract in NetAI expects 24 kHz
    (PocketTTS float32 stream, PCM16 streaming, downstream 16 kHz resample), so
    each clause is resampled with soxr before it leaves the engine
  * metrics mirror server/gen.py so /metrics stays comparable
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Iterator

import numpy as np
import sherpa_onnx

from server.text_split import split_clauses

SAMPLE_RATE = 24000          # wire contract (PocketTTS-compatible)
FRAME_SAMPLES = 480          # 20 ms @ 24 kHz, same alignment contract
MODEL_SAMPLE_RATE = 44100    # Supertonic 3 native rate

LANGUAGES = (
    "ar", "bg", "cs", "da", "de", "el", "en", "es", "et", "fi",
    "fr", "hi", "hr", "hu", "id", "it", "ja", "ko", "lt", "lv",
    "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
)


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or x.size == 0:
        return x
    try:
        import soxr
        return np.asarray(soxr.resample(x, src, dst), dtype=np.float32)
    except Exception:  # noqa: BLE001 - fallback keeps the service usable
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(src, dst)
        return resample_poly(x, dst // g, src // g).astype(np.float32)


def to_s16le(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


# Telephony band-limiting. PSTN/G.711 band is ~300-3400 Hz, but a plain
# resample to 8 kHz only band-limits at the 4 kHz Nyquist. Supertonic's
# sibilants carry a lot of 3.4-4 kHz energy, which lands right at the edge and
# was reported as "extreme ess" on 8 kHz calls. A gentle FIR lowpass at the
# telephony band edge fixes it without touching the 16/24 kHz paths.
_TELEPHONY_LOWPASS_HZ = int(os.environ.get("SHERPA_TELEPHONY_LOWPASS_HZ", "3400"))
_FIR_TAPS = 63


def _lowpass_fir(cutoff_hz: float, rate: int) -> np.ndarray:
    n = np.arange(_FIR_TAPS) - (_FIR_TAPS - 1) / 2.0
    fc = cutoff_hz / rate
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    h *= np.blackman(_FIR_TAPS)
    return (h / h.sum()).astype(np.float32)


def _band_limit(x: np.ndarray, rate: int) -> np.ndarray:
    """Apply the telephony lowpass for narrowband targets only."""
    if rate > 8000 or _TELEPHONY_LOWPASS_HZ <= 0 or x.size < _FIR_TAPS:
        return x
    cutoff = min(_TELEPHONY_LOWPASS_HZ, 0.45 * rate)
    if cutoff >= 0.99 * (rate / 2.0):
        return x
    return np.convolve(x, _lowpass_fir(cutoff, rate), mode="same").astype(np.float32)


class SupertonicEngine:
    """One loaded Supertonic model; generation serialised by an internal lock."""

    def __init__(self, model_dir: str, threads: int = 4, num_steps: int = 8,
                 default_lang: str = "de", first_clause_chars: int = 45,
                 rest_clause_chars: int = 150):
        self.model_dir = model_dir
        self.threads = threads
        self.num_steps = num_steps
        self.default_lang = default_lang
        self.first_clause_chars = first_clause_chars
        self.rest_clause_chars = rest_clause_chars
        self._lock = threading.Lock()
        self._metrics: deque[dict] = deque(maxlen=1000)
        self._tts = self._load()

    # -- lifecycle ---------------------------------------------------------

    def _load(self) -> sherpa_onnx.OfflineTts:
        d = self.model_dir
        model = sherpa_onnx.OfflineTtsSupertonicModelConfig(
            duration_predictor=os.path.join(d, "duration_predictor.int8.onnx"),
            text_encoder=os.path.join(d, "text_encoder.int8.onnx"),
            vector_estimator=os.path.join(d, "vector_estimator.int8.onnx"),
            vocoder=os.path.join(d, "vocoder.int8.onnx"),
            tts_json=os.path.join(d, "tts.json"),
            unicode_indexer=os.path.join(d, "unicode_indexer.bin"),
            voice_style=os.path.join(d, "voice.bin"),
        )
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                supertonic=model, num_threads=self.threads,
                provider="cpu", debug=False,
            )
        )
        if not config.validate():
            raise RuntimeError("invalid Supertonic (Sherpa) model configuration")
        return sherpa_onnx.OfflineTts(config)

    @property
    def sample_rate(self) -> int:
        return MODEL_SAMPLE_RATE

    @property
    def num_speakers(self) -> int:
        return int(self._tts.num_speakers)

    # -- synthesis ---------------------------------------------------------

    def _generate(self, text: str, lang: str, sid: int, speed: float,
                  num_steps: int) -> np.ndarray:
        gen = sherpa_onnx.GenerationConfig()
        gen.sid = int(sid)
        gen.speed = float(speed)
        gen.num_steps = int(num_steps)
        gen.extra["lang"] = lang
        audio = self._tts.generate(text, gen)
        return np.asarray(audio.samples, dtype=np.float32)

    def synthesize(self, text: str, lang: str | None = None, sid: int = 0,
                   speed: float = 1.0, num_steps: int | None = None,
                   out_rate: int = SAMPLE_RATE) -> np.ndarray:
        """Full buffered synthesis, resampled to ``out_rate``.

        ``out_rate`` lets telephony ask for its native 8/16 kHz so the
        conversion happens once, with a proper anti-aliasing filter (soxr),
        instead of a naive linear decimation downstream.
        """
        lang = (lang or self.default_lang).lower()
        steps = num_steps or self.num_steps
        with self._lock:
            x = self._generate(text, lang, sid, speed, steps)
        return _band_limit(_resample(x, MODEL_SAMPLE_RATE, out_rate), out_rate)

    def stream_clauses(self, text: str, lang: str | None = None, sid: int = 0,
                       speed: float = 1.0, num_steps: int | None = None,
                       request_id: str | None = None,
                       out_rate: int = SAMPLE_RATE) -> Iterator[tuple[str, np.ndarray]]:
        """Yield ``(clause_text, float32@24k)`` per clause as soon as ready.

        This is the latency-critical path: the first clause is short, so the
        first bytes reach the client after one short generation instead of a
        full-utterance generation.
        """
        lang = (lang or self.default_lang).lower()
        steps = num_steps or self.num_steps
        clauses = split_clauses(text, self.first_clause_chars, self.rest_clause_chars)
        if not clauses:
            return

        t_start = time.perf_counter()
        first_at: float | None = None
        emitted: list[np.ndarray] = []

        for clause in clauses:
            with self._lock:
                raw = self._generate(clause, lang, sid, speed, steps)
            audio = _band_limit(_resample(raw, MODEL_SAMPLE_RATE, out_rate), out_rate)
            if audio.size == 0:
                continue
            if first_at is None:
                first_at = time.perf_counter()
            emitted.append(audio)
            yield clause, audio

        wall = time.perf_counter() - t_start
        total = np.concatenate(emitted) if emitted else np.zeros(0, np.float32)
        q = _evaluate(total, out_rate)
        self._metrics.append({
            "id": request_id, "lang": lang, "voice": sid,
            "num_steps": steps, "clauses": len(clauses),
            "ttfa_ms": None if first_at is None else round((first_at - t_start) * 1000),
            "wall_s": round(wall, 3),
            "rtfx": round(q["audio_sec"] / wall, 3) if wall > 0 else None,
            **q,
        })

    def metrics(self) -> dict:
        done = [m for m in self._metrics if m.get("audio_sec")]
        rtfx = sorted(m["rtfx"] for m in done if m.get("rtfx"))
        ttfa = sorted(m["ttfa_ms"] for m in self._metrics if m.get("ttfa_ms") is not None)
        agg: dict = {}
        if rtfx:
            agg["rtfx_median"] = round(rtfx[len(rtfx) // 2], 3)
            agg["rtfx_min"] = round(rtfx[0], 3)
        if ttfa:
            agg["ttfa_ms_median"] = round(ttfa[len(ttfa) // 2])
        return {"requests": len(self._metrics), **agg,
                "recent": list(self._metrics)[-20:]}


def _evaluate(x: np.ndarray, rate: int = SAMPLE_RATE) -> dict:
    """Same scalar metrics used across the Pocket work (drone/jump/NaN)."""
    if x.size == 0:
        return {"audio_sec": 0.0, "nan": 0, "peak": 0.0,
                "jump_rate_s": 0.0, "zcr_cv": None, "drone_flag": False}
    d = np.abs(np.diff(x.astype(np.float64)))
    jump = float(np.count_nonzero(d > 0.15) / (x.size / rate))
    win = max(1, rate // 100)
    n = (x.size // win) * win
    cv = None
    drone = False
    if n >= 2 * win:
        w = x[:n].reshape(-1, win)
        zcr = np.count_nonzero(np.diff(np.signbit(w), axis=1), axis=1).astype(np.float64)
        if zcr.mean() > 0:
            cv = float(zcr.std() / zcr.mean())
            drone = cv < 0.5
    return {"audio_sec": round(x.size / rate, 3),
            "nan": int(np.count_nonzero(~np.isfinite(x))),
            "peak": round(float(np.max(np.abs(x))), 4),
            "jump_rate_s": round(jump, 2),
            "zcr_cv": None if cv is None else round(cv, 3),
            "drone_flag": drone}
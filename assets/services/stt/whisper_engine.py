"""Sherpa-ONNX Whisper inference engine with thread-safe recognizer cache and VAD chunking."""

from __future__ import annotations

from collections import OrderedDict
import os
import threading
import time
from typing import Any

import numpy as np
import sherpa_onnx

try:
    import webrtcvad
except ImportError:
    webrtcvad = None

SAMPLE_RATE = 16000
MAX_CACHE_SIZE = 3


def _find_model_file(model_dir: str, candidates: tuple[str, ...], label: str) -> str:
    for name in candidates:
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"Missing Whisper {label} in {model_dir}; tried {candidates}"
    )


def normalize_language(language: str | None, default_lang: str) -> str:
    if not language:
        return default_lang
    lang = language.strip().lower()
    if lang in ("auto", "detect"):
        return ""
    if "-" in lang or "_" in lang:
        lang = lang.replace("_", "-").split("-", 1)[0]
    return lang or default_lang


def segment_speech(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    aggressiveness: int = 3,
    merge_gap_s: float = 0.6,
    pad_s: float = 0.15,
    max_chunk_s: float = 28.0,
    min_speech_s: float = 0.35,
    min_rms: float = 0.006,
) -> list[tuple[float, float]]:
    """Return [(start_s, end_s), ...] speech chunks each <= max_chunk_s."""
    total_dur = len(audio) / float(sample_rate)
    if total_dur <= 0.0:
        return []

    raw_spans: list[tuple[float, float]] = []
    if webrtcvad is None:
        raw_spans.append((0.0, total_dur))
    else:
        pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        frame_samples = int(sample_rate * 0.03)  # 30 ms = 480 samples
        vad = webrtcvad.Vad(aggressiveness)

        in_speech = False
        span_start = 0.0

        num_frames = len(pcm16) // frame_samples
        for i in range(num_frames):
            frame = pcm16[i * frame_samples : (i + 1) * frame_samples].tobytes()
            is_speech = vad.is_speech(frame, sample_rate)
            t = i * 0.03
            if is_speech and not in_speech:
                in_speech = True
                span_start = t
            elif not is_speech and in_speech:
                in_speech = False
                raw_spans.append((span_start, t))

        if in_speech:
            raw_spans.append((span_start, total_dur))

    if not raw_spans:
        return [(0.0, total_dur)] if total_dur <= 30.0 else []

    # Pad and merge nearby spans without exceeding max_chunk_s
    padded = [
        (max(0.0, s - pad_s), min(total_dur, e + pad_s))
        for s, e in raw_spans
        if (e - s) >= min_speech_s
    ]
    if not padded:
        return [(0.0, total_dur)] if total_dur <= 30.0 else []

    merged: list[tuple[float, float]] = []
    cur_s, cur_e = padded[0]
    for s, e in padded[1:]:
        if s - cur_e <= merge_gap_s and (e - cur_s) <= max_chunk_s:
            cur_e = max(cur_e, e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))

    # Hard/energy-aware split for any span still > max_chunk_s
    final_spans: list[tuple[float, float]] = []
    win = int(sample_rate * 0.1)  # 100 ms RMS window
    for s, e in merged:
        while (e - s) > max_chunk_s:
            search_start_t = s + min(18.0, max_chunk_s * 0.65)
            search_end_t = min(e, s + max_chunk_s)
            i0 = int(search_start_t * sample_rate)
            i1 = int(search_end_t * sample_rate)
            best_t = search_end_t
            best_rms = float("inf")
            for pos in range(i0, max(i0 + 1, i1 - win), win):
                rms = float(np.mean(audio[pos : pos + win] ** 2))
                if rms < best_rms:
                    best_rms = rms
                    best_t = (pos + win // 2) / float(sample_rate)
            final_spans.append((s, best_t))
            s = max(best_t - 0.1, s + 1.0)
        if e - s >= 0.05:
            i0 = max(0, int(round(s * sample_rate)))
            i1 = min(len(audio), int(round(e * sample_rate)))
            if i1 > i0 and float(np.sqrt(np.mean(audio[i0:i1] ** 2))) >= min_rms:
                final_spans.append((s, e))

    return final_spans


_HALLUCINATION_EXACT = {
    "musik",
    "music",
    "vielen dank.",
    "vielen dank",
    "danke.",
    "untertitel",
    "untertitel der amara.org-community",
}


def _is_hallucination(text: str, duration_s: float) -> bool:
    t = text.strip()
    if not t:
        return True
    if t.startswith("*") and (t.endswith("*") or duration_s < 2.5):
        return True
    if duration_s < 2.0 and t.lower() in _HALLUCINATION_EXACT:
        return True
    return False


class WhisperEngine:
    def __init__(self) -> None:
        self.model_dir = os.environ.get("WHISPER_MODEL_DIR", "/app/models")
        self.default_language = os.environ.get("WHISPER_DEFAULT_LANGUAGE", "de").strip().lower()
        self.num_threads = max(1, int(os.environ.get("WHISPER_NUM_THREADS", "4")))
        self.model_id = os.environ.get("WHISPER_MODEL_ID", "whisper-large-v3-turbo-german")

        self.encoder = _find_model_file(
            self.model_dir,
            ("encoder.int8.onnx", "encoder.onnx"),
            "encoder",
        )
        self.decoder = _find_model_file(
            self.model_dir,
            ("decoder.pc-int8.onnx", "decoder.int8.onnx", "decoder.onnx"),
            "decoder",
        )
        self.tokens = _find_model_file(self.model_dir, ("tokens.txt",), "tokens")

        self._lock = threading.Lock()
        self._recognizers: OrderedDict[tuple[str, str], sherpa_onnx.OfflineRecognizer] = OrderedDict()

        # Preload default language recognizer
        t0 = time.time()
        self._get_recognizer(self.default_language, "transcribe")
        print(
            f"[whisper] loaded {self.model_id} (lang={self.default_language or 'auto'}, "
            f"threads={self.num_threads}) in {time.time() - t0:.2f}s"
        )

    def _get_recognizer(self, language: str, task: str = "transcribe") -> sherpa_onnx.OfflineRecognizer:
        key = (language, task)
        if key in self._recognizers:
            self._recognizers.move_to_end(key)
            return self._recognizers[key]

        rec = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=self.encoder,
            decoder=self.decoder,
            tokens=self.tokens,
            language=language,
            task=task,
            num_threads=self.num_threads,
        )
        self._recognizers[key] = rec
        while len(self._recognizers) > MAX_CACHE_SIZE:
            self._recognizers.popitem(last=False)
        return rec

    def transcribe_chunk(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        task: str = "transcribe",
    ) -> str:
        if len(audio_16k) < int(SAMPLE_RATE * 0.1):
            return ""
        lang = normalize_language(language, self.default_language)
        samples = np.ascontiguousarray(audio_16k, dtype=np.float32)

        with self._lock:
            rec = self._get_recognizer(lang, task)
            stream = rec.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            rec.decode_stream(stream)
            return stream.result.text.strip()

    def transcribe_long(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        task: str = "transcribe",
    ) -> dict[str, Any]:
        lang = normalize_language(language, self.default_language)
        total_dur = len(audio_16k) / float(SAMPLE_RATE)
        spans = segment_speech(audio_16k, SAMPLE_RATE)
        segments: list[dict[str, Any]] = []
        texts: list[str] = []

        for s, e in spans:
            i0 = max(0, int(round(s * SAMPLE_RATE)))
            i1 = min(len(audio_16k), int(round(e * SAMPLE_RATE)))
            chunk = audio_16k[i0:i1]
            text = self.transcribe_chunk(chunk, language=lang, task=task)
            if text and not _is_hallucination(text, e - s):
                segments.append(
                    {
                        "start": round(s, 3),
                        "end": round(e, 3),
                        "segment": text,
                    }
                )
                texts.append(text)

        return {
            "text": " ".join(texts).strip(),
            "segments": segments,
            "duration": round(total_dur, 3),
            "language": lang or "auto",
        }


_engine_lock = threading.Lock()
_engine: WhisperEngine | None = None


def get_engine() -> WhisperEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = WhisperEngine()
    return _engine

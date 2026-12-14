"""Presidio + spaCy PII detection service for the Cascade gateway (`/detect`).

Context-aware NER for German and English, plus regex recognizers for German
structured identifiers and deterministic email/URL handling. Spawned as a
loopback-only child by `src/services.rs`; `PII_NER_API_KEY` adds bearer auth.
"""

from __future__ import annotations

import hmac
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml
from fastapi import FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from presidio_analyzer import (
    AnalyzerEngine,
    Pattern,
    PatternRecognizer,
    RecognizerRegistry,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider

logger = logging.getLogger("pii-ner")

SERVICE = "pii-ner"
SUPPORTED_LANGUAGES = ["en", "de", "es", "it", "pl"]
DEFAULT_LANGUAGE = os.environ.get("PII_NER_DEFAULT_LANGUAGE", "de")
MODEL_NAMES = ["de_core_news_md", "en_core_web_sm"]
# No bundled models for es/it/pl: they reuse the English pipeline while the
# language-specific pattern recognizers (NIF, codice fiscale, PESEL, ...) run.
MODEL_BY_LANGUAGE = {
    "de": "de_core_news_md",
    "en": "en_core_web_sm",
    "es": "en_core_web_sm",
    "it": "en_core_web_sm",
    "pl": "en_core_web_sm",
}
API_KEY = os.environ.get("PII_NER_API_KEY", "")
ALLOWLIST_PATH = os.environ.get("ALLOWLIST_PATH", "")
DEFAULT_SCORE_THRESHOLD = float(os.environ.get("PII_NER_SCORE_THRESHOLD", "0.35"))

URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE)

# Presidio ships no German recognizers for these structured identifiers.
GERMAN_PATTERNS = [
    ("de_iban", "IBAN_CODE", r"DE[0-9]{2}[0-9]{8}[0-9]{10}", 0.85),
    ("de_nrp", "NRP", r"[A-Z]{2}[0-9]{9}", 0.6),
    ("de_phone", "PHONE_NUMBER", r"(\+|\d)[0-9 /()-]{7,20}", 0.5),
]
ALLOWLIST_KEYS = ("allow_list", "allowlist", "allow", "terms")

_analyzer: Optional[AnalyzerEngine] = None
_allowlist = None  # assigned after Allowlist is defined
_analyze_lock = threading.Lock()


def _build_analyzer() -> AnalyzerEngine:
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [
                {"lang_code": lang, "model_name": model}
                for lang, model in MODEL_BY_LANGUAGE.items()
            ],
        }
    )
    nlp_engine = provider.create_engine()
    registry = RecognizerRegistry()
    registry.load_predefined_recognizers(
        nlp_engine=nlp_engine, languages=SUPPORTED_LANGUAGES
    )
    # Emails and URLs are handled deterministically below so that URL parts
    # never surface as PII and no detector fires inside a URL twice.
    for name in ("EmailRecognizer", "UrlRecognizer"):
        try:
            registry.remove_recognizer(name)
        except Exception:  # noqa: BLE001 - registry API varies across releases
            logger.debug("recognizer %s not registered", name)
    email = Pattern(name="email_regex", regex=EMAIL_PATTERN.pattern, score=0.7)
    for language in SUPPORTED_LANGUAGES:
        registry.add_recognizer(
            PatternRecognizer(
                supported_entity="EMAIL_ADDRESS",
                name=f"RegexEmailRecognizer_{language}",
                patterns=[email],
                supported_language=language,
                context=["email", "e-mail", "mail"],
            )
        )
    for name, entity, regex, score in GERMAN_PATTERNS:
        registry.add_recognizer(
            PatternRecognizer(
                supported_entity=entity,
                name=name,
                patterns=[Pattern(name=name, regex=regex, score=score)],
                supported_language="de",
            )
        )
    return AnalyzerEngine(
        registry=registry,
        nlp_engine=nlp_engine,
        supported_languages=SUPPORTED_LANGUAGES,
        default_score_threshold=DEFAULT_SCORE_THRESHOLD,
    )


class Allowlist:
    """Optional YAML allowlist that is re-read when the file changes."""

    def __init__(self, path: str) -> None:
        self._path = Path(path) if path else None
        self._mtime: Optional[float] = None
        self._terms: frozenset[str] = frozenset()

    def terms(self) -> frozenset[str]:
        if self._path is None:
            return frozenset()
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            # The allowlist is optional: missing/unreadable means "no entries".
            return frozenset()
        if mtime != self._mtime:
            self._terms = self._parse()
            self._mtime = mtime
        return self._terms

    def _parse(self) -> frozenset[str]:
        try:
            data = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 - a broken file must not break /detect
            logger.warning("allowlist %s ignored: %s", self._path, exc)
            return frozenset()
        return frozenset(t.casefold() for t in _allowlist_values(data) if t)


def _allowlist_values(data: Any) -> list[str]:
    if isinstance(data, str):
        return [data.strip()]
    if isinstance(data, list):
        return [str(v).strip() for v in data if isinstance(v, (str, int, float))]
    if isinstance(data, dict):
        if any(key in data for key in ALLOWLIST_KEYS):
            values: list[str] = []
            for key in ALLOWLIST_KEYS:
                if key in data:
                    values.extend(_allowlist_values(data[key]))
            return values
        # Also accept an entity -> [terms] mapping.
        values = []
        for value in data.values():
            if isinstance(value, (list, dict)):
                values.extend(_allowlist_values(value))
        return values
    return []


_allowlist = Allowlist(ALLOWLIST_PATH)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _analyzer
    _analyzer = _build_analyzer()
    logger.info(
        "loaded Presidio/spaCy %s for %s (default=%s)",
        MODEL_NAMES,
        SUPPORTED_LANGUAGES,
        DEFAULT_LANGUAGE,
    )
    if not API_KEY:
        logger.warning("PII_NER_API_KEY unset: /detect accepts unauthenticated calls")
    yield


app = FastAPI(title="cascade pii ner", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _invalid_body(_request: Any, _exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": "invalid request body"})


def _check_auth(authorization: Optional[str], x_api_key: Optional[str]) -> None:
    if not API_KEY:
        # The gateway spawns this on loopback; exposing the port requires a key.
        return
    supplied = ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    elif x_api_key:
        supplied = x_api_key.strip()
    if not hmac.compare_digest(supplied, API_KEY):
        raise HTTPException(status_code=401, detail="unauthorized")


class DetectRequest(BaseModel):
    text: str
    language: Optional[str] = None
    entities: Optional[list[str]] = None
    score_threshold: Optional[float] = None


def _normalize_language(language: Optional[str]) -> str:
    candidate = (
        (language or DEFAULT_LANGUAGE).strip().lower().replace("_", "-").split("-")[0]
    )
    if candidate not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"language must be one of {SUPPORTED_LANGUAGES}",
        )
    return candidate


def _regex_spans(pattern: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def _overlaps(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in spans)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "healthy", "service": SERVICE, "models": MODEL_NAMES}


@app.post("/detect")
def detect(
    req: DetectRequest,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
) -> dict[str, Any]:
    _check_auth(authorization, x_api_key)
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="text must be a non-empty string")
    if req.score_threshold is not None and not 0.0 <= req.score_threshold <= 1.0:
        raise HTTPException(
            status_code=400, detail="score_threshold must be between 0 and 1"
        )
    language = _normalize_language(req.language)
    wanted = [e.strip() for e in req.entities if e and e.strip()] if req.entities else None
    threshold = (
        DEFAULT_SCORE_THRESHOLD if req.score_threshold is None else req.score_threshold
    )
    assert _analyzer is not None

    url_spans = _regex_spans(URL_PATTERN, req.text)
    with _analyze_lock:
        results = _analyzer.analyze(
            text=req.text,
            language=language,
            entities=wanted,
            score_threshold=threshold,
        )

    allow = _allowlist.terms()
    entities: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()

    def add(entity_type: str, start: int, end: int, score: float) -> None:
        value = req.text[start:end]
        if not value.strip() or value.strip().casefold() in allow:
            return
        key = (entity_type, start, end)
        if key in seen:
            return
        seen.add(key)
        entities.append(
            {
                "entity_type": entity_type,
                "start": start,
                "end": end,
                "score": float(score),
                "text": value,
            }
        )

    # Pre-pass: emails are recognized here, never inside URLs.
    if (wanted is None or "EMAIL_ADDRESS" in wanted) and threshold <= 0.7:
        for start, end in _regex_spans(EMAIL_PATTERN, req.text):
            if not _overlaps((start, end), url_spans):
                add("EMAIL_ADDRESS", start, end, 0.7)

    for result in results:
        if result.entity_type == "EMAIL_ADDRESS":
            continue  # the regex pre-pass is authoritative
        span = (result.start, result.end)
        if _overlaps(span, url_spans):
            continue
        add(result.entity_type, result.start, result.end, result.score)

    entities.sort(key=lambda e: (e["start"], e["end"], e["entity_type"]))
    return {"entities": entities, "count": len(entities)}

"""Multilingual clause splitting for pipelined synthesis.

Supertonic is non-autoregressive: one ``generate()`` call returns the complete
waveform and the Sherpa progress callback fires exactly once (at progress 1.0).
Measured on this host, a 2 s clause needs ~180 ms at ``num_steps=2`` and
~340 ms at ``num_steps=4``. There is therefore no mid-utterance frame
streaming to exploit, and low time-to-first-audio has to come from splitting
the text into clauses and synthesising them back to back, emitting each one as
soon as it is finished.

The first clause is split more aggressively than the rest: time-to-first-audio
is dominated by it, while later clauses can stay longer for better prosody.
"""

from __future__ import annotations

import re

# Sentence ends (Latin + common European punctuation), keeping the punctuation.
_SENT_END = re.compile(r'(?<=[.!?\u2026])\s+')
# Clause separators used to shrink an over-long sentence.
_CLAUSE_SEP = re.compile(r'(?<=[,;:\u2014\u2013])\s+')
_WS = re.compile(r'\s+')


def _hard_split(segment: str, limit: int) -> list[str]:
    """Split a still-too-long fragment on spaces near ``limit``."""
    out: list[str] = []
    while len(segment) > limit:
        cut = segment.rfind(" ", 0, limit)
        if cut <= 20:
            cut = limit
        out.append(segment[:cut].strip())
        segment = segment[cut:].lstrip()
    if segment:
        out.append(segment)
    return out


def _split_unit(unit: str, limit: int) -> list[str]:
    """Greedily merge clause fragments up to ``limit`` chars."""
    if len(unit) <= limit:
        return [unit]
    pieces = _CLAUSE_SEP.split(unit)
    merged: list[str] = []
    current = ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= limit:
            current = f"{current} {piece}"
        else:
            merged.append(current)
            current = piece
    if current:
        merged.append(current)
    out: list[str] = []
    for part in merged:
        out.extend(_hard_split(part, limit) if len(part) > limit else [part])
    return [p for p in out if p]


def split_clauses(text: str, first_max: int = 45,
                  rest_max: int = 150) -> list[str]:
    """Return clauses ready for pipelined synthesis.

    ``first_max`` bounds the first clause (latency), ``rest_max`` the rest
    (prosody/throughput).
    """
    text = _WS.sub(" ", (text or "").strip())
    if not text:
        return []

    units = [u.strip() for u in _SENT_END.split(text) if u.strip()]
    clauses: list[str] = []
    for unit in units:
        clauses.extend(_split_unit(unit, rest_max))

    if clauses and len(clauses[0]) > first_max:
        clauses = _split_unit(clauses[0], first_max) + clauses[1:]
    return clauses
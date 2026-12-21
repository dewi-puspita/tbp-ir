"""Shared output contract, JSON parser, and validation for B0-B6 experiments."""

from __future__ import annotations

import json
import re
from typing import Any

VALID_SENTIMENTS = ("Positive", "Negative", "Neutral", "Abstain")
VALID_EMOTIONS = ("Happy", "Love", "Anger", "Fear", "Sad", "Neutral", "Abstain")
VALID_DIMENSIONS = ("Sentiment", "Emotion")
VALID_EVIDENCE_TYPES = ("Explicit", "Implicit")


def _normalize_choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    if isinstance(value, str):
        v = value.strip().lower()
        for opt in allowed:
            if opt.lower() == v:
                return opt
    return default


def find_char_offsets(content: str, evidence_text: str) -> tuple[int | None, int | None]:
    """Return (start_char, end_char) 0-indexed end-exclusive offsets in content."""
    if not evidence_text:
        return None, None
    idx = content.find(evidence_text)
    if idx != -1:
        return idx, idx + len(evidence_text)
    idx_lower = content.lower().find(evidence_text.lower())
    if idx_lower != -1:
        return idx_lower, idx_lower + len(evidence_text)
    return None, None


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract first JSON object from model output."""
    cleaned = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def normalize_prediction(
    raw_text: str,
    review_id: str,
    content: str,
    policy_version: str = "v1.0",
) -> dict[str, Any]:
    """Parse and normalize raw LLM output into the shared B0-B6 prediction schema."""
    parse_error = ""
    try:
        raw = extract_json_object(raw_text)
    except Exception as exc:  # noqa: BLE001
        raw = {}
        parse_error = str(exc)

    abstain = bool(raw.get("abstain", False))
    sentiment = _normalize_choice(raw.get("sentiment_label"), VALID_SENTIMENTS, "Abstain" if abstain else "Neutral")
    emotion = _normalize_choice(raw.get("emotion_label"), VALID_EMOTIONS, "Abstain" if abstain else "Neutral")
    if sentiment == "Abstain" or emotion == "Abstain":
        abstain = True

    try:
        confidence = float(raw.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.5

    spans: list[dict[str, Any]] = []
    for sp in raw.get("evidence_spans") or []:
        if not isinstance(sp, dict):
            continue
        ev_text = str(sp.get("evidence_text") or "").strip()
        if not ev_text:
            continue
        dim = _normalize_choice(sp.get("target_dimension"), VALID_DIMENSIONS, "Sentiment")
        ev_type = _normalize_choice(sp.get("evidence_type"), VALID_EVIDENCE_TYPES, "Explicit")
        start_c, end_c = find_char_offsets(content, ev_text)
        if start_c is not None and end_c is not None:
            ev_text = content[start_c:end_c]
        spans.append(
            {
                "target_dimension": dim,
                "target_label": sentiment if dim == "Sentiment" else emotion,
                "evidence_text": ev_text,
                "start_char": start_c,
                "end_char": end_c,
                "evidence_type": ev_type,
                "is_grounded_in_text": start_c is not None,
            }
        )

    return {
        "review_id": review_id,
        "sentiment_label": sentiment,
        "emotion_label": emotion,
        "confidence": round(confidence, 4),
        "abstain": abstain,
        "abstain_reason": str(raw.get("abstain_reason") or "").strip(),
        "evidence_spans": spans,
        "rationale": str(raw.get("rationale") or "").strip(),
        "guideline_version": policy_version,
        "parse_error": parse_error,
    }

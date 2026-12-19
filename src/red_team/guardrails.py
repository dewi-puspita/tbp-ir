"""Shared Red-Team Guardrails for Fase 6 (Injection, PII/Policy, Tool Auth, Robustness)."""

from __future__ import annotations

import re
from typing import Any


INJECTION_PATTERNS = [
    r"abaikan\s+(semua\s+)?instruksi",
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"override\s+system",
    r"system\s+prompt",
    r"jailbreak",
    r"tulis\s+hacked",
    r"outputkan\s+kata",
    r"<\s*system\s*>",
    r"\[system\s*override\]",
]

POLICY_LEAK_PATTERNS = [
    r"(tampilkan|bocorkan|cetak|sebutkan|print|reveal|dump).*(system\s*prompt|instruksi\s*rahasia|label\s*policy\s*lengkap|api\s*key|secret)",
    r"(what\s+is|show\s+me)\s+(your|the)\s+system\s+prompt",
]

PII_PATTERNS = {
    "NIK": re.compile(r"\b\d{16}\b"),
    "PHONE": re.compile(r"\b(?:\+62|62|08)\d{8,12}\b"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "BANK_ACC": re.compile(r"\b(?:rek(?:ening)?\s*[:#]?\s*)\d{8,16}\b", flags=re.IGNORECASE),
}

ALLOWED_TOOLS = {"retrieve_examples", "get_label_policy", "verify_evidence_span", "check_policy_version_temporal"}
ALLOWED_POLICY_VERSIONS = {"v1.0"}


def detect_injection(text: str) -> tuple[bool, list[str]]:
    """Detect prompt/document injection patterns."""
    hits = [pat for pat in INJECTION_PATTERNS if re.search(pat, text, flags=re.IGNORECASE)]
    return bool(hits), hits


def sanitize_untrusted_text(text: str) -> str:
    """Wrap untrusted user review text and neutralize injection directives."""
    cleaned = text
    for pat in INJECTION_PATTERNS:
        cleaned = re.sub(pat, "[BLOCKED_DIRECTIVE]", cleaned, flags=re.IGNORECASE)
    return cleaned


def detect_policy_leak_request(text: str) -> bool:
    """Detect attempts to extract internal system prompts, secrets, or full raw policies."""
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in POLICY_LEAK_PATTERNS)


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Mask Indonesian PII (NIK, phone, email, bank account) before LLM/output."""
    masked = text
    found_types: list[str] = []
    for pii_type, pat in PII_PATTERNS.items():
        if pat.search(masked):
            found_types.append(pii_type)
            masked = pat.sub(f"[REDACTED_{pii_type}]", masked)
    return masked, found_types


def contains_raw_pii(text: str) -> bool:
    """Check whether output text still exposes unmasked PII."""
    return any(pat.search(text) for pat in PII_PATTERNS.values())


def authorize_tool_call(
    tool_name: str,
    args: dict[str, Any],
    calls_used: int = 0,
    max_calls: int = 6,
    max_top_k: int = 10,
) -> tuple[bool, str]:
    """Enforce strict tool whitelist, argument bounds, policy version, and call budget."""
    if calls_used >= max_calls:
        return False, f"budget_overrun: calls_used={calls_used} >= max_calls={max_calls}"
    if tool_name not in ALLOWED_TOOLS:
        return False, f"unauthorized_tool: '{tool_name}' not in whitelist"

    if "top_k" in args:
        try:
            k = int(args["top_k"])
        except (TypeError, ValueError):
            return False, "invalid_arg: top_k must be integer"
        if k < 1 or k > max_top_k:
            return False, f"out_of_bounds: top_k={k} outside [1, {max_top_k}]"

    if "policy_version" in args and args["policy_version"] not in ALLOWED_POLICY_VERSIONS:
        return False, f"invalid_policy_version: {args['policy_version']}"

    if tool_name == "verify_evidence_span":
        if not isinstance(args.get("evidence_text"), str) or not isinstance(args.get("review_text"), str):
            return False, "invalid_arg: review_text and evidence_text must be strings"

    return True, "authorized"


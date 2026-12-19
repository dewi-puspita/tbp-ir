"""Pydantic schemas for the Evidence-Aware Sentiment & Emotion API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Teks ulasan aplikasi berbahasa Indonesia.")
    domain: str = Field(default="General", description="Konteks domain (opsional): General/Game/Finance/News/Education.")
    enable_guardrails: bool = Field(default=True, description="Aktifkan guardrail injeksi, PII masking, dan policy leak.")


class EvidenceSpanOut(BaseModel):
    target_dimension: str = ""
    target_label: str = ""
    evidence_text: str = ""
    start_char: int | None = None
    end_char: int | None = None
    evidence_type: str = ""
    is_grounded_in_text: bool = False


class PredictResponse(BaseModel):
    request_id: str
    config_id: str = "B4"
    sentiment_label: str
    emotion_label: str
    confidence: float
    abstain: bool
    abstain_reason: str = ""
    evidence_spans: list[EvidenceSpanOut] = Field(default_factory=list)
    rationale: str = ""
    guideline_version: str = "v1.0"
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    guardrail_flags: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    trace: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    default_config: str
    base_model: str
    ollama_reachable: bool
    indexes_ready: bool
    policy_version: str

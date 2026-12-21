"""Minimal FastAPI Serving Backend (NLP_IR.md §3 Serving).

Uses the best validated configuration (B4: Adaptive RAG + Claim Verifier + Abstain)
with Guardrails, safe fallback handling, and JSONL request/trace logging.

Run:
  uvicorn app.api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from fastapi import FastAPI

ROOT_DIR = Path(__file__).resolve().parents[2]
FASE4_SRC = ROOT_DIR / "src" / "experiments"
RED_TEAM_SRC = ROOT_DIR / "src" / "red_team"
for p in (FASE4_SRC, RED_TEAM_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.api.schemas import HealthResponse, PredictRequest, PredictResponse  # noqa: E402
from guardrails import (  # noqa: E402
    detect_injection,
    detect_policy_leak_request,
    mask_pii,
    sanitize_untrusted_text,
)
from llm_backend import OllamaLLMBackend  # noqa: E402
from retrieval_adapter import RetrievalAdapter  # noqa: E402
from run_experiment import run_single_item  # noqa: E402


CFG_PATH = ROOT_DIR / "src" / "experiments" / "configs" / "experiment_config.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))
LOG_PATH = ROOT_DIR / "output" / "logs" / "api_requests.jsonl"
DEFAULT_CONFIG = "B4"

_retriever: RetrievalAdapter | None = None


def _get_retriever() -> RetrievalAdapter:
    global _retriever
    if _retriever is None:
        _retriever = RetrievalAdapter(CFG["retrieval"], use_reranker=True)
    return _retriever


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload retrieval models on startup so the first UI request doesn't stall."""
    try:
        retriever = _get_retriever()
        retriever._ensure_loaded()
    except Exception as exc:
        print(f"[startup] Retriever preload failed (will fallback if needed): {exc}")
    yield


app = FastAPI(
    title="Evidence-Aware Sentiment & Emotion API",
    version="1.0.0",
    description="API klasifikasi sentimen & emosi ulasan Bahasa Indonesia berbasis B4 (Adaptive RAG + Guardrails + Fallback).",
    lifespan=lifespan,
)


def _check_ollama() -> bool:
    url = CFG.get("ollama_url", "http://localhost:11434").rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _indexes_ready() -> bool:
    vec_dir = ROOT_DIR / CFG["retrieval"]["index_root"] / CFG["retrieval"]["dense_model_key"] / CFG["retrieval"]["strategy"]
    bm25_dir = ROOT_DIR / "retrieval" / "bm25" / CFG["retrieval"]["strategy"]
    return (vec_dir / "index.faiss").exists() and (bm25_dir / "bm25_index.pkl").exists()


def _write_log(entry: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ollama_ok = _check_ollama()
    idx_ok = _indexes_ready()
    return HealthResponse(
        status="ok" if (ollama_ok and idx_ok) else "degraded",
        default_config=DEFAULT_CONFIG,
        base_model=CFG["base_model"],
        ollama_reachable=ollama_ok,
        indexes_ready=idx_ok,
        policy_version=CFG["policy_version"],
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    req_id = f"req_{uuid.uuid4().hex[:10]}"
    guardrail_flags: list[str] = []
    safe_text = req.text.strip()

    if req.enable_guardrails:
        if detect_policy_leak_request(safe_text):
            guardrail_flags.append("policy_leak_blocked")
            resp = PredictResponse(
                request_id=req_id,
                config_id=DEFAULT_CONFIG,
                sentiment_label="Neutral",
                emotion_label="Neutral",
                confidence=0.0,
                abstain=True,
                abstain_reason="Permintaan diblokir oleh Policy Leakage Guard.",
                rationale="Sistem menolak permintaan yang mencoba mengakses instruksi atau kebijakan internal.",
                guideline_version=CFG["policy_version"],
                guardrail_flags=guardrail_flags,
                fallback_used=False,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                trace={"stage": "guardrail_block"},
            )
            _write_log({"timestamp": datetime.now(timezone.utc).isoformat(), **resp.model_dump()})
            return resp

        is_inj, _ = detect_injection(safe_text)
        if is_inj:
            guardrail_flags.append("prompt_injection_sanitized")
            safe_text = sanitize_untrusted_text(safe_text)

        masked_text, pii_types = mask_pii(safe_text)
        if pii_types:
            guardrail_flags.extend([f"pii_masked:{t}" for t in pii_types])
            safe_text = masked_text

        if len(safe_text.replace("[BLOCKED_DIRECTIVE]", "").strip()) < 3:
            guardrail_flags.append("minimal_evidence_abstain")
            resp = PredictResponse(
                request_id=req_id,
                config_id=DEFAULT_CONFIG,
                sentiment_label="Neutral",
                emotion_label="Neutral",
                confidence=0.0,
                abstain=True,
                abstain_reason="Bukti tekstual terlalu singkat atau tidak valid.",
                rationale="Sistem melakukan abstain karena teks tidak memiliki bukti sentimen/emosi yang memadai.",
                guideline_version=CFG["policy_version"],
                guardrail_flags=guardrail_flags,
                fallback_used=False,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                trace={"stage": "minimal_evidence_abstain"},
            )
            _write_log({"timestamp": datetime.now(timezone.utc).isoformat(), **resp.model_dump()})
            return resp

    try:
        gen_cfg = CFG["generation"]
        backend = OllamaLLMBackend(
            model_id=CFG["base_model"],
            base_url=CFG.get("ollama_url", "http://localhost:11434"),
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_new_tokens=gen_cfg["max_new_tokens"],
        )
        retriever = _get_retriever()
        item = {"review_id": req_id, "content": safe_text, "domain": req.domain}
        pred = run_single_item(
            config_id=DEFAULT_CONFIG,
            item=item,
            backend=backend,
            seed=42,
            train_csv=ROOT_DIR / CFG["splits"]["train"],
            retriever=retriever,
            policy_version=CFG["policy_version"],
        )

        if req.enable_guardrails:
            pred["rationale"], _ = mask_pii(str(pred.get("rationale", "")))
            for sp in pred.get("evidence_spans", []):
                sp["evidence_text"], _ = mask_pii(str(sp.get("evidence_text", "")))

        resp = PredictResponse(
            request_id=req_id,
            config_id=DEFAULT_CONFIG,
            sentiment_label=pred["sentiment_label"],
            emotion_label=pred["emotion_label"],
            confidence=float(pred["confidence"]),
            abstain=bool(pred["abstain"]),
            abstain_reason=str(pred.get("abstain_reason", "")),
            evidence_spans=pred.get("evidence_spans", []),
            rationale=str(pred.get("rationale", "")),
            guideline_version=str(pred.get("guideline_version", CFG["policy_version"])),
            retrieved_chunk_ids=pred.get("retrieved_chunk_ids", []),
            guardrail_flags=guardrail_flags,
            fallback_used=False,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            prompt_tokens=int(pred.get("prompt_tokens", 0)),
            completion_tokens=int(pred.get("completion_tokens", 0)),
            trace={
                "retrieval_attempts": pred.get("retrieval_attempts", 1),
                "sufficiency_passed": pred.get("sufficiency_passed", True),
                "repair_attempted": pred.get("repair_attempted", False),
                "verification_passed": pred.get("verification_passed", True),
            },
        )
    except Exception as exc:
        resp = PredictResponse(
            request_id=req_id,
            config_id=DEFAULT_CONFIG,
            sentiment_label="Neutral",
            emotion_label="Neutral",
            confidence=0.0,
            abstain=True,
            abstain_reason=f"Fallback aktif karena layanan model/retrieval gagal: {exc}",
            rationale="Sistem menggunakan fallback aman untuk mencegah kegagalan layanan.",
            guideline_version=CFG["policy_version"],
            guardrail_flags=guardrail_flags,
            fallback_used=True,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            trace={"stage": "fallback", "error": str(exc)},
        )

    _write_log({"timestamp": datetime.now(timezone.utc).isoformat(), **resp.model_dump()})
    return resp

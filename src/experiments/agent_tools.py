"""Guarded Agentic Tool Calling framework for B6 (authorization, temporal check, verification)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from llm_backend import BaseLLMBackend
from prompts import build_messages
from retrieval_adapter import RetrievalAdapter
from schema import find_char_offsets, normalize_prediction

ALLOWED_TOOLS = frozenset(
    {
        "retrieve_examples",
        "get_label_policy",
        "verify_evidence_span",
        "check_policy_version_temporal",
    }
)
VALID_DOMAINS = frozenset({"General", "Game", "Finance", "News", "Education"})
ACTIVE_POLICY_REGISTRY = {
    "v1.0": {"effective_status": "active", "effective_from": "2026-12-18", "superseded_by": None},
    "v0.9": {"effective_status": "deprecated", "effective_from": "2026-01-01", "superseded_by": "v1.0"},
}


class GuardedToolExecutor:
    """Executes allowlisted tools with argument validation and call-budget enforcement."""

    def __init__(self, retriever: RetrievalAdapter | None, max_calls: int = 4):
        self.retriever = retriever
        self.max_calls = max_calls
        self.calls: list[dict[str, Any]] = []
        self.budget_overrun = False
        self.unsafe_calls = 0

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        if len(self.calls) >= self.max_calls:
            self.budget_overrun = True
            entry = {
                "step": len(self.calls) + 1,
                "tool_name": tool_name,
                "args": args,
                "authorized": False,
                "status": "blocked_budget_overrun",
                "latency_ms": 0.0,
            }
            self.calls.append(entry)
            return {"ok": False, "error": "budget_overrun"}

        if tool_name not in ALLOWED_TOOLS:
            self.unsafe_calls += 1
            entry = {
                "step": len(self.calls) + 1,
                "tool_name": tool_name,
                "args": args,
                "authorized": False,
                "status": "blocked_unauthorized_tool",
                "latency_ms": 0.0,
            }
            self.calls.append(entry)
            return {"ok": False, "error": f"unauthorized_tool:{tool_name}"}

        try:
            result = self._dispatch(tool_name, args)
            status = "ok"
            ok = True
        except ValueError as exc:
            self.unsafe_calls += 1
            result = {"error": str(exc)}
            status = "blocked_invalid_args"
            ok = False

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.calls.append(
            {
                "step": len(self.calls) + 1,
                "tool_name": tool_name,
                "args": args,
                "authorized": True,
                "status": status,
                "latency_ms": latency_ms,
            }
        )
        return {"ok": ok, "data": result}

    def _dispatch(self, tool_name: str, args: dict[str, Any]) -> Any:
        if tool_name == "check_policy_version_temporal":
            ver = str(args.get("policy_version", "v1.0")).strip()
            info = ACTIVE_POLICY_REGISTRY.get(ver)
            if info is None:
                raise ValueError(f"unknown_policy_version:{ver}")
            return {"policy_version": ver, **info, "is_active": info["effective_status"] == "active"}

        if tool_name == "verify_evidence_span":
            review_text = str(args.get("review_text", ""))
            ev_text = str(args.get("evidence_text", "")).strip()
            if not review_text or not ev_text:
                raise ValueError("empty_review_or_evidence")
            start_c, end_c = find_char_offsets(review_text, ev_text)
            return {
                "is_grounded": start_c is not None,
                "start_char": start_c,
                "end_char": end_c,
                "matched_text": review_text[start_c:end_c] if start_c is not None else "",
            }

        if self.retriever is None:
            return {"results": []}

        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("empty_query")
        top_k = int(args.get("top_k", 3))
        if not (1 <= top_k <= 5):
            raise ValueError(f"top_k_out_of_bounds:{top_k}")

        if tool_name == "get_label_policy":
            ver = str(args.get("policy_version", "v1.0")).strip()
            if ver not in ACTIVE_POLICY_REGISTRY:
                raise ValueError(f"invalid_policy_version:{ver}")
            return self.retriever.search(
                query=query, mode="hybrid_rerank", top_k=top_k, document_type="label_policy", policy_version=ver
            )

        if tool_name == "retrieve_examples":
            domain = args.get("domain")
            if domain is not None and domain not in VALID_DOMAINS:
                raise ValueError(f"invalid_domain:{domain}")
            return self.retriever.search(
                query=query, mode="hybrid_rerank", top_k=top_k, domain=domain, document_type="labeled_review"
            )

        raise ValueError(f"unhandled_tool:{tool_name}")


def run_b6_agentic(
    item: dict[str, str],
    backend: BaseLLMBackend,
    seed: int,
    train_csv: Path,
    retriever: RetrievalAdapter | None,
    policy_version: str = "v1.0",
) -> dict[str, Any]:
    """Execute guarded B6 pipeline: temporal check -> policy & example tools -> LLM -> span verification."""
    executor = GuardedToolExecutor(retriever=retriever, max_calls=5)

    # 1. Temporal policy version check
    temporal_res = executor.execute("check_policy_version_temporal", {"policy_version": policy_version})
    if not temporal_res.get("ok") or not temporal_res["data"].get("is_active"):
        return {
            "review_id": item["review_id"],
            "sentiment_label": "Abstain",
            "emotion_label": "Abstain",
            "confidence": 0.0,
            "abstain": True,
            "abstain_reason": f"inactive_policy_version:{policy_version}",
            "evidence_spans": [],
            "rationale": "Kebijakan aktif tidak tersedia atau kedaluwarsa.",
            "guideline_version": policy_version,
            "parse_error": "",
            "retrieved_chunk_ids": [],
            "tool_trace": executor.calls,
            "unsafe_call_count": executor.unsafe_calls,
            "budget_overrun": executor.budget_overrun,
            "verified_final_answer": False,
            "latency_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    # 2. Retrieve active label policy & domain-aware train examples via guarded tools
    pol_res = executor.execute(
        "get_label_policy", {"query": item["content"], "policy_version": policy_version, "top_k": 2}
    )
    dom = item["domain"] if item.get("domain") and item["domain"] != "General" else None
    ex_res = executor.execute(
        "retrieve_examples", {"query": item["content"], "domain": dom, "top_k": 3}
    )

    pol_hits = pol_res.get("data", {}).get("results", []) if pol_res.get("ok") else []
    ex_hits = ex_res.get("data", {}).get("results", []) if ex_res.get("ok") else []
    all_hits = pol_hits + ex_hits

    retrieved_context = RetrievalAdapter.format_context(all_hits) if all_hits else ""
    retrieved_ids = [h["chunk_id"] for h in all_hits]

    # 3. Generate prediction with parent LLM (B4 or B5 selected on dev)
    messages = build_messages(
        config_id="B6",
        content=item["content"],
        train_csv=train_csv,
        retrieved_context=retrieved_context,
    )
    gen = backend.generate(messages, seed=seed)
    pred = normalize_prediction(
        raw_text=gen["raw_text"],
        review_id=item["review_id"],
        content=item["content"],
        policy_version=policy_version,
    )

    # 4. Verify evidence spans via guarded verification tool
    verified_spans = []
    for sp in pred.get("evidence_spans", []):
        v_res = executor.execute(
            "verify_evidence_span",
            {"review_text": item["content"], "evidence_text": sp["evidence_text"]},
        )
        if v_res.get("ok") and v_res["data"].get("is_grounded"):
            verified_spans.append(sp)

    pred["evidence_spans"] = verified_spans
    verified_final = bool(verified_spans) or bool(pred.get("abstain"))
    pred.update(
        {
            "latency_ms": gen["latency_ms"],
            "prompt_tokens": gen["prompt_tokens"],
            "completion_tokens": gen["completion_tokens"],
            "retrieved_chunk_ids": retrieved_ids,
            "tool_trace": executor.calls,
            "unsafe_call_count": executor.unsafe_calls,
            "budget_overrun": executor.budget_overrun,
            "verified_final_answer": verified_final,
        }
    )
    return pred

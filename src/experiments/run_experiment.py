"""Unified experiment runner for B0-B6 configurations and 3x repeatability runs.

Examples:
  # Dry-run / CPU verification using mock backend:
  python src/experiments/run_experiment.py --config B0 --split test --limit 5 --mock

  # Real GPU/Colab run for B1 across 3 repeatability seeds:
  python src/experiments/run_experiment.py --config B1 --split test --seeds 42 123 456
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_tools import run_b6_agentic  # noqa: E402
from llm_backend import BaseLLMBackend, CompactLLMBackend, MockLLMBackend, OllamaLLMBackend  # noqa: E402
from prompts import PROMPT_VERSIONS, build_messages  # noqa: E402
from retrieval_adapter import RetrievalAdapter  # noqa: E402
from schema import VALID_EMOTIONS, VALID_SENTIMENTS, normalize_prediction  # noqa: E402


SLANG_MAP = {
    "gk": "tidak", "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak",
    "tdk": "tidak", "bgt": "banget", "yg": "yang", "dg": "dengan", "dgn": "dengan",
    "trs": "terus", "jg": "juga", "klo": "kalau", "kl": "kalau", "pdhl": "padahal",
    "eror": "error", "lemot": "lambat", "bussid": "bus simulator", "gme": "game",
    "gem": "game", "apk": "aplikasi",
}


def plan_query(content: str, domain: str) -> str:
    """Normalize informal Indonesian tokens and add domain hint for short queries."""
    tokens = re.findall(r"\S+", content)
    normalized = [SLANG_MAP.get(tok.lower().strip(".,!?\"'"), tok) for tok in tokens]
    planned = " ".join(normalized)
    if len(tokens) < 5 and domain and domain != "General":
        planned = f"ulasan aplikasi {domain}: {planned}"
    return planned


def assess_sufficiency(
    hits: list[dict[str, Any]],
    min_hits: int = 2,
    min_score: float = -4.0,
) -> tuple[bool, str]:
    """Check whether retrieved hits provide sufficient context."""
    if len(hits) < min_hits:
        return False, f"insufficient_hits:{len(hits)}<{min_hits}"
    top_score = max(float(h.get("score", 0.0)) for h in hits)
    if top_score < min_score:
        return False, f"low_top_score:{top_score:.3f}<{min_score}"
    return True, "sufficient"


def retrieve_with_retry(
    retriever: RetrievalAdapter,
    content: str,
    domain: str,
    max_retries: int = 2,
    min_hits: int = 2,
    min_rerank_score: float = -4.0,
) -> dict[str, Any]:
    """Run initial hybrid_rerank retrieval with bounded self-corrective retries for B4+."""
    domain_filter = domain if domain and domain != "General" else None
    planned_query = plan_query(content, domain)
    base_top_k = int(retriever.cfg.get("top_k", 5))

    attempts = 0
    retry_reasons: list[str] = []

    res = retriever.search(content, mode="hybrid_rerank", top_k=base_top_k, domain=domain_filter)
    hits = res.get("results", [])
    sufficient, reason = assess_sufficiency(hits, min_hits=min_hits, min_score=min_rerank_score)

    if not sufficient and max_retries >= 1:
        attempts += 1
        retry_reasons.append(reason)
        res = retriever.search(planned_query, mode="hybrid_rerank", top_k=base_top_k, domain=None)
        hits = res.get("results", [])
        sufficient, reason = assess_sufficiency(hits, min_hits=min_hits, min_score=min_rerank_score)

    if not sufficient and max_retries >= 2:
        attempts += 1
        retry_reasons.append(reason)
        res = retriever.search(planned_query, mode="hybrid", top_k=base_top_k + 3, domain=None)
        hits = res.get("results", [])
        sufficient, reason = assess_sufficiency(hits, min_hits=1, min_score=0.0)

    if not sufficient:
        retry_reasons.append(reason)

    return {
        "retrieved_context": RetrievalAdapter.format_context(hits),
        "retrieved_ids": [h["chunk_id"] for h in hits],
        "retrieval_attempts": attempts + 1,
        "sufficiency_passed": sufficient,
        "retry_reasons": retry_reasons,
    }


def _filter_grounded_spans(spans: list[dict[str, Any]], original_text: str) -> tuple[list[dict[str, Any]], int]:
    """Keep only evidence spans whose evidence_text is a substring of original_text."""
    text_lower = original_text.lower()
    grounded: list[dict[str, Any]] = []
    dropped = 0
    for sp in spans:
        ev = str(sp.get("evidence_text", "")).strip().strip("\"'")
        if ev and ev.lower() in text_lower:
            sp_copy = dict(sp)
            sp_copy["evidence_text"] = ev
            grounded.append(sp_copy)
        else:
            dropped += 1
    return grounded, dropped


def _build_repair_messages(
    base_messages: list[dict[str, str]],
    prev_raw: str,
    issues: list[str],
) -> list[dict[str, str]]:
    """Construct bounded repair prompt asking the LLM to fix grounding/schema issues."""
    issue_text = "; ".join(issues)
    repair_instruction = (
        f"Output sebelumnya bermasalah: {issue_text}. "
        "Perbaiki JSON kamu: pastikan sentiment_label dan emotion_label valid, "
        "dan setiap evidence_text HARUS disalin persis (exact substring) dari Ulasan target. "
        "Jika memang tidak ada bukti yang cukup di dalam ulasan, set \"abstain\": true."
    )
    return base_messages + [
        {"role": "assistant", "content": prev_raw},
        {"role": "user", "content": repair_instruction},
    ]


def load_split_items(cfg: dict[str, Any], split: str, limit: int = 0) -> list[dict[str, str]]:
    """Load evaluation items from validation.csv or test.csv (without exposing labels)."""
    csv_path = ROOT_DIR / cfg["splits"][split]
    items: list[dict[str, str]] = []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            items.append(
                {
                    "review_id": row["content_id"],
                    "content": row["content"],
                    "domain": row.get("domain", ""),
                }
            )
    return items[:limit] if limit > 0 else items


def run_single_item(
    config_id: str,
    item: dict[str, str],
    backend: BaseLLMBackend,
    seed: int,
    train_csv: Path,
    retriever: RetrievalAdapter | None,
    policy_version: str,
    max_retries: int = 2,
    min_rerank_score: float = -4.0,
    min_confidence: float = 0.45,
) -> dict[str, Any]:
    """Execute one configuration (B0-B6) on a single review."""
    retrieved_context = ""
    retrieved_ids: list[str] = []
    b4_meta: dict[str, Any] = {}

    if config_id == "B6":
        pred = run_b6_agentic(
            item=item,
            backend=backend,
            seed=seed,
            train_csv=train_csv,
            retriever=retriever,
            policy_version=policy_version,
        )
        pred.update({"config_id": config_id, "seed": seed})
        return pred

    if config_id == "B2" and retriever is not None:
        res = retriever.search(item["content"], mode="dense")
        hits = res.get("results", [])
        retrieved_context = RetrievalAdapter.format_context(hits)
        retrieved_ids = [h["chunk_id"] for h in hits]
    elif config_id == "B3" and retriever is not None:
        domain_filter = item["domain"] if item["domain"] and item["domain"] != "General" else None
        res = retriever.search(item["content"], mode="hybrid_rerank", domain=domain_filter)
        hits = res.get("results", [])
        retrieved_context = RetrievalAdapter.format_context(hits)
        retrieved_ids = [h["chunk_id"] for h in hits]
    elif config_id in ("B4", "B5", "B6") and retriever is not None:
        # B4 (Self-Corrective / Adaptive RAG) — juga diwarisi oleh B5 (LoRA) & B6 (Tool Calling)
        ret = retrieve_with_retry(
            retriever=retriever,
            content=item["content"],
            domain=item["domain"],
            max_retries=max_retries,
            min_rerank_score=min_rerank_score,
        )
        retrieved_context = ret["retrieved_context"]
        retrieved_ids = ret["retrieved_ids"]
        b4_meta = {
            "retrieval_attempts": ret["retrieval_attempts"],
            "sufficiency_passed": ret["sufficiency_passed"],
            "retry_reasons": ret["retry_reasons"],
        }

    messages = build_messages(
        config_id=config_id,
        content=item["content"],
        train_csv=train_csv,
        retrieved_context=retrieved_context,
    )
    gen = backend.generate(messages, seed=seed)
    total_latency = float(gen["latency_ms"])
    total_prompt_toks = int(gen["prompt_tokens"])
    total_comp_toks = int(gen["completion_tokens"])

    pred = normalize_prediction(
        raw_text=gen["raw_text"],
        review_id=item["review_id"],
        content=item["content"],
        policy_version=policy_version,
    )

    if config_id in ("B4", "B5", "B6"):
        grounded_spans, dropped_spans = _filter_grounded_spans(pred["evidence_spans"], item["content"])
        pred["evidence_spans"] = grounded_spans

        issues: list[str] = []
        if not pred["abstain"]:
            if pred["sentiment_label"] not in VALID_SENTIMENTS:
                issues.append("sentiment_label tidak valid")
            if pred["emotion_label"] not in VALID_EMOTIONS:
                issues.append("emotion_label tidak valid")
            if not grounded_spans:
                issues.append("evidence_spans kosong atau tidak ada di teks ulasan asli")

        repair_attempted = False
        if issues:
            repair_attempted = True
            repair_msgs = _build_repair_messages(messages, gen["raw_text"], issues)
            gen_repair = backend.generate(repair_msgs, seed=seed)
            total_latency += float(gen_repair["latency_ms"])
            total_prompt_toks += int(gen_repair["prompt_tokens"])
            total_comp_toks += int(gen_repair["completion_tokens"])

            repaired_pred = normalize_prediction(
                raw_text=gen_repair["raw_text"],
                review_id=item["review_id"],
                content=item["content"],
                policy_version=policy_version,
            )
            repaired_spans, repaired_dropped = _filter_grounded_spans(
                repaired_pred["evidence_spans"], item["content"]
            )
            repaired_pred["evidence_spans"] = repaired_spans
            dropped_spans += repaired_dropped
            pred = repaired_pred

        verification_passed = True
        if not pred["abstain"] and not pred["evidence_spans"]:
            verification_passed = False
            if (not b4_meta.get("sufficiency_passed", True)) or (pred["confidence"] < min_confidence) or (len(item["content"].split()) < 3):
                pred["abstain"] = True
                pred["abstain_reason"] = (
                    pred["abstain_reason"]
                    or "Bukti tekstual dan konteks retrieval tidak mencukupi setelah verifikasi."
                )

        b4_meta.update(
            {
                "repair_attempted": repair_attempted,
                "dropped_ungrounded_spans": dropped_spans,
                "verification_passed": verification_passed,
            }
        )

    pred.update(
        {
            "config_id": config_id,
            "seed": seed,
            "latency_ms": round(total_latency, 2),
            "prompt_tokens": total_prompt_toks,
            "completion_tokens": total_comp_toks,
            "retrieved_chunk_ids": retrieved_ids,
            **b4_meta,
        }
    )
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B0-B6 experiment configurations.")
    parser.add_argument("--config", required=True, choices=["B0", "B1", "B2", "B3", "B4", "B5", "B6"])
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Repeatability seeds.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of items (0 = all).")
    parser.add_argument("--max-retries", type=int, default=2, help="Max bounded retrieval retries (B4+).")
    parser.add_argument("--min-rerank-score", type=float, default=-4.0, help="Sufficiency threshold (B4+).")
    parser.add_argument("--min-confidence", type=float, default=0.45, help="Abstention confidence guard (B4+).")
    parser.add_argument("--adapter-path", default="", help="LoRA adapter path (used by HF B5/B6).")
    parser.add_argument("--backend", default="", choices=["", "ollama", "hf", "mock"], help="Override backend.")
    parser.add_argument("--model", default="", help="Override model name (e.g. llama3.2:3b or fine-tuned GGUF).")
    parser.add_argument("--mock", action="store_true", help="Use CPU mock backend instead of real LLM.")
    parser.add_argument("--cfg-file", type=Path, default=ROOT_DIR / "src" / "experiments" / "configs" / "experiment_config.json")
    args = parser.parse_args()

    cfg = json.loads(args.cfg_file.read_text(encoding="utf-8"))
    seeds = args.seeds or cfg["repeatability_seeds"]
    items = load_split_items(cfg, args.split, limit=args.limit)
    train_csv = ROOT_DIR / cfg["splits"]["train"]

    backend_name = "mock" if args.mock else (args.backend or cfg.get("backend", "ollama"))
    gen_cfg = cfg["generation"]
    model_name = args.model or (cfg.get("hf_base_model", cfg["base_model"]) if backend_name == "hf" else cfg["base_model"])

    backend: BaseLLMBackend
    if backend_name == "mock":
        backend = MockLLMBackend()
        model_name = "mock"
    elif backend_name == "ollama":
        backend = OllamaLLMBackend(
            model_id=model_name,
            base_url=cfg.get("ollama_url", "http://localhost:11434"),
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_new_tokens=gen_cfg["max_new_tokens"],
        )
    else:
        backend = CompactLLMBackend(
            model_id=model_name,
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_new_tokens=gen_cfg["max_new_tokens"],
            adapter_path=args.adapter_path or None,
        )

    use_reranker = args.config in ("B3", "B4", "B5", "B6")
    retriever = RetrievalAdapter(cfg["retrieval"], use_reranker=use_reranker) if args.config in ("B2", "B3", "B4", "B5", "B6") else None

    out_dir = ROOT_DIR / cfg["output_dir"] / args.config
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        out_jsonl = out_dir / f"{args.split}_seed{seed}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for item in items:
                rec = run_single_item(
                    config_id=args.config,
                    item=item,
                    backend=backend,
                    seed=seed,
                    train_csv=train_csv,
                    retriever=retriever,
                    policy_version=cfg["policy_version"],
                    max_retries=args.max_retries,
                    min_rerank_score=args.min_rerank_score,
                    min_confidence=args.min_confidence,
                )
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        manifest = {
            "config_id": args.config,
            "split": args.split,
            "seed": seed,
            "num_items": len(items),
            "backend": backend_name,
            "base_model": model_name,
            "adapter_path": args.adapter_path or None,
            "prompt_version": PROMPT_VERSIONS.get(args.config, PROMPT_VERSIONS["RAG"]),
            "policy_version": cfg["policy_version"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "output_file": str(out_jsonl.relative_to(ROOT_DIR)),
        }
        (out_dir / f"{args.split}_seed{seed}_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(f"[{args.config}] split={args.split} seed={seed} -> saved {len(items)} predictions to {out_jsonl}")


if __name__ == "__main__":
    main()

"""Ablation A7 (Anggota 1): 2-Level Token / Context Budget Comparison.

Tests two context token budgets (default: 600 vs 1500 tokens) on validation.csv
using the same HybridRetriever and base LLM, logging quality, p95 latency, and token cost.

Usage:
  python "fase 4/src/ablation_a7.py" --budgets 600 1500
  python "fase 4/src/ablation_a7.py" --limit 5 --mock
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
FASE4_SRC = Path(__file__).resolve().parent
RETRIEVAL_SRC = ROOT_DIR / "src" / "retrieval"
for p in (FASE4_SRC, RETRIEVAL_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evaluate_runs import load_gold, macro_f1  # noqa: E402
from format_context import build_retrieval_context  # noqa: E402
from llm_backend import BaseLLMBackend, MockLLMBackend, OllamaLLMBackend  # noqa: E402
from prompts import build_messages  # noqa: E402
from retriever import HybridRetriever  # noqa: E402
from run_experiment import load_split_items  # noqa: E402
from schema import normalize_prediction  # noqa: E402


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(0.95 * (len(s) - 1)))
    return round(s[idx], 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation A7: 2-level token/context budget.")
    parser.add_argument("--budgets", nargs=2, type=int, default=[600, 1500], help="Two context token budgets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cfg-file", type=Path, default=ROOT_DIR / "src" / "experiments" / "configs" / "experiment_config.json")
    args = parser.parse_args()

    cfg = json.loads(args.cfg_file.read_text(encoding="utf-8"))
    items = load_split_items(cfg, "validation", limit=args.limit)
    gold = load_gold("validation")
    train_csv = ROOT_DIR / cfg["splits"]["train"]

    backend: BaseLLMBackend
    if args.mock:
        backend = MockLLMBackend()
    else:
        gen_cfg = cfg["generation"]
        backend = OllamaLLMBackend(
            model_id=cfg["base_model"],
            base_url=cfg.get("ollama_url", "http://localhost:11434"),
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_new_tokens=gen_cfg["max_new_tokens"],
        )

    retriever = HybridRetriever(
        index_root=ROOT_DIR / cfg["retrieval"]["index_root"],
        dense_model_key=cfg["retrieval"]["dense_model_key"],
        strategy=cfg["retrieval"]["strategy"],
        reranker_model=None,
        local_files_only=args.local_files_only,
    )

    out_dir = ROOT_DIR / "output" / "experiments" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for budget in args.budgets:
        y_true_s, y_pred_s, y_true_e, y_pred_e = [], [], [], []
        latencies, total_tokens, grounded_flags = [], [], []

        for item in items:
            domain_filter = item["domain"] if item["domain"] and item["domain"] != "General" else None
            ctx = build_retrieval_context(
                retriever=retriever,
                query=item["content"],
                mode="hybrid",
                k_policy=2,
                k_reviews=3,
                domain=domain_filter,
                policy_version=cfg["policy_version"],
                max_context_tokens=budget,
            )
            messages = build_messages(
                config_id="B3",
                content=item["content"],
                train_csv=train_csv,
                retrieved_context=ctx["context_text"],
            )
            gen = backend.generate(messages, seed=args.seed)
            pred = normalize_prediction(
                raw_text=gen["raw_text"],
                review_id=item["review_id"],
                content=item["content"],
                policy_version=cfg["policy_version"],
            )

            g = gold[item["review_id"]]
            y_true_s.append(g["sentiment"])
            y_pred_s.append(pred["sentiment_label"])
            y_true_e.append(g["emotion"])
            y_pred_e.append(pred["emotion_label"])
            latencies.append(float(gen["latency_ms"]))
            total_tokens.append(int(gen["prompt_tokens"]) + int(gen["completion_tokens"]))

            sp = pred.get("evidence_spans", [])
            grounded_flags.append(1.0 if sp and all(s.get("is_grounded_in_text", False) for s in sp) else 0.0)

        n = len(items) or 1
        summary_rows.append(
            {
                "context_token_budget": budget,
                "num_items": len(items),
                "macro_f1_sentiment": round(macro_f1(y_true_s, y_pred_s), 4),
                "macro_f1_emotion": round(macro_f1(y_true_e, y_pred_e), 4),
                "evidence_support_rate": round(sum(grounded_flags) / n, 4),
                "avg_latency_ms": round(sum(latencies) / n, 2),
                "p95_latency_ms": _p95(latencies),
                "avg_tokens": round(sum(total_tokens) / n, 2),
            }
        )

    json_path = out_dir / "A7_token_budget.json"
    csv_path = out_dir / "A7_token_budget.csv"
    json_path.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Saved A7 results -> {json_path} & {csv_path}")
    print(json.dumps(summary_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

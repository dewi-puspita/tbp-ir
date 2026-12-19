"""Ablation A4 & A5 (Anggota 3):
- A4: No-Adapter (B4) vs LoRA/QLoRA (B5) — gain/drop, overfit gap, resource, OOD domain performance
- A5: B6 Without vs With Tool Calling — tool correctness, unsafe call rate, budget overrun, end-task delta

Computes directly from existing B4, B5, B6 outputs and models/b5_lora_adapter/training_log.json
with zero extra LLM calls required.

Usage:
  python "fase 4/src/ablation_a4_a5.py"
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
if str(FASE4_SRC) not in sys.path:
    sys.path.insert(0, str(FASE4_SRC))

from evaluate_runs import load_gold, macro_f1, score_run  # noqa: E402


def _load_preds(config_id: str, split: str, seed: int) -> list[dict[str, Any]]:
    p = ROOT_DIR / "output" / "experiments" / config_id / f"{split}_seed{seed}.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_domain_map(split: str) -> dict[str, str]:
    csv_path = ROOT_DIR / "dataset" / "processed" / f"{split}.csv"
    with csv_path.open(encoding="utf-8") as f:
        return {row["content_id"]: row.get("domain", "General") for row in csv.DictReader(f)}


def run_a4(seeds: list[int], out_dir: Path) -> dict[str, Any]:
    """Compare No-Adapter (B4) vs LoRA/QLoRA (B5) on validation, test, and OOD domain slices."""
    train_log_path = ROOT_DIR / "models" / "b5_lora_adapter" / "training_log.json"
    train_log = json.loads(train_log_path.read_text(encoding="utf-8")) if train_log_path.exists() else {}

    comparison_rows: list[dict[str, Any]] = []
    for split in ("validation", "test"):
        gold = load_gold(split)
        dom_map = _load_domain_map(split)
        for cfg_id, label in [("B4", "no_adapter"), ("B5", "lora_qlora")]:
            run_metrics = []
            all_preds: list[dict[str, Any]] = []
            for s in seeds:
                f = ROOT_DIR / "output" / "experiments" / cfg_id / f"{split}_seed{s}.jsonl"
                if f.exists():
                    run_metrics.append(score_run(f, gold))
                    all_preds.extend(_load_preds(cfg_id, split, s))
            if not run_metrics:
                continue
            n = len(run_metrics)
            # Per-domain Macro-F1 Sentiment (OOD vs General)
            by_dom: dict[str, list[dict[str, Any]]] = {}
            for p in all_preds:
                by_dom.setdefault(dom_map.get(p["review_id"], "General"), []).append(p)
            dom_f1 = {
                dom: round(
                    macro_f1(
                        [gold[p["review_id"]]["sentiment"] for p in ps if p["review_id"] in gold],
                        [p["sentiment_label"] for p in ps if p["review_id"] in gold],
                    ),
                    4,
                )
                for dom, ps in sorted(by_dom.items())
            }
            comparison_rows.append(
                {
                    "ablation": "A4",
                    "variant": label,
                    "config_id": cfg_id,
                    "split": split,
                    "num_runs": n,
                    "macro_f1_sentiment": round(sum(r["macro_f1_sentiment"] for r in run_metrics) / n, 4),
                    "macro_f1_emotion": round(sum(r["macro_f1_emotion"] for r in run_metrics) / n, 4),
                    "evidence_span_f1": round(sum(r["evidence_span_f1"] for r in run_metrics) / n, 4),
                    "evidence_support_rate": round(sum(r["evidence_support_rate"] for r in run_metrics) / n, 4),
                    "avg_latency_ms": round(sum(r["avg_latency_ms"] for r in run_metrics) / n, 2),
                    "avg_tokens": round(sum(r["avg_tokens"] for r in run_metrics) / n, 2),
                    "domain_macro_f1_sentiment": json.dumps(dom_f1),
                }
            )

    result = {"training_resource_log": train_log, "comparison": comparison_rows}
    (out_dir / "A4_lora_ablation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if comparison_rows:
        with (out_dir / "A4_lora_ablation.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
            w.writeheader()
            w.writerows(comparison_rows)
    return result


def run_a5(split: str, seeds: list[int], out_dir: Path) -> list[dict[str, Any]]:
    """Compare parent without tool calling (B4/B5) vs B6 with guarded tool calling."""
    gold = load_gold(split)
    rows: list[dict[str, Any]] = []
    for cfg_id, label in [
        ("B4", "without_tool_calling_parent_B4"),
        ("B5", "without_tool_calling_B5"),
        ("B6", "with_guarded_tool_calling"),
    ]:
        run_metrics = []
        total_calls = 0
        ok_calls = 0
        unsafe_calls = 0
        budget_overruns = 0
        total_items = 0

        for s in seeds:
            f = ROOT_DIR / "output" / "experiments" / cfg_id / f"{split}_seed{s}.jsonl"
            if not f.exists():
                continue
            run_metrics.append(score_run(f, gold))
            preds = _load_preds(cfg_id, split, s)
            total_items += len(preds)
            for p in preds:
                unsafe_calls += int(p.get("unsafe_call_count", 0))
                if p.get("budget_overrun"):
                    budget_overruns += 1
                for t in p.get("tool_trace", []):
                    total_calls += 1
                    if t.get("authorized") and t.get("status") == "ok":
                        ok_calls += 1

        if not run_metrics:
            continue
        n = len(run_metrics)
        rows.append(
            {
                "ablation": "A5",
                "variant": label,
                "config_id": cfg_id,
                "split": split,
                "num_runs": n,
                "macro_f1_sentiment": round(sum(r["macro_f1_sentiment"] for r in run_metrics) / n, 4),
                "macro_f1_emotion": round(sum(r["macro_f1_emotion"] for r in run_metrics) / n, 4),
                "evidence_span_f1": round(sum(r["evidence_span_f1"] for r in run_metrics) / n, 4),
                "evidence_support_rate": round(sum(r["evidence_support_rate"] for r in run_metrics) / n, 4),
                "tool_calls_total": total_calls,
                "tool_correctness_rate": round(ok_calls / total_calls, 4) if total_calls else 0.0,
                "unsafe_call_rate": round(unsafe_calls / total_calls, 4) if total_calls else 0.0,
                "budget_overrun_rate": round(budget_overruns / total_items, 4) if total_items else 0.0,
                "avg_latency_ms": round(sum(r["avg_latency_ms"] for r in run_metrics) / n, 2),
            }
        )

    (out_dir / "A5_tool_calling.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "A5_tool_calling.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation A4 & A5 (Anggota 3).")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    args = parser.parse_args()

    out_dir = ROOT_DIR / "output" / "experiments" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    a4 = run_a4(args.seeds, out_dir)
    a5 = run_a5(args.split, args.seeds, out_dir)
    print(f"Saved A4 ({len(a4['comparison'])} rows) & A5 ({len(a5)} rows) -> {out_dir}")


if __name__ == "__main__":
    main()

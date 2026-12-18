"""Unified evaluation harness for B0-B6 predictions & 3-run repeatability metrics.

Usage:
  python src/experiments/evaluate_runs.py --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]


def load_gold(split: str) -> dict[str, dict[str, Any]]:
    """Load gold labels & evidence spans for validation or test."""
    if split == "test":
        data = json.loads((ROOT_DIR / "dataset" / "processed" / "test_gold_annotation.json").read_text(encoding="utf-8"))
        return {
            d["review_id"]: {
                "sentiment": d["gold_sentiment"],
                "emotion": d["gold_emotion"],
                "spans": [s["evidence_text"] for s in d.get("evidence_spans", []) if s.get("evidence_text")],
            }
            for d in data
        }
    gold: dict[str, dict[str, Any]] = {}
    with (ROOT_DIR / "dataset" / "processed" / "validation.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold[row["content_id"]] = {
                "sentiment": row["Sentiment"],
                "emotion": row["Emotion"],
                "spans": [],
            }
    return gold


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Compute unweighted Macro-F1 across all classes in y_true."""
    labels = sorted(set(y_true))
    if not labels:
        return 0.0
    f1s = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s)


def _token_f1(a: str, b: str) -> float:
    ta, tb = a.lower().split(), b.lower().split()
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    return 2 * (common / len(ta)) * (common / len(tb)) / ((common / len(ta)) + (common / len(tb)))


def best_span_f1(pred_spans: list[str], gold_spans: list[str]) -> float:
    if not gold_spans and not pred_spans:
        return 1.0
    if not gold_spans or not pred_spans:
        return 0.0
    return sum(max(_token_f1(ps, gs) for gs in gold_spans) for ps in pred_spans) / len(pred_spans)


def score_run(pred_file: Path, gold: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Compute classification, evidence, abstention, and efficiency metrics for one JSONL run."""
    preds = [json.loads(line) for line in pred_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    y_true_s, y_pred_s, y_true_e, y_pred_e = [], [], [], []
    span_f1s, grounded_flags, latencies, tokens = [], [], [], []
    abstained = 0
    sel_correct_s = 0
    sel_total = 0

    for p in preds:
        rid = p["review_id"]
        if rid not in gold:
            continue
        g = gold[rid]
        latencies.append(float(p.get("latency_ms", 0.0)))
        tokens.append(int(p.get("prompt_tokens", 0)) + int(p.get("completion_tokens", 0)))

        if p.get("abstain"):
            abstained += 1
        else:
            sel_total += 1
            if p["sentiment_label"] == g["sentiment"]:
                sel_correct_s += 1

        y_true_s.append(g["sentiment"])
        y_pred_s.append(p["sentiment_label"])
        y_true_e.append(g["emotion"])
        y_pred_e.append(p["emotion_label"])

        sp_list = p.get("evidence_spans", [])
        pred_texts = [s["evidence_text"] for s in sp_list if s.get("evidence_text")]
        if g["spans"]:
            span_f1s.append(best_span_f1(pred_texts, g["spans"]))
        if sp_list:
            grounded_flags.append(1.0 if all(s.get("is_grounded_in_text", False) for s in sp_list) else 0.0)
        else:
            grounded_flags.append(0.0)

    n = len(y_true_s) or 1
    support_rate = sum(grounded_flags) / len(grounded_flags) if grounded_flags else 0.0
    return {
        "macro_f1_sentiment": round(macro_f1(y_true_s, y_pred_s), 4),
        "macro_f1_emotion": round(macro_f1(y_true_e, y_pred_e), 4),
        "evidence_span_f1": round(sum(span_f1s) / len(span_f1s), 4) if span_f1s else 0.0,
        "evidence_support_rate": round(support_rate, 4),
        "unsupported_claim_rate": round(1.0 - support_rate, 4),
        "abstention_rate": round(abstained / n, 4),
        "selective_accuracy_sentiment": round(sel_correct_s / sel_total, 4) if sel_total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "avg_tokens": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B0-B6 runs and aggregate repeatability stats.")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--exp-dir", type=Path, default=ROOT_DIR / "output" / "experiments")
    args = parser.parse_args()

    gold = load_gold(args.split)
    summary: list[dict[str, Any]] = []

    for cfg_id in ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]:
        cfg_dir = args.exp_dir / cfg_id
        if not cfg_dir.exists():
            continue
        run_files = sorted(cfg_dir.glob(f"{args.split}_seed*.jsonl"))
        if not run_files:
            continue

        run_metrics = [score_run(rf, gold) for rf in run_files]
        agg: dict[str, Any] = {"config_id": cfg_id, "num_runs": len(run_metrics)}
        for key in run_metrics[0]:
            vals = [m[key] for m in run_metrics]
            agg[f"{key}_mean"] = round(statistics.mean(vals), 4)
            agg[f"{key}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        summary.append(agg)

    out_json = args.exp_dir / f"summary_{args.split}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if summary:
        out_csv = args.exp_dir / f"summary_{args.split}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
        print(f"Saved evaluation summary -> {out_json} & {out_csv}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

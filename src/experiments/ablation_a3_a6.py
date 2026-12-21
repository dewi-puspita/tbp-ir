"""Ablation A3 & A6 (Anggota 2):
- A3: No-Verifier (B3 / B4-raw) vs Verifier + Bounded Repair (B4)
- A6: Fixed Retrieval Policy (B3) vs Adaptive Retrieval Policy (B4) by domain & text slice

Computes directly from existing B3 and B4 experiment outputs in output/experiments/
with zero extra LLM calls required.

Usage:
  python "fase 4/src/ablation_a3_a6.py"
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

from evaluate_runs import best_span_f1, load_gold, macro_f1, score_run  # noqa: E402


def _load_split_meta(split: str) -> dict[str, dict[str, Any]]:
    csv_path = ROOT_DIR / "dataset" / "processed" / f"{split}.csv"
    meta: dict[str, dict[str, Any]] = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            words = len(str(row.get("content", "")).split())
            meta[row["content_id"]] = {
                "domain": row.get("domain", "General"),
                "length_slice": "short_<8w" if words < 8 else "long_>=8w",
            }
    return meta


def _load_preds(config_id: str, split: str, seed: int) -> list[dict[str, Any]]:
    p = ROOT_DIR / "output" / "experiments" / config_id / f"{split}_seed{seed}.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_a3(split: str, seeds: list[int], out_dir: Path) -> list[dict[str, Any]]:
    """Compare No-Verifier (B3) vs Verifier + Bounded Repair (B4) on unsupported claims & false refusal."""
    gold = load_gold(split)
    rows: list[dict[str, Any]] = []
    for cfg_id, label in [("B3", "no_verifier"), ("B4", "verifier_plus_bounded_repair")]:
        run_metrics = []
        repair_rates = []
        dropped_totals = []
        for s in seeds:
            f = ROOT_DIR / "output" / "experiments" / cfg_id / f"{split}_seed{s}.jsonl"
            if not f.exists():
                continue
            m = score_run(f, gold)
            preds = _load_preds(cfg_id, split, s)
            rep = sum(1 for p in preds if p.get("repair_attempted")) / (len(preds) or 1)
            drp = sum(int(p.get("dropped_ungrounded_spans", 0)) for p in preds)
            repair_rates.append(rep)
            dropped_totals.append(drp)
            run_metrics.append(m)

        if not run_metrics:
            continue
        n = len(run_metrics)
        rows.append(
            {
                "ablation": "A3",
                "variant": label,
                "config_id": cfg_id,
                "split": split,
                "num_runs": n,
                "macro_f1_sentiment": round(sum(r["macro_f1_sentiment"] for r in run_metrics) / n, 4),
                "macro_f1_emotion": round(sum(r["macro_f1_emotion"] for r in run_metrics) / n, 4),
                "evidence_span_f1": round(sum(r["evidence_span_f1"] for r in run_metrics) / n, 4),
                "evidence_support_rate": round(sum(r["evidence_support_rate"] for r in run_metrics) / n, 4),
                "unsupported_claim_rate": round(sum(r["unsupported_claim_rate"] for r in run_metrics) / n, 4),
                "false_refusal_or_abstain_rate": round(sum(r["abstention_rate"] for r in run_metrics) / n, 4),
                "selective_accuracy_sentiment": round(sum(r["selective_accuracy_sentiment"] for r in run_metrics) / n, 4),
                "avg_repair_trigger_rate": round(sum(repair_rates) / n, 4),
                "avg_dropped_ungrounded_spans": round(sum(dropped_totals) / n, 2),
            }
        )

    (out_dir / "A3_verifier_ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "A3_verifier_ablation.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def run_a6(split: str, seeds: list[int], out_dir: Path) -> list[dict[str, Any]]:
    """Compare Fixed (B3) vs Adaptive (B4) retrieval across domain & length slices + cost per quality."""
    gold = load_gold(split)
    meta = _load_split_meta(split)
    rows: list[dict[str, Any]] = []

    for cfg_id, policy_name in [("B3", "fixed_retrieval"), ("B4", "adaptive_retrieval")]:
        all_preds: list[dict[str, Any]] = []
        for s in seeds:
            all_preds.extend(_load_preds(cfg_id, split, s))
        if not all_preds:
            continue

        slices: dict[str, list[dict[str, Any]]] = {"ALL": all_preds}
        for p in all_preds:
            m = meta.get(p["review_id"], {})
            dom = m.get("domain", "General")
            lslice = m.get("length_slice", "unknown")
            slices.setdefault(f"domain:{dom}", []).append(p)
            slices.setdefault(f"length:{lslice}", []).append(p)

        for slice_name, preds in sorted(slices.items()):
            yt_s = [gold[p["review_id"]]["sentiment"] for p in preds if p["review_id"] in gold]
            yp_s = [p["sentiment_label"] for p in preds if p["review_id"] in gold]
            yt_e = [gold[p["review_id"]]["emotion"] for p in preds if p["review_id"] in gold]
            yp_e = [p["emotion_label"] for p in preds if p["review_id"] in gold]
            avg_tok = sum(int(p.get("prompt_tokens", 0)) + int(p.get("completion_tokens", 0)) for p in preds) / len(preds)
            avg_lat = sum(float(p.get("latency_ms", 0.0)) for p in preds) / len(preds)
            avg_retries = sum(int(p.get("retrieval_attempts", 1)) for p in preds) / len(preds)
            f1_s = macro_f1(yt_s, yp_s)
            rows.append(
                {
                    "ablation": "A6",
                    "policy": policy_name,
                    "config_id": cfg_id,
                    "split": split,
                    "slice": slice_name,
                    "n_predictions": len(preds),
                    "macro_f1_sentiment": round(f1_s, 4),
                    "macro_f1_emotion": round(macro_f1(yt_e, yp_e), 4),
                    "avg_retrieval_attempts": round(avg_retries, 2),
                    "avg_tokens": round(avg_tok, 2),
                    "avg_latency_ms": round(avg_lat, 2),
                    "tokens_per_f1_point": round(avg_tok / f1_s, 1) if f1_s > 0 else 0.0,
                }
            )

    (out_dir / "A6_adaptive_policy.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with (out_dir / "A6_adaptive_policy.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation A3 & A6 (Anggota 2).")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    args = parser.parse_args()

    out_dir = ROOT_DIR / "output" / "experiments" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    a3 = run_a3(args.split, args.seeds, out_dir)
    a6 = run_a6(args.split, args.seeds, out_dir)
    print(f"Saved A3 ({len(a3)} rows) & A6 ({len(a6)} rows) -> {out_dir}")


if __name__ == "__main__":
    main()

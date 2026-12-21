"""Complete Fase 5 Evaluation (Steps 22, 23, 24, 25, 26) for B0-B6 on test split.

Generates:
- output/experiments/classification_report_B0_B6.json & .csv (Step 22)
- output/experiments/retrieval_per_config_B2_B6.json & .csv (Step 24)
- output/experiments/abstention_uncertainty_report.json & .csv (Step 25)
- output/experiments/comparison_B0_B6_full.json & .csv (Step 26)

Usage:
  python "fase 4/src/evaluate_fase5_full.py"
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
FASE4_SRC = Path(__file__).resolve().parent
if str(FASE4_SRC) not in sys.path:
    sys.path.insert(0, str(FASE4_SRC))

from evaluate_runs import load_gold, score_run  # noqa: E402


SENTIMENT_CLASSES = ["Negative", "Neutral", "Positive"]
EMOTION_CLASSES = ["Anger", "Fear", "Happy", "Love", "Neutral", "Sad"]


def _classification_metrics(
    y_true: list[str], y_pred: list[str], classes: list[str]
) -> dict[str, Any]:
    n = len(y_true) or 1
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    per_class: dict[str, dict[str, float]] = {}
    precs, recs, f1s = [], [], []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[c] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(1 for t in y_true if t == c),
        }
        if per_class[c]["support"] > 0:
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(sum(precs) / len(precs), 4) if precs else 0.0,
        "macro_recall": round(sum(recs) / len(recs), 4) if recs else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_class": per_class,
    }


def _load_qrels() -> dict[str, dict[str, int]]:
    qrels_path = ROOT_DIR / "retrieval" / "qrels" / "qrels_test.jsonl"
    qrels_by_q: dict[str, dict[str, int]] = {}
    if not qrels_path.exists():
        return qrels_by_q
    for line in qrels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        qid = r["query_id"]
        qrels_by_q.setdefault(qid, {})[r["chunk_id"]] = max(
            qrels_by_q.get(qid, {}).get(r["chunk_id"], 0), int(r["relevance_level"])
        )
    return qrels_by_q


def _eval_retrieval_ids(preds: list[dict[str, Any]], qrels_by_q: dict[str, dict[str, int]]) -> dict[str, float]:
    r5_list, r10_list, ndcg10_list, mrr10_list = [], [], [], []
    for p in preds:
        qid = p["review_id"]
        rel_map = qrels_by_q.get(qid, {})
        if not rel_map:
            continue
        retrieved = p.get("retrieved_chunk_ids", [])
        total_rel = sum(1 for v in rel_map.values() if v > 0)
        if total_rel == 0:
            continue

        rels = [rel_map.get(cid, 0) for cid in retrieved]
        r5_list.append(sum(1 for r in rels[:5] if r > 0) / total_rel)
        r10_list.append(sum(1 for r in rels[:10] if r > 0) / total_rel)

        dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels[:10]) if r > 0)
        ideal = sorted((v for v in rel_map.values() if v > 0), reverse=True)[:10]
        idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
        ndcg10_list.append(dcg / idcg if idcg > 0 else 0.0)

        rr = 0.0
        for i, r in enumerate(rels[:10]):
            if r > 0:
                rr = 1.0 / (i + 1)
                break
        mrr10_list.append(rr)

    n = len(r10_list)
    if n == 0:
        return {"Recall@5": 0.0, "Recall@10": 0.0, "nDCG@10": 0.0, "MRR@10": 0.0}
    return {
        "Recall@5": round(sum(r5_list) / n, 4),
        "Recall@10": round(sum(r10_list) / n, 4),
        "nDCG@10": round(sum(ndcg10_list) / n, 4),
        "MRR@10": round(sum(mrr10_list) / n, 4),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Complete Fase 5 evaluation (Steps 22-26).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--high-conf-threshold", type=float, default=0.80)
    args = parser.parse_args()

    exp_root = ROOT_DIR / "output" / "experiments"
    gold = load_gold("test")
    qrels_by_q = _load_qrels()

    cls_report_full: list[dict[str, Any]] = []
    cls_flat_rows: list[dict[str, Any]] = []
    ret_rows: list[dict[str, Any]] = []
    abs_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    for cfg_id in ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]:
        seed_files = [exp_root / cfg_id / f"test_seed{s}.jsonl" for s in args.seeds]
        seed_files = [f for f in seed_files if f.exists()]
        if not seed_files:
            continue

        all_preds: list[dict[str, Any]] = []
        run_scores: list[dict[str, float]] = []
        for f in seed_files:
            run_scores.append(score_run(f, gold))
            all_preds.extend(
                json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()
            )

        yt_s = [gold[p["review_id"]]["sentiment"] for p in all_preds if p["review_id"] in gold]
        yp_s = [p["sentiment_label"] for p in all_preds if p["review_id"] in gold]
        yt_e = [gold[p["review_id"]]["emotion"] for p in all_preds if p["review_id"] in gold]
        yp_e = [p["emotion_label"] for p in all_preds if p["review_id"] in gold]

        sent_m = _classification_metrics(yt_s, yp_s, SENTIMENT_CLASSES)
        emo_m = _classification_metrics(yt_e, yp_e, EMOTION_CLASSES)
        cls_report_full.append({"config_id": cfg_id, "sentiment": sent_m, "emotion": emo_m})

        flat_row: dict[str, Any] = {
            "config_id": cfg_id,
            "acc_sentiment": sent_m["accuracy"],
            "macro_prec_sentiment": sent_m["macro_precision"],
            "macro_rec_sentiment": sent_m["macro_recall"],
            "macro_f1_sentiment": sent_m["macro_f1"],
            "acc_emotion": emo_m["accuracy"],
            "macro_prec_emotion": emo_m["macro_precision"],
            "macro_rec_emotion": emo_m["macro_recall"],
            "macro_f1_emotion": emo_m["macro_f1"],
        }
        for c in SENTIMENT_CLASSES:
            flat_row[f"f1_sent_{c}"] = sent_m["per_class"][c]["f1"]
        for c in EMOTION_CLASSES:
            flat_row[f"f1_emo_{c}"] = emo_m["per_class"][c]["f1"]
        cls_flat_rows.append(flat_row)

        # Step 24: Retrieval per config B2-B6
        ret_m = _eval_retrieval_ids(all_preds, qrels_by_q) if cfg_id in ("B2", "B3", "B4", "B5", "B6") else {
            "Recall@5": None, "Recall@10": None, "nDCG@10": None, "MRR@10": None
        }
        if cfg_id in ("B2", "B3", "B4", "B5", "B6"):
            ret_rows.append({"config_id": cfg_id, **ret_m})

        # Step 25: Abstention & Uncertainty
        total_n = len(all_preds) or 1
        abstained_preds = [p for p in all_preds if p.get("abstain")]
        non_abstained = [p for p in all_preds if not p.get("abstain")]
        answerable_abstained = sum(
            1 for p in abstained_preds if p["review_id"] in gold and gold[p["review_id"]]["spans"]
        )
        answerable_total = sum(
            1 for p in all_preds if p["review_id"] in gold and gold[p["review_id"]]["spans"]
        ) or 1

        sel_acc_s = (
            sum(1 for p in non_abstained if p["review_id"] in gold and p["sentiment_label"] == gold[p["review_id"]]["sentiment"])
            / len(non_abstained)
            if non_abstained
            else 0.0
        )
        sel_acc_e = (
            sum(1 for p in non_abstained if p["review_id"] in gold and p["emotion_label"] == gold[p["review_id"]]["emotion"])
            / len(non_abstained)
            if non_abstained
            else 0.0
        )

        high_conf = [p for p in non_abstained if float(p.get("confidence", 0.0)) >= args.high_conf_threshold]
        hc_err_s = (
            sum(1 for p in high_conf if p["review_id"] in gold and p["sentiment_label"] != gold[p["review_id"]]["sentiment"])
            / len(high_conf)
            if high_conf
            else 0.0
        )
        hc_err_e = (
            sum(1 for p in high_conf if p["review_id"] in gold and p["emotion_label"] != gold[p["review_id"]]["emotion"])
            / len(high_conf)
            if high_conf
            else 0.0
        )

        abs_row = {
            "config_id": cfg_id,
            "abstention_rate": round(len(abstained_preds) / total_n, 4),
            "selective_accuracy_sentiment": round(sel_acc_s, 4),
            "selective_accuracy_emotion": round(sel_acc_e, 4),
            "false_abstention_rate": round(answerable_abstained / answerable_total, 4),
            "high_conf_count": len(high_conf),
            "high_conf_error_rate_sentiment": round(hc_err_s, 4),
            "high_conf_error_rate_emotion": round(hc_err_e, 4),
        }
        abs_rows.append(abs_row)

        # Step 26: Full Comparison B0-B6
        n_runs = len(run_scores)
        comp_rows.append(
            {
                "config_id": cfg_id,
                "acc_sentiment": sent_m["accuracy"],
                "macro_f1_sentiment_mean": round(sum(r["macro_f1_sentiment"] for r in run_scores) / n_runs, 4),
                "acc_emotion": emo_m["accuracy"],
                "macro_f1_emotion_mean": round(sum(r["macro_f1_emotion"] for r in run_scores) / n_runs, 4),
                "evidence_span_f1": round(sum(r["evidence_span_f1"] for r in run_scores) / n_runs, 4),
                "evidence_support_rate": round(sum(r["evidence_support_rate"] for r in run_scores) / n_runs, 4),
                "unsupported_claim_rate": round(sum(r["unsupported_claim_rate"] for r in run_scores) / n_runs, 4),
                "Recall@10": ret_m["Recall@10"] if ret_m["Recall@10"] is not None else "-",
                "abstention_rate": abs_row["abstention_rate"],
                "selective_acc_sentiment": abs_row["selective_accuracy_sentiment"],
                "false_abstention_rate": abs_row["false_abstention_rate"],
                "high_conf_error_sentiment": abs_row["high_conf_error_rate_sentiment"],
                "avg_latency_ms": round(sum(r["avg_latency_ms"] for r in run_scores) / n_runs, 2),
                "avg_tokens": round(sum(r["avg_tokens"] for r in run_scores) / n_runs, 2),
            }
        )

    eval_out = exp_root / "evaluation"
    eval_out.mkdir(parents=True, exist_ok=True)
    (eval_out / "classification_report_B0_B6.json").write_text(json.dumps(cls_report_full, indent=2), encoding="utf-8")
    _write_csv(eval_out / "classification_report_B0_B6.csv", cls_flat_rows)

    (eval_out / "retrieval_per_config_B2_B6.json").write_text(json.dumps(ret_rows, indent=2), encoding="utf-8")
    _write_csv(eval_out / "retrieval_per_config_B2_B6.csv", ret_rows)

    (eval_out / "abstention_uncertainty_report.json").write_text(json.dumps(abs_rows, indent=2), encoding="utf-8")
    _write_csv(eval_out / "abstention_uncertainty_report.csv", abs_rows)

    (eval_out / "comparison_B0_B6_full.json").write_text(json.dumps(comp_rows, indent=2), encoding="utf-8")
    _write_csv(eval_out / "comparison_B0_B6_full.csv", comp_rows)

    print("Saved complete Fase 5 reports to:", eval_out)
    print(json.dumps(comp_rows, indent=2))


if __name__ == "__main__":
    main()

"""Compute Fleiss' Kappa, pairwise Span-level F1, disagreement log, and adjudication sheet.

Usage:
  1. Evaluate agreement across 3 annotated Excel files & generate adjudication sheet:
     python src/annotation/evaluate_agreement.py

  2. After human review of `anotasi/adjudication_sheet.xlsx`, export gold test annotations:
     python src/annotation/evaluate_agreement.py --finalize
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Font, PatternFill

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FILES = [
    ROOT_DIR / "anotasi" / "annotator_desinta.xlsx",
    ROOT_DIR / "anotasi" / "annotator_dewi.xlsx",
    ROOT_DIR / "anotasi" / "annotator_kezia.xlsx",
]
OUT_DIR = ROOT_DIR / "output" / "annotation"
ADJ_XLSX = ROOT_DIR / "anotasi" / "adjudication_sheet.xlsx"


def read_annotator_excel(path: Path) -> dict[str, Any]:
    """Load Annotation_Label, Evidence_Span, and Annotation_Notes from one Excel file."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    labels: dict[str, dict[str, str]] = {}
    for row in wb["Annotation_Label"].iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        rid = str(row[0]).strip()
        labels[rid] = {
            "content": str(row[1] or ""),
            "sentiment": str(row[2] or "").strip(),
            "emotion": str(row[3] or "").strip(),
        }

    spans: dict[str, list[dict[str, Any]]] = {}
    for row in wb["Evidence_Span"].iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        rid = str(row[0]).strip()
        spans.setdefault(rid, []).append(
            {
                "target_dimension": str(row[1] or "").strip(),
                "target_label": str(row[2] or "").strip(),
                "evidence_text": str(row[3] or "").strip(),
                "start_char": row[4],
                "end_char": row[5],
                "evidence_type": str(row[6] or "").strip(),
            }
        )

    notes: dict[str, dict[str, str]] = {}
    for row in wb["Annotation_Notes"].iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        rid = str(row[0]).strip()
        notes[rid] = {
            "rationale": str(row[1] or "").strip(),
            "evidence_status": str(row[2] or "").strip(),
            "uncertainty_note": str(row[3] or "").strip(),
            "confidence": str(row[4] or "").strip(),
        }
    wb.close()
    return {"name": path.stem, "labels": labels, "spans": spans, "notes": notes}


def fleiss_kappa(ratings_per_item: list[list[str]]) -> float:
    """Compute Fleiss' Kappa for N items and n fixed raters per item."""
    if not ratings_per_item:
        return 0.0
    n_raters = len(ratings_per_item[0])
    n_items = len(ratings_per_item)
    categories = sorted({cat for row in ratings_per_item for cat in row})
    if len(categories) <= 1:
        return 1.0

    counts_matrix = []
    for row in ratings_per_item:
        c = Counter(row)
        counts_matrix.append([c[cat] for cat in categories])

    total_assignments = n_items * n_raters
    p_j = [sum(row[j] for row in counts_matrix) / total_assignments for j in range(len(categories))]
    p_e = sum(p * p for p in p_j)

    p_i_list = [
        (sum(n_ij * n_ij for n_ij in row) - n_raters) / (n_raters * (n_raters - 1))
        for row in counts_matrix
    ]
    p_bar = sum(p_i_list) / n_items
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def cohens_kappa(a: list[str], b: list[str]) -> float:
    """Compute pairwise Cohen's Kappa between two rater label lists."""
    n = len(a)
    if n == 0:
        return 0.0
    p_o = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = set(a) | set(b)
    p_e = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def _token_f1(text_a: str, text_b: str) -> float:
    """Compute token-level F1 between two span strings."""
    toks_a = text_a.lower().split()
    toks_b = text_b.lower().split()
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    common = sum((Counter(toks_a) & Counter(toks_b)).values())
    if common == 0:
        return 0.0
    prec = common / len(toks_a)
    rec = common / len(toks_b)
    return 2 * prec * rec / (prec + rec)


def pairwise_span_f1(spans_a: list[dict[str, Any]], spans_b: list[dict[str, Any]]) -> float:
    """Compute average best-match token F1 across spans for one review."""
    texts_a = [s["evidence_text"] for s in spans_a if s.get("evidence_text")]
    texts_b = [s["evidence_text"] for s in spans_b if s.get("evidence_text")]
    if not texts_a and not texts_b:
        return 1.0
    if not texts_a or not texts_b:
        return 0.0
    scores_ab = [max(_token_f1(ta, tb) for tb in texts_b) for ta in texts_a]
    scores_ba = [max(_token_f1(tb, ta) for ta in texts_a) for tb in texts_b]
    return (sum(scores_ab) / len(scores_ab) + sum(scores_ba) / len(scores_ba)) / 2.0


def _majority_or_blank(labels: list[str]) -> tuple[str, str]:
    """Return (resolved_label, status) using 2/3 majority vote when available."""
    counts = Counter(labels)
    top_label, top_count = counts.most_common(1)[0]
    if top_count == len(labels):
        return top_label, "UNANIMOUS"
    if top_count >= 2:
        return top_label, "MAJORITY_2_3"
    return "", "TIE"


def build_adjudication_workbook(
    annotators: list[dict[str, Any]],
    review_ids: list[str],
    out_path: Path,
    use_majority: bool = False,
) -> tuple[int, int]:
    """Create adjudication_sheet.xlsx highlighting disagreements for human review."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Adjudication"

    names = [a["name"] for a in annotators]
    headers = [
        "review_id",
        "content",
        "needs_adjudication",
        f"{names[0]}_sentiment",
        f"{names[1]}_sentiment",
        f"{names[2]}_sentiment",
        f"{names[0]}_emotion",
        f"{names[1]}_emotion",
        f"{names[2]}_emotion",
        "gold_sentiment",
        "gold_emotion",
        "adjudication_notes",
        "reviewer",
    ]
    ws.append(headers)

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font

    disagree_fill = PatternFill("solid", fgColor="FFF2CC")
    agree_count = 0
    disagree_count = 0

    for rid in review_ids:
        content = annotators[0]["labels"][rid]["content"]
        sents = [a["labels"][rid]["sentiment"] for a in annotators]
        emos = [a["labels"][rid]["emotion"] for a in annotators]

        if use_majority:
            gold_s, s_status = _majority_or_blank(sents)
            gold_e, e_status = _majority_or_blank(emos)
            needs_adj = s_status == "TIE" or e_status == "TIE"
            if not needs_adj:
                agree_count += 1
                if s_status == "UNANIMOUS" and e_status == "UNANIMOUS":
                    flag = "NO (Unanimous 3/3)"
                else:
                    flag = "NO (Majority 2/3)"
            else:
                disagree_count += 1
                flag = "YES (Tie 1-1-1)"
        else:
            unanimous = len(set(sents)) == 1 and len(set(emos)) == 1
            needs_adj = not unanimous
            if unanimous:
                agree_count += 1
                flag = "NO (Unanimous)"
                gold_s, gold_e = sents[0], emos[0]
            else:
                disagree_count += 1
                flag = "YES"
                gold_s, gold_e = "", ""

        row_vals = [rid, content, flag, *sents, *emos, gold_s, gold_e, "", ""]
        ws.append(row_vals)
        if needs_adj:
            for col_idx in range(1, len(headers) + 1):
                ws.cell(row=ws.max_row, column=col_idx).fill = disagree_fill

    ws_sp = wb.create_sheet("Gold_Evidence_Spans")
    sp_headers = [
        "review_id",
        "target_dimension",
        "target_label",
        "evidence_text",
        "start_char",
        "end_char",
        "evidence_type",
        "proposed_by",
        "keep (YES/NO)",
    ]
    ws_sp.append(sp_headers)
    for col_idx in range(1, len(sp_headers) + 1):
        cell = ws_sp.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font

    for rid in review_ids:
        seen: dict[tuple[str, str], dict[str, Any]] = {}
        proposers: dict[tuple[str, str], list[str]] = {}
        for ann in annotators:
            for sp in ann["spans"].get(rid, []):
                key = (sp["target_dimension"], sp["evidence_text"].lower())
                if key not in seen:
                    seen[key] = sp
                    proposers[key] = []
                if ann["name"] not in proposers[key]:
                    proposers[key].append(ann["name"])
        for key, sp in seen.items():
            ws_sp.append(
                [
                    rid,
                    sp["target_dimension"],
                    sp["target_label"],
                    sp["evidence_text"],
                    sp["start_char"],
                    sp["end_char"],
                    sp["evidence_type"],
                    ", ".join(proposers[key]),
                    "YES",
                ]
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    wb.close()
    return agree_count, disagree_count


def finalize_gold_annotations(adj_path: Path) -> None:
    """Export human-adjudicated gold test annotations to dataset/processed/."""
    wb = openpyxl.load_workbook(adj_path, read_only=True, data_only=True)
    ws = wb["Adjudication"]
    records: dict[str, dict[str, Any]] = {}
    unresolved = []

    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        rid = str(row[0]).strip()
        gold_sent = str(row[9] or "").strip()
        gold_emo = str(row[10] or "").strip()
        if not gold_sent or not gold_emo:
            unresolved.append(rid)
        records[rid] = {
            "review_id": rid,
            "content": str(row[1] or ""),
            "needs_adjudication": str(row[2] or ""),
            "gold_sentiment": gold_sent,
            "gold_emotion": gold_emo,
            "evidence_spans": [],
        }

    if "Gold_Evidence_Spans" in wb.sheetnames:
        for row in wb["Gold_Evidence_Spans"].iter_rows(min_row=2, values_only=True):
            if not row or row[0] is None:
                continue
            rid = str(row[0]).strip()
            keep = str(row[8] or "YES").strip().upper()
            if keep == "NO" or rid not in records:
                continue
            records[rid]["evidence_spans"].append(
                {
                    "target_dimension": str(row[1] or "").strip(),
                    "target_label": str(row[2] or "").strip(),
                    "evidence_text": str(row[3] or "").strip(),
                    "start_char": row[4],
                    "end_char": row[5],
                    "evidence_type": str(row[6] or "").strip(),
                }
            )
    wb.close()

    if unresolved:
        raise SystemExit(
            f"Masih ada {len(unresolved)} baris yang belum diisi gold_sentiment/gold_emotion: {unresolved[:10]}"
        )

    gold_json = ROOT_DIR / "dataset" / "processed" / "test_gold_annotation.json"
    gold_csv = ROOT_DIR / "dataset" / "processed" / "test_gold_annotation.csv"
    gold_json.write_text(json.dumps(list(records.values()), indent=2, ensure_ascii=False), encoding="utf-8")

    with gold_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["review_id", "content", "gold_sentiment", "gold_emotion", "num_spans"])
        for rec in records.values():
            writer.writerow([
                rec["review_id"],
                rec["content"],
                rec["gold_sentiment"],
                rec["gold_emotion"],
                len(rec["evidence_spans"]),
            ])

    print(f"Exported {len(records)} gold test annotations -> {gold_json} & {gold_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3-annotator agreement and prepare adjudication.")
    parser.add_argument("--files", nargs=3, type=Path, default=DEFAULT_FILES, help="3 annotated Excel files.")
    parser.add_argument("--majority-vote", action="store_true", help="Auto-resolve 2/3 majority and only flag 1-1-1 ties for adjudication.")
    parser.add_argument("--finalize", action="store_true", help="Export finalized adjudication_sheet.xlsx to gold files.")
    args = parser.parse_args()

    if args.finalize:
        finalize_gold_annotations(ADJ_XLSX)
        return

    for fpath in args.files:
        if not fpath.exists():
            raise SystemExit(f"Annotated file not found: {fpath}")

    annotators = [read_annotator_excel(p) for p in args.files]
    review_ids = list(annotators[0]["labels"].keys())

    sent_matrix = [[a["labels"][rid]["sentiment"] for a in annotators] for rid in review_ids]
    emo_matrix = [[a["labels"][rid]["emotion"] for a in annotators] for rid in review_ids]

    fk_sent = fleiss_kappa(sent_matrix)
    fk_emo = fleiss_kappa(emo_matrix)

    pairwise_metrics: dict[str, Any] = {}
    span_f1_scores: list[float] = []
    for i, j in combinations(range(3), 2):
        pair_name = f"{annotators[i]['name']}_vs_{annotators[j]['name']}"
        s_a = [annotators[i]["labels"][rid]["sentiment"] for rid in review_ids]
        s_b = [annotators[j]["labels"][rid]["sentiment"] for rid in review_ids]
        e_a = [annotators[i]["labels"][rid]["emotion"] for rid in review_ids]
        e_b = [annotators[j]["labels"][rid]["emotion"] for rid in review_ids]
        sp_f1 = sum(
            pairwise_span_f1(annotators[i]["spans"].get(rid, []), annotators[j]["spans"].get(rid, []))
            for rid in review_ids
        ) / len(review_ids)
        span_f1_scores.append(sp_f1)
        pairwise_metrics[pair_name] = {
            "cohen_kappa_sentiment": cohens_kappa(s_a, s_b),
            "cohen_kappa_emotion": cohens_kappa(e_a, e_b),
            "span_token_f1": round(sp_f1, 4),
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agree_count, disagree_count = build_adjudication_workbook(
        annotators, review_ids, ADJ_XLSX, use_majority=args.majority_vote
    )

    # Save disagreement_log.csv
    disagreement_csv = OUT_DIR / "disagreement_log.csv"
    with disagreement_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        names = [a["name"] for a in annotators]
        writer.writerow([
            "review_id", "content", "disagreement_type",
            f"{names[0]}_sent", f"{names[1]}_sent", f"{names[2]}_sent",
            f"{names[0]}_emo", f"{names[1]}_emo", f"{names[2]}_emo",
            f"{names[0]}_rationale", f"{names[1]}_rationale", f"{names[2]}_rationale",
        ])
        for rid in review_ids:
            sents = [a["labels"][rid]["sentiment"] for a in annotators]
            emos = [a["labels"][rid]["emotion"] for a in annotators]
            sent_diff = len(set(sents)) > 1
            emo_diff = len(set(emos)) > 1
            if not sent_diff and not emo_diff:
                continue
            dtype = "BOTH" if (sent_diff and emo_diff) else ("SENTIMENT" if sent_diff else "EMOTION")
            rationales = [a["notes"].get(rid, {}).get("rationale", "") for a in annotators]
            writer.writerow([rid, annotators[0]["labels"][rid]["content"], dtype, *sents, *emos, *rationales])

    report = {
        "total_reviews": len(review_ids),
        "annotators": [a["name"] for a in annotators],
        "fleiss_kappa_sentiment": fk_sent,
        "fleiss_kappa_emotion": fk_emo,
        "mean_pairwise_span_token_f1": round(sum(span_f1_scores) / len(span_f1_scores), 4),
        "unanimous_both_count": agree_count,
        "needs_adjudication_count": disagree_count,
        "pairwise": pairwise_metrics,
    }
    report_path = OUT_DIR / "agreement_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved: {report_path}")
    print(f"Saved: {disagreement_csv}")
    print(f"Saved: {ADJ_XLSX}")


if __name__ == "__main__":
    main()

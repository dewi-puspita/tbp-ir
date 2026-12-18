"""Step 14: Build pooled Qrels draft and finalized Qrels from test_gold_annotation.json."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

STEP3_SRC = Path(__file__).resolve().parents[2] / "Step_3_Embedding_Indexing" / "src"
sys.path.insert(0, str(STEP3_SRC))

from retriever import HybridRetriever  # noqa: E402

PAIR_TO_SECTION = {
    ("Positive", "Happy"): "S036",
    ("Positive", "Love"): "S037",
    ("Negative", "Anger"): "S038",
    ("Negative", "Sad"): "S039",
    ("Negative", "Fear"): "S040",
    ("Neutral", "Neutral"): "S041",
}

CORE_POLICY_SECTIONS = {"S005", "S006", "S007"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_answerable(item: dict[str, Any]) -> tuple[bool, str | None]:
    spans = item.get("evidence_spans") or []
    if not spans:
        return False, "no_evidence_spans"
    # Mark off-mapping tie cases or explicit insufficient notes if present
    note = (item.get("adjudication_notes") or "").lower()
    if "insufficient" in note or "unanswerable" in note:
        return False, "adjudication_insufficient"
    return True, None


def _suggest_policy_relevance(item: dict[str, Any], chunk: dict[str, Any]) -> tuple[int, str]:
    sec_id = chunk.get("section_id")
    g_sent = item["gold_sentiment"]
    g_emo = item["gold_emotion"]
    pair = (g_sent, g_emo)
    spans = item.get("evidence_spans") or []
    has_implicit = any(s.get("evidence_type") == "Implicit" for s in spans)
    has_explicit = any(s.get("evidence_type") == "Explicit" for s in spans)

    if sec_id == PAIR_TO_SECTION.get(pair):
        return 2, f"exact_pair_guideline:{g_sent}-{g_emo}"
    if pair not in PAIR_TO_SECTION and sec_id in {"S008", "S026"}:
        return 2, "off_mapping_consistency_rule"
    if has_implicit and sec_id in {"S018", "S025"}:
        return 2, "implicit_evidence_rule"
    if sec_id in CORE_POLICY_SECTIONS:
        return 1, "core_label_definition_and_mapping"
    if sec_id == "S012" and g_emo in {"Happy", "Love", "Anger", "Sad", "Fear"}:
        return 1, "adjacent_emotion_distinction"
    if has_explicit and sec_id == "S025":
        return 1, "explicit_evidence_rule"
    if sec_id in {"S015", "S016", "S017"} and "Tie" in (item.get("needs_adjudication") or ""):
        return 1, "ambiguous_or_mixed_context_rule"
    return 0, "not_directly_required"


def _suggest_review_relevance(
    item: dict[str, Any], query_domain: str, chunk: dict[str, Any]
) -> tuple[int, str]:
    g_sent = item["gold_sentiment"]
    g_emo = item["gold_emotion"]
    c_sent = chunk.get("sentiment")
    c_emo = chunk.get("emotion")
    c_dom = chunk.get("domain")

    if c_sent == g_sent and c_emo == g_emo and c_dom == query_domain:
        return 2, "exact_sentiment_emotion_and_domain"
    if c_sent == g_sent and c_emo == g_emo:
        return 1, "exact_sentiment_emotion_diff_domain"
    if c_sent == g_sent and c_dom == query_domain:
        return 1, "same_sentiment_and_domain"
    return 0, "label_mismatch"


def generate_qrels(
    gold_path: Path,
    test_csv_path: Path,
    index_root: Path,
    output_dir: Path,
    pool_k_policy: int = 5,
    pool_k_reviews: int = 8,
    local_files_only: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    gold_items = json.loads(gold_path.read_text(encoding="utf-8"))
    test_df = pd.read_csv(test_csv_path)
    domain_map = dict(zip(test_df["content_id"], test_df["domain"]))

    retriever = HybridRetriever(
        index_root=index_root,
        dense_model_key="e5",
        strategy="heading_aware",
        reranker_model=None,
        local_files_only=local_files_only,
    )
    chunk_map = retriever.chunk_map
    policy_by_sec = {
        c["section_id"]: c
        for c in retriever.metadata
        if c.get("document_type") == "label_policy" and c.get("section_id")
    }

    queries_out: list[dict[str, Any]] = []
    review_sheet_rows: list[dict[str, Any]] = []
    qrels_rows: list[dict[str, Any]] = []

    for item in gold_items:
        qid = item["review_id"]
        qtext = item["content"]
        qdomain = domain_map.get(qid, "General")
        answerable, unans_reason = _detect_answerable(item)

        queries_out.append(
            {
                "query_id": qid,
                "content": qtext,
                "domain": qdomain,
                "gold_sentiment": item["gold_sentiment"],
                "gold_emotion": item["gold_emotion"],
                "needs_adjudication": item.get("needs_adjudication"),
                "answerable": answerable,
                "unanswerable_reason": unans_reason,
            }
        )

        # Pool candidates from dense, bm25, and hybrid (separately for policy & reviews)
        pooled_cids: set[str] = set()
        for mode in ("dense", "bm25", "hybrid"):
            p_hits = retriever.retrieve(
                qtext, mode=mode, top_k=pool_k_policy, document_type="label_policy"
            )["results"]
            r_hits = retriever.retrieve(
                qtext, mode=mode, top_k=pool_k_reviews, document_type="labeled_review"
            )["results"]
            for h in p_hits + r_hits:
                pooled_cids.add(h["chunk_id"])

        # Always include canonical policy sections for this gold pair & core rules
        pair_sec = PAIR_TO_SECTION.get((item["gold_sentiment"], item["gold_emotion"]))
        for sec in filter(None, [pair_sec, *CORE_POLICY_SECTIONS, "S008", "S018", "S025", "S026"]):
            if sec in policy_by_sec:
                pooled_cids.add(policy_by_sec[sec]["chunk_id"])

        for cid in sorted(pooled_cids):
            chunk = chunk_map[cid]
            dtype = chunk["document_type"]
            if dtype == "label_policy":
                rel, reason = _suggest_policy_relevance(item, chunk)
            else:
                rel, reason = _suggest_review_relevance(item, qdomain, chunk)

            review_sheet_rows.append(
                {
                    "qrels_id": f"QREL_TEST_{qid}_{cid}",
                    "query_id": qid,
                    "query_domain": qdomain,
                    "gold_sentiment": item["gold_sentiment"],
                    "gold_emotion": item["gold_emotion"],
                    "answerable": answerable,
                    "query_text": qtext,
                    "chunk_id": cid,
                    "document_id": chunk["document_id"],
                    "section_id": chunk.get("section_id") or "",
                    "document_type": dtype,
                    "cand_domain": chunk.get("domain") or "",
                    "cand_sentiment": chunk.get("sentiment") or "",
                    "cand_emotion": chunk.get("emotion") or "",
                    "section_title": chunk.get("section_title") or "",
                    "candidate_text": chunk["content"][:240].replace("\n", " "),
                    "suggested_relevance": rel,
                    "human_relevance": rel,
                    "rule_reason": reason,
                }
            )

            if answerable and rel > 0:
                qrels_rows.append(
                    {
                        "qrels_id": f"QREL_TEST_{qid}_{cid}",
                        "query_id": qid,
                        "chunk_id": cid,
                        "document_id": chunk["document_id"],
                        "section_id": chunk.get("section_id"),
                        "document_type": dtype,
                        "relevance_level": rel,
                        "doc_version": chunk.get("policy_version") or "v1.0",
                        "answerable": answerable,
                        "rule_reason": reason,
                    }
                )

    queries_path = output_dir / "queries_test.jsonl"
    with open(queries_path, "w", encoding="utf-8") as f:
        for q in queries_out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    sheet_path = output_dir / "qrels_review_sheet.csv"
    if review_sheet_rows:
        with open(sheet_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(review_sheet_rows[0].keys()))
            writer.writeheader()
            writer.writerows(review_sheet_rows)

    qrels_jsonl_path = output_dir / "qrels_test.jsonl"
    with open(qrels_jsonl_path, "w", encoding="utf-8") as f:
        for row in qrels_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    qrels_tsv_path = output_dir / "qrels_test.tsv"
    with open(qrels_tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["query_id", "chunk_id", "relevance_level", "document_id", "section_id", "doc_version"])
        for row in qrels_rows:
            writer.writerow([
                row["query_id"],
                row["chunk_id"],
                row["relevance_level"],
                row["document_id"],
                row["section_id"] or "",
                row["doc_version"],
            ])

    ans_count = sum(1 for q in queries_out if q["answerable"])
    rel_1 = sum(1 for r in qrels_rows if r["relevance_level"] == 1)
    rel_2 = sum(1 for r in qrels_rows if r["relevance_level"] == 2)
    manifest = {
        "qrels_version": "v1.0-draft",
        "canonical_chunk_strategy": "heading_aware",
        "doc_version": "v1.0",
        "total_queries": len(queries_out),
        "answerable_queries": ans_count,
        "unanswerable_queries": len(queries_out) - ans_count,
        "total_pooled_pairs": len(review_sheet_rows),
        "total_positive_qrels": len(qrels_rows),
        "relevance_counts": {"level_1": rel_1, "level_2": rel_2},
        "sha256": {
            "queries_test": sha256_file(queries_path),
            "qrels_test_jsonl": sha256_file(qrels_jsonl_path),
            "qrels_test_tsv": sha256_file(qrels_tsv_path),
            "qrels_review_sheet": sha256_file(sheet_path),
        },
    }
    (output_dir / "qrels_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def finalize_from_sheet(sheet_path: Path, queries_path: Path, output_dir: Path) -> None:
    """Freeze finalized Qrels from human-reviewed qrels_review_sheet.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(sheet_path)
    queries = [json.loads(l) for l in queries_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    ans_by_qid: dict[str, bool] = {}
    for qid, grp in df.groupby("query_id"):
        ans_by_qid[qid] = bool(grp["answerable"].iloc[0])

    for q in queries:
        qid = q["query_id"]
        if qid in ans_by_qid:
            q["answerable"] = ans_by_qid[qid]
            if not q["answerable"] and not q.get("unanswerable_reason"):
                q["unanswerable_reason"] = "human_marked_unanswerable"

    with open(queries_path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    qrels_rows = []
    for _, row in df.iterrows():
        rel = int(row["human_relevance"])
        ans = bool(row["answerable"])
        if ans and rel > 0:
            qrels_rows.append(
                {
                    "qrels_id": row["qrels_id"],
                    "query_id": row["query_id"],
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "section_id": None if pd.isna(row["section_id"]) or str(row["section_id"]) == "" else str(row["section_id"]),
                    "document_type": row["document_type"],
                    "relevance_level": rel,
                    "doc_version": "v1.0",
                    "answerable": ans,
                    "rule_reason": row["rule_reason"],
                }
            )

    qrels_jsonl_path = output_dir / "qrels_test.jsonl"
    with open(qrels_jsonl_path, "w", encoding="utf-8") as f:
        for r in qrels_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    qrels_tsv_path = output_dir / "qrels_test.tsv"
    with open(qrels_tsv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["query_id", "chunk_id", "relevance_level", "document_id", "section_id", "doc_version"])
        for r in qrels_rows:
            writer.writerow([
                r["query_id"],
                r["chunk_id"],
                r["relevance_level"],
                r["document_id"],
                r["section_id"] or "",
                r["doc_version"],
            ])

    ans_count = sum(1 for q in queries if q["answerable"])
    rel_1 = sum(1 for r in qrels_rows if r["relevance_level"] == 1)
    rel_2 = sum(1 for r in qrels_rows if r["relevance_level"] == 2)
    manifest = {
        "qrels_version": "v1.0-final",
        "canonical_chunk_strategy": "heading_aware",
        "doc_version": "v1.0",
        "total_queries": len(queries),
        "answerable_queries": ans_count,
        "unanswerable_queries": len(queries) - ans_count,
        "total_pooled_pairs": len(df),
        "total_positive_qrels": len(qrels_rows),
        "relevance_counts": {"level_1": rel_1, "level_2": rel_2},
        "sha256": {
            "queries_test": sha256_file(queries_path),
            "qrels_test_jsonl": sha256_file(qrels_jsonl_path),
            "qrels_test_tsv": sha256_file(qrels_tsv_path),
            "qrels_review_sheet": sha256_file(sheet_path),
        },
    }
    (output_dir / "qrels_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def main():
    repo_root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description="Build pooled Qrels from test_gold_annotation.json.")
    ap.add_argument("--gold", default=str(repo_root / "dataset/processed/test_gold_annotation.json"))
    ap.add_argument("--test-csv", default=str(repo_root / "dataset/processed/test.csv"))
    ap.add_argument(
        "--index-root",
        default=str(repo_root / "fase 3/Step_3_Embedding_Indexing/outputs/indexes"),
    )
    ap.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[1] / "outputs"))
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--finalize", action="store_true", help="Freeze Qrels from reviewed qrels_review_sheet.csv.")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    if args.finalize:
        finalize_from_sheet(
            sheet_path=out_dir / "qrels_review_sheet.csv",
            queries_path=out_dir / "queries_test.jsonl",
            output_dir=out_dir,
        )
        return

    generate_qrels(
        gold_path=Path(args.gold),
        test_csv_path=Path(args.test_csv),
        index_root=Path(args.index_root),
        output_dir=out_dir,
        local_files_only=args.local_files_only,
    )


if __name__ == "__main__":
    main()

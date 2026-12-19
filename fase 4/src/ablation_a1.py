"""Ablation A1 (Anggota 1): Fixed vs Heading-Aware vs Hierarchical Chunking.

Evaluates all 3 chunking strategies on identical Qrels (section-level matching)
and logs passage recall, nDCG@10, MRR@10, index size, and context length.

Usage:
  python "fase 4/src/ablation_a1.py"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
RETRIEVAL_SRC = ROOT_DIR / "src" / "retrieval"
if str(RETRIEVAL_SRC) not in sys.path:
    sys.path.insert(0, str(RETRIEVAL_SRC))

from eval_retrieval import evaluate_mode, load_jsonl  # noqa: E402
from retriever import HybridRetriever  # noqa: E402


def _chunk_stats(chunks_file: Path, index_dir: Path) -> dict[str, Any]:
    rows = load_jsonl(chunks_file)
    policy_rows = [r for r in rows if r.get("document_type") == "label_policy"]
    avg_policy_chars = (
        round(sum(len(r.get("content", "")) for r in policy_rows) / len(policy_rows), 1)
        if policy_rows
        else 0.0
    )
    faiss_bytes = (index_dir / "index.faiss").stat().st_size if (index_dir / "index.faiss").exists() else 0
    return {
        "total_chunks": len(rows),
        "policy_chunks": len(policy_rows),
        "avg_policy_chunk_chars": avg_policy_chars,
        "faiss_index_kb": round(faiss_bytes / 1024, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation A1: Chunking strategy comparison.")
    parser.add_argument("--model", choices=["e5", "minilm"], default="e5")
    parser.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"])
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    qrels_dir = ROOT_DIR / "retrieval" / "qrels"
    queries = load_jsonl(qrels_dir / "queries_test.jsonl")
    qrels = load_jsonl(qrels_dir / "qrels_test.jsonl")

    qrels_by_query: dict[str, dict[str, int]] = {}
    for r in qrels:
        qid = r["query_id"]
        doc_id = r.get("document_id")
        sec_id = r.get("section_id")
        key = f"SEC:{doc_id}:{sec_id}" if (doc_id == "POLICY_V1" and sec_id) else r["chunk_id"]
        qrels_by_query.setdefault(qid, {})[key] = max(
            qrels_by_query.get(qid, {}).get(key, 0), int(r["relevance_level"])
        )

    out_dir = ROOT_DIR / "output" / "experiments" / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, Any]] = []
    for strategy in ("fixed", "heading_aware", "hierarchical"):
        chunks_file = ROOT_DIR / "retrieval" / "embedding" / "chunks" / f"{strategy}_chunks.jsonl"
        index_dir = ROOT_DIR / "retrieval" / "vector_db" / args.model / strategy
        stats = _chunk_stats(chunks_file, index_dir)

        retriever = HybridRetriever(
            index_root=ROOT_DIR / "retrieval" / "vector_db",
            dense_model_key=args.model,
            strategy=strategy,
            reranker_model=None,
            local_files_only=args.local_files_only,
        )
        for mode in args.modes:
            res = evaluate_mode(
                retriever=retriever,
                queries=queries,
                qrels_by_query=qrels_by_query,
                mode=mode,
                use_section_matching=True,
                split_doc_type=True,
                k_policy=3,
                k_reviews=7,
                use_domain_filter=False,
            )
            res.update(stats)
            rows_out.append(res)

    json_path = out_dir / "A1_chunking_eval.json"
    csv_path = out_dir / "A1_chunking_eval.csv"
    json_path.write_text(json.dumps(rows_out, indent=2, ensure_ascii=False), encoding="utf-8")

    if rows_out:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)

    print(f"Saved A1 results -> {json_path} & {csv_path}")
    print(json.dumps(rows_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Evaluate retrieval modes (dense, bm25, hybrid, hybrid_rerank) on Qrels using Recall@5/10, nDCG@10, MRR@10."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

STEP3_SRC = Path(__file__).resolve().parents[2] / "Step_3_Embedding_Indexing" / "src"
sys.path.insert(0, str(STEP3_SRC))

from retriever import DEFAULT_RERANKER, HybridRetriever  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dcg_at_k(relevances: list[int], k: int) -> float:
    return sum(
        (2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(ranked_rels: list[int], ideal_rels: list[int], k: int) -> float:
    idcg = dcg_at_k(sorted(ideal_rels, reverse=True), k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_rels, k) / idcg


def evaluate_mode(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
    qrels_by_query: dict[str, dict[str, int]],
    mode: str,
    top_k: int = 10,
    use_section_matching: bool = False,
    split_doc_type: bool = False,
    k_policy: int = 3,
    k_reviews: int = 7,
    use_domain_filter: bool = False,
) -> dict[str, Any]:
    r5_list, r10_list, ndcg10_list, mrr10_list, lat_list = [], [], [], [], []

    for q in queries:
        if not q.get("answerable", True):
            continue
        qid = q["query_id"]
        rel_map = qrels_by_query.get(qid, {})
        if not rel_map:
            continue

        if split_doc_type:
            p_res = retriever.retrieve(
                query=q["content"], mode=mode, top_k=k_policy, candidate_k=25, document_type="label_policy"
            )
            dom = q.get("domain") if use_domain_filter else None
            r_res = retriever.retrieve(
                query=q["content"], mode=mode, top_k=k_reviews, candidate_k=25, document_type="labeled_review", domain=dom
            )
            if dom and len(r_res["results"]) < k_reviews:
                fb = retriever.retrieve(
                    query=q["content"], mode=mode, top_k=k_reviews, candidate_k=25, document_type="labeled_review"
                )
                seen_fb = {x["chunk_id"] for x in r_res["results"]}
                for x in fb["results"]:
                    if x["chunk_id"] not in seen_fb:
                        r_res["results"].append(x)
                        seen_fb.add(x["chunk_id"])
                    if len(r_res["results"]) >= k_reviews:
                        break
            combined = p_res["results"] + r_res["results"]
            lat_list.append(p_res["latency_ms"] + r_res["latency_ms"])
        else:
            res = retriever.retrieve(query=q["content"], mode=mode, top_k=top_k, candidate_k=25)
            combined = res["results"]
            lat_list.append(res["latency_ms"])

        ranked_keys: list[str] = []
        ranked_rels: list[int] = []
        seen_keys: set[str] = set()
        for hit in combined:
            key = (
                f"{hit['document_id']}:{hit['section_id']}"
                if use_section_matching and hit.get("section_id")
                else hit["chunk_id"]
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
            ranked_keys.append(key)
            ranked_rels.append(rel_map.get(key, 0))

        total_rel = sum(1 for v in rel_map.values() if v > 0)
        hits_5 = sum(1 for r in ranked_rels[:5] if r > 0)
        hits_10 = sum(1 for r in ranked_rels[:10] if r > 0)

        r5_list.append(hits_5 / total_rel)
        r10_list.append(hits_10 / total_rel)
        ndcg10_list.append(ndcg_at_k(ranked_rels, list(rel_map.values()), 10))

        rr = 0.0
        for idx, r in enumerate(ranked_rels[:10], 1):
            if r > 0:
                rr = 1.0 / idx
                break
        mrr10_list.append(rr)

    n = len(r10_list) or 1
    return {
        "mode": mode,
        "dense_model": retriever.dense_model_key,
        "strategy": retriever.strategy,
        "evaluated_queries": len(r10_list),
        "Recall@5": round(sum(r5_list) / n, 4),
        "Recall@10": round(sum(r10_list) / n, 4),
        "nDCG@10": round(sum(ndcg10_list) / n, 4),
        "MRR@10": round(sum(mrr10_list) / n, 4),
        "avg_latency_ms": round(sum(lat_list) / n, 2),
    }


def main():
    step4_out = Path(__file__).resolve().parents[1] / "outputs"
    repo_root = Path(__file__).resolve().parents[3]

    ap = argparse.ArgumentParser(description="Evaluate retrieval on Qrels (Ablation A1/A2).")
    ap.add_argument("--queries", default=str(step4_out / "queries_test.jsonl"))
    ap.add_argument("--qrels", default=str(step4_out / "qrels_test.jsonl"))
    ap.add_argument(
        "--index-root",
        default=str(repo_root / "fase 3/Step_3_Embedding_Indexing/outputs/indexes"),
    )
    ap.add_argument("--model", choices=["e5", "minilm"], default="e5")
    ap.add_argument("--strategy", choices=["fixed", "heading_aware", "hierarchical"], default="heading_aware")
    ap.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"])
    ap.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    ap.add_argument("--section-matching", action="store_true")
    ap.add_argument("--split-doc-type", action="store_true", help="Allocate dedicated slots for label_policy and labeled_review.")
    ap.add_argument("--k-policy", type=int, default=3)
    ap.add_argument("--k-reviews", type=int, default=7)
    ap.add_argument("--use-domain-filter", action="store_true", help="Filter labeled_review by query domain (with fallback).")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--output", default=str(step4_out / "retrieval_eval_report.json"))
    args = ap.parse_args()

    queries = load_jsonl(Path(args.queries))
    qrels = load_jsonl(Path(args.qrels))

    qrels_by_query: dict[str, dict[str, int]] = {}
    for r in qrels:
        qid = r["query_id"]
        key = (
            f"{r['document_id']}:{r['section_id']}"
            if args.section_matching and r.get("section_id")
            else r["chunk_id"]
        )
        qrels_by_query.setdefault(qid, {})[key] = max(
            qrels_by_query.get(qid, {}).get(key, 0), int(r["relevance_level"])
        )

    use_reranker = "hybrid_rerank" in args.modes
    retriever = HybridRetriever(
        index_root=args.index_root,
        dense_model_key=args.model,
        strategy=args.strategy,
        reranker_model=args.reranker_model if use_reranker else None,
        local_files_only=args.local_files_only,
    )

    reports = [
        evaluate_mode(
            retriever=retriever,
            queries=queries,
            qrels_by_query=qrels_by_query,
            mode=mode,
            top_k=10,
            use_section_matching=args.section_matching,
            split_doc_type=args.split_doc_type,
            k_policy=args.k_policy,
            k_reviews=args.k_reviews,
            use_domain_filter=args.use_domain_filter,
        )
        for mode in args.modes
    ]
    Path(args.output).write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

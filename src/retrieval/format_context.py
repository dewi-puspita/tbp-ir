"""Step 13: Format retrieved policy rules & train examples into a token-budgeted LLM context."""

import argparse
import json
from pathlib import Path
from typing import Any

from retriever import DEFAULT_RERANKER, DENSE_MODELS, HybridRetriever


def _estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~1.35x word count for Indonesian/English)."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.35))


def _format_policy_block(hit: dict[str, Any], idx: int) -> str:
    sec_id = hit.get("section_id") or "-"
    sec_title = hit.get("section_title") or "-"
    ver = hit.get("policy_version") or "v1.0"
    return (
        f"[POLICY {idx}] id={hit['chunk_id']} | version={ver} | "
        f"section={sec_id} ({sec_title}) | score={hit['score']:.4f}\n"
        f"{hit['content'].strip()}"
    )


def _format_review_block(hit: dict[str, Any], idx: int) -> str:
    domain = hit.get("domain") or "Unknown"
    sent = hit.get("sentiment") or "Unknown"
    emo = hit.get("emotion") or "Unknown"
    # Quote/indent review content to clearly separate untrusted review text from instructions
    safe_content = hit["content"].strip().replace("\n", " ")
    return (
        f"[EXAMPLE {idx}] doc_id={hit['document_id']} | domain={domain} | "
        f"sentiment={sent} | emotion={emo} | score={hit['score']:.4f}\n"
        f"Review: \"{safe_content}\""
    )


def build_retrieval_context(
    retriever: HybridRetriever,
    query: str,
    mode: str = "hybrid",
    k_policy: int = 2,
    k_reviews: int = 3,
    domain: str | None = None,
    policy_version: str = "v1.0",
    max_context_tokens: int = 1500,
    split_by_doc_type: bool = True,
) -> dict[str, Any]:
    """Retrieve and format context under a strict token budget for B2-B6."""
    if split_by_doc_type:
        policy_res = retriever.retrieve(
            query=query,
            mode=mode,
            top_k=k_policy,
            document_type="label_policy",
            policy_version=policy_version,
        )
        review_res = retriever.retrieve(
            query=query,
            mode=mode,
            top_k=k_reviews,
            document_type="labeled_review",
            domain=domain,
            policy_version=policy_version,
        )
        # Fallback if domain filter yields fewer than k_reviews
        if domain and len(review_res["results"]) < k_reviews:
            fallback_res = retriever.retrieve(
                query=query,
                mode=mode,
                top_k=k_reviews,
                document_type="labeled_review",
                domain=None,
                policy_version=policy_version,
            )
            seen = {r["chunk_id"] for r in review_res["results"]}
            for item in fallback_res["results"]:
                if item["chunk_id"] not in seen:
                    review_res["results"].append(item)
                    seen.add(item["chunk_id"])
                if len(review_res["results"]) >= k_reviews:
                    break

        policy_hits = policy_res["results"]
        review_hits = review_res["results"]
        total_latency_ms = round(policy_res["latency_ms"] + review_res["latency_ms"], 2)
        reranker_status = review_res["reranker_status"]
    else:
        # Mixed retrieval (e.g. Naive RAG B2)
        mixed = retriever.retrieve(
            query=query,
            mode=mode,
            top_k=k_policy + k_reviews,
            policy_version=policy_version,
        )
        policy_hits = [h for h in mixed["results"] if h["document_type"] == "label_policy"]
        review_hits = [h for h in mixed["results"] if h["document_type"] == "labeled_review"]
        total_latency_ms = mixed["latency_ms"]
        reranker_status = mixed["reranker_status"]

    sections: list[str] = []
    used_tokens = 0
    included_policies: list[dict[str, Any]] = []
    included_reviews: list[dict[str, Any]] = []
    truncated = False

    policy_blocks: list[str] = []
    for i, hit in enumerate(policy_hits, 1):
        blk = _format_policy_block(hit, i)
        tok = _estimate_tokens(blk)
        if used_tokens + tok <= max_context_tokens:
            policy_blocks.append(blk)
            included_policies.append(hit)
            used_tokens += tok
        else:
            truncated = True

    if policy_blocks:
        sections.append("=== LABEL POLICY RULES ===\n" + "\n\n".join(policy_blocks))

    review_blocks: list[str] = []
    for i, hit in enumerate(review_hits, 1):
        blk = _format_review_block(hit, i)
        tok = _estimate_tokens(blk)
        if used_tokens + tok <= max_context_tokens:
            review_blocks.append(blk)
            included_reviews.append(hit)
            used_tokens += tok
        else:
            truncated = True

    if review_blocks:
        sections.append("=== SIMILAR LABELED EXAMPLES (TRAIN CORPUS) ===\n" + "\n\n".join(review_blocks))

    context_text = "\n\n".join(sections) if sections else "(No context retrieved)"

    return {
        "query": query,
        "mode": mode,
        "dense_model": retriever.dense_model_key,
        "strategy": retriever.strategy,
        "split_by_doc_type": split_by_doc_type,
        "domain_filter": domain,
        "policy_version": policy_version,
        "max_context_tokens": max_context_tokens,
        "estimated_tokens": _estimate_tokens(context_text),
        "truncated": truncated,
        "reranker_status": reranker_status,
        "retrieval_latency_ms": total_latency_ms,
        "policy_count": len(included_policies),
        "review_count": len(included_reviews),
        "policy_ids": [p["chunk_id"] for p in included_policies],
        "review_ids": [r["document_id"] for r in included_reviews],
        "context_text": context_text,
    }


def main():
    ap = argparse.ArgumentParser(description="Format retrieval context for LLM input (Step 13).")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid", "hybrid_rerank"], default="hybrid")
    ap.add_argument("--model", choices=DENSE_MODELS, default="e5")
    ap.add_argument("--strategy", choices=["fixed", "heading_aware", "hierarchical"], default="heading_aware")
    ap.add_argument("--query", required=True)
    ap.add_argument("--k-policy", type=int, default=2)
    ap.add_argument("--k-reviews", type=int, default=3)
    ap.add_argument("--domain", choices=["General", "Game", "Finance", "News", "Education"], default=None)
    ap.add_argument("--max-context-tokens", type=int, default=1500)
    ap.add_argument("--no-split-doc-type", action="store_true", help="Use single mixed search (for Naive RAG B2).")
    ap.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--index-root", default="retrieval/vector_db")
    args = ap.parse_args()

    retriever = HybridRetriever(
        index_root=args.index_root,
        dense_model_key=args.model,
        strategy=args.strategy,
        reranker_model=args.reranker_model if args.mode == "hybrid_rerank" else None,
        local_files_only=args.local_files_only,
    )
    res = build_retrieval_context(
        retriever=retriever,
        query=args.query,
        mode=args.mode,
        k_policy=args.k_policy,
        k_reviews=args.k_reviews,
        domain=args.domain,
        max_context_tokens=args.max_context_tokens,
        split_by_doc_type=not args.no_split_doc_type,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "context_text"}, ensure_ascii=False, indent=2))
    print("\n--- FORMATTED CONTEXT ---\n")
    print(res["context_text"])


if __name__ == "__main__":
    main()

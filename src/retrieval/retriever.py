"""Unified retrieval engine: Dense, BM25, Hybrid (RRF), Reranker, and Metadata Filtering."""

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import faiss
from sentence_transformers import CrossEncoder, SentenceTransformer

from bm25_index import BM25Okapi, tokenize  # noqa: F401 (needed for pickle)

DENSE_MODELS = {
    "e5": "intfloat/multilingual-e5-small",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}

DEFAULT_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def _matches_filters(
    row: dict[str, Any],
    document_type: str | None = None,
    domain: str | None = None,
    policy_version: str | None = None,
) -> bool:
    if document_type and row.get("document_type") != document_type:
        return False
    if policy_version and row.get("policy_version") != policy_version:
        return False
    if domain and row.get("document_type") == "labeled_review":
        if row.get("domain") != domain:
            return False
    return True


def _format_hit(row: dict[str, Any], rank: int, score: float, stage: str) -> dict[str, Any]:
    return {
        "rank": rank,
        "score": float(score),
        "stage": stage,
        "chunk_id": row["chunk_id"],
        "document_id": row["document_id"],
        "document_type": row["document_type"],
        "domain": row.get("domain"),
        "sentiment": row.get("sentiment"),
        "emotion": row.get("emotion"),
        "section_id": row.get("section_id"),
        "section_title": row.get("section_title"),
        "policy_version": row.get("policy_version"),
        "content": row["content"],
    }


class HybridRetriever:
    """Supports dense, bm25, hybrid (RRF), and hybrid_rerank with metadata filtering."""

    def __init__(
        self,
        index_root: str | Path = "retrieval/vector_db",
        dense_model_key: str = "e5",
        strategy: str = "heading_aware",
        reranker_model: str | None = None,
        local_files_only: bool = False,
    ):
        self.index_root = Path(index_root)
        self.dense_model_key = dense_model_key
        self.strategy = strategy
        self.local_files_only = local_files_only

        dense_dir = self.index_root / dense_model_key / strategy
        self.faiss_index = faiss.read_index(str(dense_dir / "index.faiss"))
        with open(dense_dir / "metadata.jsonl", encoding="utf-8") as f:
            self.metadata = [json.loads(line) for line in f if line.strip()]
        self.chunk_map = {row["chunk_id"]: row for row in self.metadata}

        bm25_dir = (
            self.index_root.parent / "bm25" / strategy
            if self.index_root.name == "vector_db"
            else self.index_root / "bm25" / strategy
        )
        with open(bm25_dir / "bm25_index.pkl", "rb") as f:
            bm25_obj = pickle.load(f)
        self.bm25: BM25Okapi = (
            BM25Okapi.from_dict(bm25_obj) if isinstance(bm25_obj, dict) else bm25_obj
        )

        self.embed_model = SentenceTransformer(
            DENSE_MODELS[dense_model_key], local_files_only=local_files_only
        )
        self.reranker_model_name = reranker_model
        self._reranker: CrossEncoder | None = None
        self._reranker_error: str | None = None

    def _get_reranker(self) -> CrossEncoder | None:
        if not self.reranker_model_name:
            return None
        if self._reranker is None and self._reranker_error is None:
            try:
                self._reranker = CrossEncoder(
                    self.reranker_model_name, local_files_only=self.local_files_only
                )
            except Exception as exc:
                self._reranker_error = str(exc)
        return self._reranker

    def search_dense(
        self,
        query: str,
        top_k: int = 10,
        document_type: str | None = None,
        domain: str | None = None,
        policy_version: str | None = None,
    ) -> list[dict[str, Any]]:
        q_text = f"query: {query}" if self.dense_model_key == "e5" else query
        qvec = self.embed_model.encode(
            [q_text], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        # Search full corpus (353-359 items) so post-filtering never truncates valid matches
        scores, ids = self.faiss_index.search(qvec, len(self.metadata))
        hits = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            row = self.metadata[idx]
            if not _matches_filters(row, document_type, domain, policy_version):
                continue
            hits.append(_format_hit(row, len(hits) + 1, float(score), "dense"))
            if len(hits) >= top_k:
                break
        return hits

    def search_bm25(
        self,
        query: str,
        top_k: int = 10,
        document_type: str | None = None,
        domain: str | None = None,
        policy_version: str | None = None,
    ) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = []
        for idx in ranked_idx:
            row = self.metadata[idx]
            if not _matches_filters(row, document_type, domain, policy_version):
                continue
            hits.append(_format_hit(row, len(hits) + 1, float(scores[idx]), "bm25"))
            if len(hits) >= top_k:
                break
        return hits

    def search_hybrid(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 25,
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        bm25_weight: float = 0.4,
        document_type: str | None = None,
        domain: str | None = None,
        policy_version: str | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        dense_hits = self.search_dense(
            query, top_k=candidate_k, document_type=document_type, domain=domain, policy_version=policy_version
        )
        bm25_hits = self.search_bm25(
            query, top_k=candidate_k, document_type=document_type, domain=domain, policy_version=policy_version
        )

        rrf_scores: dict[str, float] = {}
        for h in dense_hits:
            cid = h["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + dense_weight / (rrf_k + h["rank"])
        for h in bm25_hits:
            cid = h["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + bm25_weight / (rrf_k + h["rank"])

        sorted_cids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        fused_hits = [
            _format_hit(self.chunk_map[cid], rank, rrf_scores[cid], "hybrid_rrf")
            for rank, cid in enumerate(sorted_cids, 1)
        ]
        trace = {"dense": dense_hits, "bm25": bm25_hits, "hybrid": fused_hits}
        return fused_hits, trace

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
        rrf_alpha: float = 0.7,
    ) -> tuple[list[dict[str, Any]], str]:
        if not candidates:
            return [], "no_candidates"
        reranker = self._get_reranker()
        if reranker is None:
            reason = self._reranker_error or "reranker_not_configured"
            return candidates[:top_k], f"fallback_hybrid:{reason}"

        pairs = [(query, c["content"]) for c in candidates]
        ce_scores = [float(s) for s in reranker.predict(pairs)]
        rrf_scores = [float(c["score"]) for c in candidates]

        def _minmax(vals: list[float]) -> list[float]:
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-9:
                return [1.0 for _ in vals]
            return [(v - lo) / (hi - lo) for v in vals]

        norm_rrf = _minmax(rrf_scores)
        norm_ce = _minmax(ce_scores)

        rescored = []
        for cand, r_norm, c_norm in zip(candidates, norm_rrf, norm_ce):
            blended = rrf_alpha * r_norm + (1.0 - rrf_alpha) * c_norm
            row = self.chunk_map[cand["chunk_id"]]
            rescored.append((blended, row))
        rescored.sort(key=lambda x: x[0], reverse=True)
        reranked = [
            _format_hit(row, rank, score, "reranked")
            for rank, (score, row) in enumerate(rescored[:top_k], 1)
        ]
        return reranked, f"cross_encoder_blended:{self.reranker_model_name}:alpha={rrf_alpha}"

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        candidate_k: int = 20,
        document_type: str | None = None,
        domain: str | None = None,
        policy_version: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace: dict[str, Any] = {}
        reranker_status = "not_used"

        if mode == "dense":
            results = self.search_dense(
                query, top_k=top_k, document_type=document_type, domain=domain, policy_version=policy_version
            )
            trace["dense"] = results
        elif mode == "bm25":
            results = self.search_bm25(
                query, top_k=top_k, document_type=document_type, domain=domain, policy_version=policy_version
            )
            trace["bm25"] = results
        elif mode == "hybrid":
            results, trace = self.search_hybrid(
                query, top_k=top_k, candidate_k=candidate_k, document_type=document_type, domain=domain, policy_version=policy_version
            )
        elif mode == "hybrid_rerank":
            fused, trace = self.search_hybrid(
                query, top_k=candidate_k, candidate_k=max(candidate_k, 25),
                document_type=document_type, domain=domain, policy_version=policy_version
            )
            results, reranker_status = self.rerank(query, fused, top_k=top_k)
            trace["reranked"] = results
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "query": query,
            "mode": mode,
            "dense_model": self.dense_model_key,
            "strategy": self.strategy,
            "filters": {
                "document_type": document_type,
                "domain": domain,
                "policy_version": policy_version,
            },
            "reranker_status": reranker_status,
            "latency_ms": latency_ms,
            "results": results,
            "trace": trace,
        }


def main():
    ap = argparse.ArgumentParser(description="Search with Dense, BM25, Hybrid RRF, Reranker, and Metadata Filters.")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid", "hybrid_rerank"], default="hybrid")
    ap.add_argument("--model", choices=DENSE_MODELS, default="e5")
    ap.add_argument("--strategy", choices=["fixed", "heading_aware", "hierarchical"], default="heading_aware")
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--candidate-k", type=int, default=20)
    ap.add_argument("--doc-type", choices=["label_policy", "labeled_review"], default=None)
    ap.add_argument("--domain", choices=["General", "Game", "Finance", "News", "Education"], default=None)
    ap.add_argument("--policy-version", default=None)
    ap.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--index-root", default="retrieval/vector_db")
    ap.add_argument("--show-trace", action="store_true")
    args = ap.parse_args()

    retriever = HybridRetriever(
        index_root=args.index_root,
        dense_model_key=args.model,
        strategy=args.strategy,
        reranker_model=args.reranker_model if args.mode == "hybrid_rerank" else None,
        local_files_only=args.local_files_only,
    )
    out = retriever.retrieve(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        document_type=args.doc_type,
        domain=args.domain,
        policy_version=args.policy_version,
    )
    if not args.show_trace:
        out.pop("trace", None)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

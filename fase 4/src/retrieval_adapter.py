"""Wrapper around Fase 3 HybridRetriever for B2-B6 experiments."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
FASE3_SRC = ROOT_DIR / "fase 3" / "Step_3_Embedding_Indexing" / "src"


class RetrievalAdapter:
    """Lazy-loading adapter connecting Fase 4 configs to Fase 3 FAISS + BM25 indexes."""

    def __init__(self, retrieval_cfg: dict[str, Any], use_reranker: bool = False):
        self.cfg = retrieval_cfg
        self.use_reranker = use_reranker
        self._retriever = None

    def _ensure_loaded(self) -> None:
        if self._retriever is not None:
            return
        if str(FASE3_SRC) not in sys.path:
            sys.path.insert(0, str(FASE3_SRC))
        from retriever import DEFAULT_RERANKER, HybridRetriever  # noqa: PLC0415

        index_root = ROOT_DIR / self.cfg["index_root"]
        reranker = self.cfg.get("reranker_model", DEFAULT_RERANKER) if self.use_reranker else None
        self._retriever = HybridRetriever(
            index_root=index_root,
            dense_model_key=self.cfg.get("dense_model_key", "e5"),
            strategy=self.cfg.get("strategy", "heading_aware"),
            reranker_model=reranker,
        )

    def search(
        self,
        query: str,
        mode: str = "dense",
        top_k: int | None = None,
        domain: str | None = None,
        document_type: str | None = None,
        policy_version: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_loaded()
        assert self._retriever is not None
        k = top_k or int(self.cfg.get("top_k", 5))
        cand_k = int(self.cfg.get("candidate_k", 20))
        return self._retriever.retrieve(
            query=query,
            mode=mode,
            top_k=k,
            candidate_k=cand_k,
            domain=domain,
            document_type=document_type,
            policy_version=policy_version,
        )

    @staticmethod
    def format_context(hits: list[dict[str, Any]], max_chars_per_hit: int = 240) -> str:
        """Format retrieved chunks into concise prompt context."""
        lines = []
        for idx, h in enumerate(hits, start=1):
            snippet = str(h.get("content", "")).replace("\n", " ")[:max_chars_per_hit]
            dtype = h.get("document_type", "unknown")
            if dtype == "labeled_review":
                meta = f"Review | domain={h.get('domain')} | Sentiment={h.get('sentiment')} | Emotion={h.get('emotion')}"
            else:
                meta = f"Policy | section={h.get('section_title') or h.get('section_id')}"
            lines.append(f"[{idx}] ({meta}) {snippet}")
        return "\n".join(lines)

"""Build and query Okapi BM25 indexes for all chunking strategies."""

import argparse
import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path

CHUNK_FILES = {
    "fixed": "fixed_chunks.jsonl",
    "heading_aware": "heading_aware_chunks.jsonl",
    "hierarchical": "hierarchical_chunks.jsonl",
}

TOKEN_PATTERN = re.compile(r"[0-9a-zA-ZÀ-ÿ_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization preserving Indonesian negation & slang."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25Okapi:
    """Lightweight, deterministic Okapi BM25 implementation."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for tokens in corpus_tokens:
            counts = Counter(tokens)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        self.avgdl = sum(self.doc_lens) / self.corpus_size if self.corpus_size else 0.0
        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            # Robertson-Sparck Jones IDF with +0.5 smoothing (floor at 0)
            idf_val = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf[term] = max(0.0, idf_val)

    def to_dict(self) -> dict:
        """Serialize BM25 state as plain built-ins so any caller can load it."""
        return {
            "k1": self.k1,
            "b": self.b,
            "corpus_size": self.corpus_size,
            "doc_freqs": self.doc_freqs,
            "doc_lens": self.doc_lens,
            "avgdl": self.avgdl,
            "idf": self.idf,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BM25Okapi":
        obj = cls.__new__(cls)
        obj.k1 = data["k1"]
        obj.b = data["b"]
        obj.corpus_size = data["corpus_size"]
        obj.doc_freqs = data["doc_freqs"]
        obj.doc_lens = data["doc_lens"]
        obj.avgdl = data["avgdl"]
        obj.idf = data["idf"]
        return obj

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """Compute BM25 score for each document in the corpus."""
        if not self.corpus_size or not query_tokens:
            return [0.0] * self.corpus_size

        scores = [0.0] * self.corpus_size
        avgdl = self.avgdl or 1.0

        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.doc_freqs):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)
        return scores


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_bm25_for_strategy(
    chunks_dir: Path, output_dir: Path, strategy: str, k1: float = 1.5, b: float = 0.75
) -> dict:
    rows = load_jsonl(chunks_dir / CHUNK_FILES[strategy])
    corpus_tokens = [
        tokenize(
            f"{r.get('section_title') or ''} {r.get('domain') or ''} {r.get('content', '')}"
        )
        for r in rows
    ]
    bm25 = BM25Okapi(corpus_tokens, k1=k1, b=b)

    folder = output_dir / strategy if output_dir.name == "bm25" else output_dir / "bm25" / strategy
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "bm25_index.pkl", "wb") as f:
        pickle.dump(bm25.to_dict(), f)
    with open(folder / "metadata.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "retriever_type": "bm25_okapi",
        "k1": k1,
        "b": b,
        "chunk_strategy": strategy,
        "document_count": len(rows),
        "vocab_size": len(bm25.idf),
        "avgdl": round(bm25.avgdl, 4),
    }
    (folder / "bm25_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Build Okapi BM25 indexes for chunk strategies.")
    ap.add_argument("--chunks-dir", default="retrieval/embedding/chunks")
    ap.add_argument("--output-dir", default="retrieval/bm25")
    ap.add_argument("--k1", type=float, default=1.5)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()

    chunks_dir = Path(args.chunks_dir)
    output_dir = Path(args.output_dir)
    for strategy in CHUNK_FILES:
        manifest = build_bm25_for_strategy(chunks_dir, output_dir, strategy, k1=args.k1, b=args.b)
        print(
            f"bm25/{strategy}: docs={manifest['document_count']}, "
            f"vocab={manifest['vocab_size']}, avgdl={manifest['avgdl']}"
        )


if __name__ == "__main__":
    main()

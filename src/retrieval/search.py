import argparse, json
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer

MODELS = {
    "e5": "intfloat/multilingual-e5-small",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--strategy", choices=["fixed", "heading_aware", "hierarchical"], required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--index-root", default="retrieval/vector_db")
    args = ap.parse_args()

    folder = Path(args.index_root) / args.model / args.strategy
    index = faiss.read_index(str(folder / "index.faiss"))
    with open(folder / "metadata.jsonl", encoding="utf-8") as f:
        metadata = [json.loads(line) for line in f]
    model = SentenceTransformer(MODELS[args.model])
    query = "query: " + args.query if args.model == "e5" else args.query
    qvec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, ids = index.search(qvec, args.top_k)

    for rank, (score, idx) in enumerate(zip(scores[0], ids[0]), 1):
        if idx < 0:
            continue
        row = metadata[idx]
        print(json.dumps({
            "rank": rank, "score": float(score), "chunk_id": row["chunk_id"],
            "document_id": row["document_id"], "document_type": row["document_type"],
            "section_title": row.get("section_title"), "content": row["content"]
        }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

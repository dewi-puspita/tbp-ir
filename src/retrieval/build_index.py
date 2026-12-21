import argparse, json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODELS = {
    "e5": "intfloat/multilingual-e5-small",
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
}
CHUNK_FILES = {
    "fixed": "fixed_chunks.jsonl",
    "heading_aware": "heading_aware_chunks.jsonl",
    "hierarchical": "hierarchical_chunks.jsonl"
}

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--chunks-dir", default="retrieval/embedding/chunks")
    ap.add_argument("--output-dir", default="retrieval/vector_db")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    model_name = MODELS[args.model]
    model = SentenceTransformer(model_name)
    chunks_dir, out_root = Path(args.chunks_dir), Path(args.output_dir) / args.model
    out_root.mkdir(parents=True, exist_ok=True)

    for strategy, filename in CHUNK_FILES.items():
        rows = load_jsonl(chunks_dir / filename)
        # e5 butuh prefix passage:, minilm teks biasa
        texts = [
            ("passage: " + r["content"]) if args.model == "e5" else r["content"]
            for r in rows
        ]
        vectors = model.encode(
            texts, batch_size=args.batch_size, show_progress_bar=True,
            convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity setelah normalisasi l2
        index.add(vectors)

        folder = out_root / strategy
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(folder / "index.faiss"))
        np.save(folder / "embeddings.npy", vectors)
        with open(folder / "metadata.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        manifest = {
            "embedding_model_key": args.model,
            "embedding_model_name": model_name,
            "dimension": int(vectors.shape[1]),
            "normalized": True,
            "similarity": "cosine_similarity_via_inner_product",
            "index_type": "faiss.IndexFlatIP",
            "chunk_strategy": strategy,
            "document_count": len(rows)
        }
        (folder / "index_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{args.model}/{strategy}: {len(rows)} vectors, dim={vectors.shape[1]}")

if __name__ == "__main__":
    main()

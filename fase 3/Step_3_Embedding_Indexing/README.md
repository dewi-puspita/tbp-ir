# Fase 3 — Step 3: Embedding dan Indexing

## Keputusan implementasi
- Embedding utama: `intfloat/multilingual-e5-small`
- Pembanding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Vector index: FAISS `IndexFlatIP`
- Similarity: cosine similarity melalui embedding yang dinormalisasi L2.
- Tiga strategi policy chunking: fixed, heading-aware, hierarchical.
- Setiap review tetap satu unit/chunk karena review relatif pendek.

## Prasyarat
Python 3.10 atau 3.11 direkomendasikan. Jalankan dari folder proyek:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Model akan diunduh dari Hugging Face pada eksekusi pertama. Pastikan koneksi internet tersedia.

## Input
Letakkan file berikut sesuai path yang digunakan:
- `data/retrieval_corpus.jsonl` (sudah disertakan dalam folder proyek)
- `Label_Policy_v1.0.md` di folder induk yang ditunjuk pada config (atau ubah argumen/path).
Corpus JSONL sudah menyimpan teks lengkap Label Policy, sehingga proses chunking membaca policy dari corpus.

## 1. Membuat chunk
```bash
python src/prepare_chunks.py --corpus data/retrieval_corpus.jsonl --output outputs/chunks
```
Tokenizer E5 dipakai untuk menghitung token chunk secara konsisten. Review tidak dipecah; policy diproses dengan tiga strategi.

## 2. Membuat index E5 dan MiniLM
```bash
python src/build_index.py --model e5
python src/build_index.py --model minilm
```
Setiap kombinasi model dan strategi menghasilkan FAISS index, embeddings, metadata, dan manifest.

## 3. Uji pencarian
```bash
python src/search.py --model e5 --strategy heading_aware --query "review yang mengeluhkan aplikasi sering error" --top-k 5
python src/search.py --model minilm --strategy heading_aware --query "review yang mengeluhkan aplikasi sering error" --top-k 5
```

## Catatan metodologi
1. Gunakan `query:` untuk query dan `passage:` untuk dokumen saat memakai E5.
2. Jangan membandingkan skor mentah antar model embedding; koordinat dan skala model berbeda.
3. Bandingkan retrieval menggunakan qrels yang sama pada Step 5, bukan hanya contoh query manual.
4. FAISS index ini adalah dense index. BM25 dan hybrid akan dibangun sebagai eksperimen retrieval terpisah, bukan dianggap sudah tersedia hanya karena FAISS selesai.
5. `IndexFlatIP` melakukan exact search; untuk corpus kecil ini sederhana dan reproducible. Jika corpus berkembang, index ANN dapat dipertimbangkan.
6. Simpan seed, versi library, model ID, dan hash input ketika eksperimen final dijalankan.
7. Strategi hierarchical di sini menyimpan parent path pada metadata dan child passage sebagai unit pencarian. Parent context dapat dipakai saat perakitan konteks.

## Output
```text
outputs/
  chunks/
    fixed_chunks.jsonl
    heading_aware_chunks.jsonl
    hierarchical_chunks.jsonl
  indexes/
    e5/{fixed,heading_aware,hierarchical}/
    minilm/{fixed,heading_aware,hierarchical}/
      index.faiss
      embeddings.npy
      metadata.jsonl
      index_manifest.json
```

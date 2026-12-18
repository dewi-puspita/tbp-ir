# Qrels Annotation Rule — Use Case B (Evidence-Aware Sentiment & Emotion)

Dokumen ini menetapkan aturan penyusunan **Qrels (Relevance Judgment)** untuk mengevaluasi sistem retrieval pada 100 benchmark query di `test.csv` (`test_gold_annotation.json`) terhadap Retrieval Corpus v1.0 (`300 labeled_review` + `Label_Policy_v1.0.md`).

---

## 1. Skema & Versi Qrels
- **Qrels ID:** `QREL_TEST_<query_id>_<chunk_id>`
- **Document / Passage Version:** `v1.0` (sesuai `corpus_version: v1.0-final` dan `Label_Policy_v1.0.md`)
- **Canonical Chunk Space (untuk Ablation A2):** `heading_aware_chunks.jsonl` (`POLICY_HEADING_Sxxx_C000` dan `C_xxxxx_C000`).
- **Section / Document Mapping (untuk Ablation A1):** Setiap baris qrels juga menyimpan `document_id` dan `section_id` sehingga evaluasi `fixed` vs `heading_aware` vs `hierarchical` dapat dibandingkan secara adil pada level dokumen/section.

---

## 2. Skala Level Relevansi (`0`, `1`, `2`)

### A. Untuk Dokumen `label_policy` (`Label_Policy_v1.0.md`)
| Level | Kriteria | Contoh |
| :---: | :--- | :--- |
| **2 (Highly Relevant)** | Section policy yang secara langsung membahas **pasangan label gold `(gold_sentiment, gold_emotion)`** (Section 10.1–10.6) atau **aturan khusus yang memengaruhi keputusan query** (mis. `S015` Mixed Sentiment, `S018` Emosi Implisit, `S025` Explicit/Implicit Evidence, `S026` Evidence Tidak Memadai, `S008` Aturan Konsistensi untuk kasus off-mapping). | Query `Negative + Anger` → `S038 (10.3 Negative – Anger)` |
| **1 (Partially Relevant)** | Section definisi umum Sentiment (`S005`), definisi umum Emotion (`S006`), mapping rules (`S007`), atau pembedaan emosi berdekatan (`S012`). | Query `Negative + Anger` → `S005`, `S006`, `S007` |
| **0 (Not Relevant)** | Section administratif/referensi (`S001–S004`, `S045–S052`) atau contoh pasangan label lain yang bertentangan. | Query `Positive + Happy` → `S038 (Negative – Anger)` |

### B. Untuk Dokumen `labeled_review` (`train.csv`, 300 ulasan)
| Level | Kriteria |
| :---: | :--- |
| **2 (Highly Relevant)** | Review train memiliki **`Sentiment == gold_sentiment` DAN `Emotion == gold_emotion` DAN `domain == query_domain`** (atau memiliki kesamaan konteks keluhan/pujian yang kuat pada pasangan label gold yang sama). |
| **1 (Partially Relevant)** | Review train memiliki **`Sentiment == gold_sentiment` DAN `Emotion == gold_emotion`** pada domain berbeda, **ATAU** memiliki `Sentiment == gold_sentiment` dengan `domain == query_domain` pada emosi berdekatan. |
| **0 (Not Relevant)** | Polaritas sentimen bertentangan atau tidak membantu penentuan label maupun evidence query. |

---

## 3. Aturan `answerable` vs `unanswerable`
Sesuai standar `NLP_IR.pdf` §3, setiap query test diberi status `answerable` (`true` / `false`):
- **`answerable = true`:** Teks ulasan memiliki bukti tekstual yang memadai (`evidence_spans` non-kosong) dan memiliki minimal 1 dokumen relevan (level `>= 1`) pada retrieval corpus.
- **`answerable = false` (`unanswerable`):** Query yang tidak memiliki evidence memadai (`evidence_spans` kosong / `Insufficient`), atau memiliki konflik/ambiguitas ekstrem tanpa dukungan contoh/kebijakan yang cukup (mis. hasil adjudikasi menandai tidak dapat dijawab atau tidak ada dokumen relevan di corpus). Query `unanswerable` tetap dicatat pada `queries_test.jsonl` dengan `unanswerable_reason` dan tidak ikut dihitung dalam metrik ranking query `answerable`, melainkan diuji pada evaluasi abstention.

---

## 4. Prosedur Penyusunan (Pooling + Human Verification)
1. **Pooling:** Untuk setiap dari 100 query test, kumpulkan kandidat dari `dense (e5)`, `bm25`, dan `hybrid` (top-k terpisah untuk `label_policy` dan `labeled_review`), ditambah section `Label_Policy` yang sesuai aturan Bagian 2A.
2. **Drafting:** Hitung `suggested_relevance` awal secara transparan berdasarkan aturan Bagian 2.
3. **Human Verification:** Tim memeriksa `qrels_review_sheet.csv` (terutama kolom `human_relevance` dan `answerable`), lalu menjalankan mode `--finalize` untuk membekukan `qrels_test.jsonl`, `qrels_test.tsv`, dan `qrels_manifest.json` (SHA-256).

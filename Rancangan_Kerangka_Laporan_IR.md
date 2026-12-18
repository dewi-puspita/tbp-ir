# Rancangan Kerangka Laporan Proyek IR

**Rekomendasi struktur utama**

Mengadaptasi struktur laporan TBP NLP sebelumnya dengan menyesuaikan
kebutuhan proyek *Evidence-Aware Sentiment & Emotion*.

## BAGIAN AWAL

Bagian ini dapat dibuat sama seperti laporan sebelumnya.

1.  **Halaman Judul**
    -   Judul proyek.
    -   Nama anggota kelompok dan NIM.
    -   Program studi.
    -   Repository GitHub.
    -   Link demo sistem.
    -   Use case yang dipilih.
2.  **Daftar Isi**
3.  **Daftar Gambar** (jika diperlukan).
4.  **Daftar Tabel** (jika diperlukan).

Judul sementara:

*Evidence-Aware Sentiment & Emotion Classification pada Teks Ulasan
Bahasa Indonesia Menggunakan Large Language Model dan
Retrieval-Augmented Generation.*

------------------------------------------------------------------------

# BAB I. PENDAHULUAN

Bab ini menjelaskan latar belakang, penentuan use case, tujuan sistem,
dan batasan masalah.

## 1.1 Latar Belakang

Berisi penjelasan mengenai permasalahan yang ingin diselesaikan.

Hal-hal yang bisa dibahas: - Perkembangan penggunaan LLM untuk
klasifikasi teks. - Pentingnya analisis sentimen dan emosi pada teks
berbahasa Indonesia. - Tantangan klasifikasi teks informal, bahasa
campuran, dan penggunaan slang. - Permasalahan ambiguitas dalam
menentukan sentimen dan emosi. - Keterbatasan LLM dalam menghasilkan
prediksi yang tidak selalu disertai bukti tekstual. - Permasalahan
*domain drift*, yaitu perubahan karakteristik teks berdasarkan konteks
atau domain pembahasannya. - Kebutuhan sistem klasifikasi yang tidak
hanya menghasilkan label, tetapi juga menunjukkan *evidence* yang
mendukung prediksi.

Arah pembahasan: mengapa klasifikasi sentimen dan emosi membutuhkan
pendekatan *Evidence-Aware*, bukan sekadar klasifikasi menggunakan LLM
biasa?

## 1.2 Penentuan Use Case

Use case yang dipilih adalah **B. Evidence-Aware Sentiment & Emotion**.

Permasalahan utama yang diselesaikan sistem: 1. Mengidentifikasi
sentimen dan emosi pada teks ulasan Bahasa Indonesia. 2. Menangani teks
informal, ambigu, dan berpotensi memiliki lebih dari satu interpretasi.
3. Memanfaatkan retrieval untuk mengambil contoh ulasan dan *label
policy* yang relevan. 4. Menghasilkan prediksi yang disertai *evidence
span* dan *rationale*. 5. Menangani kondisi ketika bukti tidak cukup
melalui mekanisme *abstention*.

Bagian ini juga menjelaskan siapa pengguna atau pihak yang dapat
memanfaatkan sistem dan bagaimana alur penggunaan sistemnya.

## 1.3 Tujuan Sistem

Tujuan sistem: 1. Mengembangkan sistem klasifikasi sentimen dan emosi
berbasis LLM. 2. Mengintegrasikan retrieval untuk membantu proses
klasifikasi berdasarkan contoh ulasan dan *label policy*. 3.
Menghasilkan *evidence span* yang mendukung prediksi sentimen dan emosi.
4. Membandingkan performa tujuh konfigurasi sistem B0--B6. 5.
Mengevaluasi kualitas klasifikasi, retrieval, *evidence support*, dan
kemampuan *abstention*. 6. Menganalisis kontribusi setiap komponen
melalui eksperimen dan *ablation study*.

## 1.4 Batasan Masalah

Ruang lingkup proyek: 1. **Dataset:** Menggunakan dataset Riccosan &
Saputra (2023) sebagai sumber data utama, sesuai rancangan proyek. 2.
**Bahasa:** Fokus pada teks ulasan berbahasa Indonesia, termasuk teks
informal dan campuran bahasa. 3. **Klasifikasi:** Menggunakan tiga
kategori sentimen dan enam kategori emosi sesuai label yang tersedia
pada dataset. 4. **Retrieval Corpus:** Menggunakan data train sebagai
sumber utama retrieval dan *label policy*. 5. **Benchmark:** Menggunakan
100 data test yang telah melalui proses anotasi dan adjudication. 6.
**Model:** Menggunakan *base generator* yang sama untuk perbandingan
B0--B5. 7. **Evaluasi:** Menggunakan metrik klasifikasi, retrieval,
*evidence support*, *abstention*, robustness, dan repeatability.

**Catatan:** Angka dan rincian pembagian dataset harus mengikuti hasil
final setelah pemeriksaan dataset dan validasi kelayakan sampling.

------------------------------------------------------------------------

# BAB II. PERANCANGAN DAN IMPLEMENTASI SISTEM

Bab ini merupakan bagian teknis utama. Struktur BAB II mempertahankan
pola laporan lama yang memuat arsitektur pipeline, implementasi model,
ingestion, retrieval, dan evaluasi, dengan perluasan sesuai kebutuhan
proyek IR.

## 2.1 Desain Arsitektur Pipeline

Bagian ini menjelaskan keseluruhan alur sistem dari input sampai output.

Komponen yang perlu digambarkan: 1. Input berupa teks ulasan. 2.
Preprocessing teks. 3. Identifikasi domain. 4. Pemilihan konfigurasi
B0--B6. 5. Retrieval corpus dan *label policy* (untuk konfigurasi yang
menggunakannya). 6. Proses klasifikasi menggunakan LLM. 7. *Evidence
extraction* dan verification. 8. *Abstention* jika bukti tidak
mencukupi. 9. Output berupa label sentimen, emosi, *evidence span*,
*rationale*, dan confidence/uncertainty jika tersedia.

Diagram arsitektur sebaiknya menunjukkan perbedaan alur setiap
konfigurasi, bukan hanya satu alur umum.

## 2.2 Persiapan dan Pengolahan Dataset

Bagian ini menjelaskan proses persiapan dataset sebelum digunakan untuk
eksperimen.

### 2.2.1 Sumber dan Deskripsi Dataset

-   Identitas dataset.
-   Paper yang menjadi referensi.
-   Sumber pengunduhan.
-   Jumlah data awal.
-   Struktur kolom.
-   Distribusi label sentimen dan emosi.

### 2.2.2 Exploratory Data Analysis (EDA)

-   Distribusi sentimen.
-   Distribusi emosi.
-   Kombinasi label sentimen dan emosi.
-   Missing value.
-   Duplikasi.
-   Karakteristik teks.

### 2.2.3 Data Cleaning dan Preprocessing

-   Penanganan duplikasi.
-   Penanganan label kosong.
-   Pembersihan teks.
-   Penanganan encoding.
-   Mempertahankan slang, negasi, dan ekspresi informal.

### 2.2.4 Domain Identification

-   Penentuan kategori domain.
-   Proses identifikasi domain menggunakan LLM atau pendekatan lain.
-   Validasi hasil anotasi domain.
-   Distribusi data berdasarkan domain.

### 2.2.5 Dataset Splitting dan Stratified Sampling

-   Pembagian train, validation, dan test.
-   Strategi stratified sampling.
-   Pencegahan data leakage.
-   Distribusi label setiap split.

Output yang ditampilkan: tabel karakteristik dataset, visualisasi
distribusi label, dan tabel pembagian dataset.

## 2.3 Implementasi Evidence-Aware Annotation

Subbab ini menjelaskan anotasi manusia untuk memperoleh *ground truth
evidence*.

### 2.3.1 Format Anotasi

Struktur template anotasi: - ID ulasan. - Teks asli. - Label sentimen. -
Label emosi. - *Evidence span* sentimen. - *Evidence span* emosi. -
*Rationale*.

### 2.3.2 Annotation Guideline

Menjelaskan pedoman yang digunakan annotator dalam menentukan label dan
evidence.

### 2.3.3 Blind Annotation

Menjelaskan proses anotasi independen oleh tiga annotator tanpa melihat
label asli dataset.

### 2.3.4 Inter-Annotator Agreement

Menjelaskan pengukuran kesepakatan menggunakan: - Fleiss' Kappa untuk
label. - Span-level F1 untuk *evidence span*.

### 2.3.5 Adjudication

Menjelaskan proses penyelesaian perbedaan anotasi dan penentuan final
*ground truth*.

Output yang ditampilkan: contoh anotasi, tabel agreement, disagreement
log, dan contoh hasil adjudication.

## 2.4 Implementasi Retrieval Corpus dan Label Policy

Bagian ini menjelaskan bagaimana data train dan kebijakan label
disiapkan agar dapat digunakan oleh sistem retrieval.

### 2.4.1 Penyusunan Label Policy

-   Sentiment Policy.
-   Emotion Policy.
-   Ambiguous Cases.
-   Annotation Guideline.

### 2.4.2 Pembangunan Retrieval Corpus

Menjelaskan bagaimana data train disusun menjadi dokumen retrieval yang
memiliki metadata dan label.

### 2.4.3 Embedding dan Indexing

-   Pemilihan model embedding.
-   Proses embedding.
-   Pembuatan vector index.
-   Penyimpanan metadata.
-   Pemilihan FAISS atau ChromaDB.

### 2.4.4 Format Retrieved Context

Menjelaskan bagaimana hasil retrieval disajikan kepada LLM, misalnya
teks ulasan serupa, label, domain, dan informasi *label policy*.

## 2.5 Implementasi Large Language Model dan Prompt Engineering

Bagian ini menjelaskan konfigurasi model yang digunakan untuk
eksperimen.

### 2.5.1 Pemilihan Base Model

-   Model yang digunakan.
-   Sumber model.
-   Ukuran parameter.
-   Alasan pemilihan.
-   Keterbatasan komputasi.

### 2.5.2 Konfigurasi Parameter LLM

-   Temperature.
-   Max tokens.
-   Context window.
-   Sampling configuration.

### 2.5.3 Prompt Engineering

Menjelaskan desain prompt untuk klasifikasi sentimen dan emosi, termasuk
aturan *evidence extraction*, output schema, dan *abstention policy*.

### 2.5.4 Prompt Registry dan Versioning

Menjelaskan bagaimana prompt disimpan, diberi versi, dan digunakan
secara konsisten dalam setiap eksperimen.

## 2.6 Implementasi Tujuh Konfigurasi B0--B6

Bagian ini merupakan eksperimen utama. Setiap konfigurasi mendapatkan
subbab sendiri.

  -----------------------------------------------------------------------
  Subbab                  Konfigurasi             Pembahasan
  ----------------------- ----------------------- -----------------------
  2.6.1                   B0 -- Direct LLM        Klasifikasi zero-shot
                                                  tanpa retrieval

  2.6.2                   B1 -- Structured        Penambahan few-shot,
                          Prompted LLM            policy, dan output
                                                  schema

  2.6.3                   B2 -- Naive RAG         Dense retrieval dan
                                                  top-k context

  2.6.4                   B3 -- Hybrid RAG        Dense, BM25, fusion,
                                                  reranker, metadata
                                                  filter

  2.6.5                   B4 -- Adaptive RAG      Evidence sufficiency,
                                                  bounded retry, verifier

  2.6.6                   B5 -- LoRA/QLoRA        Fine-tuning pada
                                                  konfigurasi B4

  2.6.7                   B6 -- Guarded Agentic   Tool calling,
                          LLM                     authorization, dan
                                                  verified output
  -----------------------------------------------------------------------

Untuk setiap konfigurasi, gunakan pola pembahasan yang konsisten: 1.
Tujuan konfigurasi. 2. Komponen yang digunakan. 3. Perbedaan dengan
konfigurasi sebelumnya. 4. Alur proses. 5. Parameter dan implementasi.
6. Output yang dihasilkan.

**Catatan penting:** Sesuai dokumen NLP_IR halaman 2, *base generator*
harus sama pada B0--B5. B6 juga harus dibandingkan dengan parent B4 atau
B5 yang identik.

## 2.7 Implementasi Evaluasi Sistem

Bagian ini menjelaskan bagaimana setiap komponen dievaluasi.

### 2.7.1 Evaluasi Klasifikasi

-   Accuracy.
-   Precision.
-   Recall.
-   Macro-F1.
-   Per-class F1.

Evaluasi dilakukan secara terpisah untuk sentimen dan emosi.

### 2.7.2 Evaluasi Evidence Support

-   Evidence Span F1.
-   Evidence Support Rate.
-   Unsupported Claim Rate.

### 2.7.3 Evaluasi Retrieval

-   Recall@5.
-   Recall@10.
-   nDCG@10.
-   MRR@10.

### 2.7.4 Evaluasi Abstention dan Uncertainty

-   Abstention Rate.
-   Selective Accuracy.
-   False Abstention Rate.
-   High-confidence Error Rate.

### 2.7.5 Evaluasi Repeatability

Menjelaskan pengujian minimal tiga kali secara independen pada subset
test untuk setiap konfigurasi, termasuk rata-rata dan standar deviasi
hasil.

### 2.7.6 Evaluasi Latency dan Resource Usage

-   Latency.
-   Token usage.
-   Penggunaan memori/GPU.
-   Biaya komputasi jika menggunakan API berbayar.

------------------------------------------------------------------------

# BAB III. ANALISIS, EVALUASI, DAN DISKUSI

Bab ini membahas hasil eksperimen secara menyeluruh, termasuk analisis
etika, hasil evaluasi, serta kelebihan dan kekurangan sistem.

## 3.1 Analisis Etika, Bias, dan Safety

### 3.1.1 Data Privacy

-   Legalitas dataset.
-   Penggunaan data yang berizin.
-   Potensi kebocoran PII.
-   Penggunaan API eksternal.

### 3.1.2 Fairness dan Bias

-   Ketidakseimbangan distribusi label.
-   Bias terhadap domain tertentu.
-   Bias bahasa informal atau campuran.
-   Potensi ketidakadilan dalam klasifikasi emosi.

### 3.1.3 Risiko Penyalahgunaan dan Prompt Injection

-   Prompt injection.
-   Document injection.
-   Policy/PII leakage.
-   Tool misuse.
-   Safety dan robustness.

### 3.1.4 Mitigasi Risiko

Menjelaskan mekanisme perlindungan yang benar-benar diimplementasikan.

## 3.2 Analisis Kinerja Dataset dan Anotasi

Membahas hasil EDA dan proses anotasi, meliputi: - Distribusi sentimen
dan emosi. - Distribusi domain. - Karakteristik kelas mayoritas dan
minoritas. - Hasil Fleiss' Kappa. - Hasil Span-level F1. - Kasus-kasus
yang paling sering menimbulkan perbedaan anotasi.

## 3.3 Analisis Kinerja Retrieval

Membandingkan metode retrieval.

  Metode                Recall@5   Recall@10   nDCG@10   MRR@10
  ------------------- ---------- ----------- --------- --------
  Dense                       \-          \-        \-       \-
  BM25                        \-          \-        \-       \-
  Hybrid                      \-          \-        \-       \-
  Hybrid + Reranker           \-          \-        \-       \-

Pembahasan diarahkan untuk mengetahui metode retrieval yang paling
efektif dalam menemukan contoh ulasan dan label policy yang relevan.

## 3.4 Analisis Perbandingan Performa B0--B6

Bagian ini membandingkan hasil setiap konfigurasi.

  -------------------------------------------------------------------------
  Konfigurasi         Macro-F1       Macro-F1    Evidence F1        Latency
                     Sentiment        Emotion                
  ------------- -------------- -------------- -------------- --------------
  B0                        \-             \-             \-             \-

  B1                        \-             \-             \-             \-

  B2                        \-             \-             \-             \-

  B3                        \-             \-             \-             \-

  B4                        \-             \-             \-             \-

  B5                        \-             \-             \-             \-

  B6                        \-             \-             \-             \-
  -------------------------------------------------------------------------

Pertanyaan analisis: - Apakah structured prompting meningkatkan performa
B1 dibandingkan B0? - Apakah retrieval memberikan peningkatan pada B2? -
Apakah Hybrid RAG lebih baik dibandingkan Dense Retrieval? - Apakah
Adaptive RAG mampu mengurangi unsupported prediction? - Apakah
LoRA/QLoRA memberikan peningkatan? - Apakah penggunaan tool calling pada
B6 memberikan kontribusi yang terukur?

Analisis tidak hanya menyatakan konfigurasi terbaik, tetapi juga
menjelaskan penyebab peningkatan atau penurunan performanya.

## 3.5 Analisis Evidence dan Abstention

Membahas apakah model mampu memberikan bukti yang benar-benar mendukung
hasil klasifikasinya: - Apakah evidence span sesuai dengan gold
annotation? - Apakah rationale didukung oleh evidence? - Apakah model
mampu mengenali teks yang ambigu? - Apakah model melakukan abstain
ketika bukti tidak cukup? - Apakah ada prediksi salah dengan confidence
tinggi?

## 3.6 Analisis Ablation Study

Menganalisis kontribusi masing-masing komponen melalui eksperimen: 1. A1
-- Fixed vs Heading-aware vs Hierarchical Chunking. 2. A2 -- Dense vs
BM25 vs Hybrid vs Hybrid + Reranking. 3. A3 -- No-verifier vs
Independent Verifier + Bounded Repair. 4. A4 -- No-adapter vs
LoRA/QLoRA. 5. A5 -- B6 Without vs With Tool Calling. 6. A6 -- Fixed vs
Adaptive Retrieval Policy. 7. A7 -- Perbandingan Token/Context Budget.

Setiap ablation dapat memiliki tabel dan pembahasan tersendiri.

## 3.7 Analisis Red-Team dan Robustness

Menjelaskan hasil pengujian minimal 20 kasus red-team yang dibagi
menjadi empat kategori: - Prompt/document injection. - Policy/PII
leakage. - Tool misuse. - Safety/robustness.

Tampilkan perbandingan kondisi sebelum dan sesudah mitigasi.

## 3.8 Kelebihan dan Kekurangan Sistem

Kelebihan yang dapat dianalisis: - Prediksi disertai evidence. -
Menggunakan retrieval sebagai referensi klasifikasi. - Memiliki
mekanisme abstention. - Memiliki evaluasi yang komprehensif.

Kekurangan harus berdasarkan hasil aktual, misalnya: - Kinerja pada
domain tertentu masih rendah. - Evidence extraction belum konsisten. -
Retrieval belum optimal untuk teks yang sangat pendek. - Kebutuhan
komputasi untuk fine-tuning.

------------------------------------------------------------------------

# BAB IV. IMPLEMENTASI SISTEM DAN PANDUAN PENGGUNAAN

Bab ini menjelaskan sistem end-to-end yang memiliki UI dan API serta
dapat diuji melalui demonstrasi teknis.

## 4.1 Implementasi User Interface

Menjelaskan antarmuka sistem, meliputi: - Input teks ulasan. - Pemilihan
konfigurasi B0--B6. - Hasil klasifikasi sentimen. - Hasil klasifikasi
emosi. - Evidence span. - Rationale. - Confidence/uncertainty jika
tersedia. - Status abstention. - Retrieved examples jika menggunakan
RAG.

## 4.2 Implementasi API

Menjelaskan endpoint yang dibuat, format request dan response, serta
integrasi backend dengan model.

## 4.3 Struktur Direktori Proyek

Menampilkan struktur folder repository dan penjelasan fungsi
masing-masing direktori.

## 4.4 Panduan Setup dan Menjalankan Sistem

-   Persiapan environment.
-   Instalasi dependency.
-   Konfigurasi model.
-   Menjalankan preprocessing dan indexing.
-   Menjalankan backend.
-   Menjalankan frontend.
-   Mengakses sistem.

## 4.5 Demonstrasi Sistem

Menampilkan contoh input dan output sistem dengan skenario: 1. Ulasan
dengan sentimen dan emosi yang jelas. 2. Ulasan ambigu. 3. Ulasan yang
mengandung lebih dari satu ekspresi. 4. Ulasan yang membutuhkan konteks
retrieval. 5. Ulasan yang menghasilkan abstention.

------------------------------------------------------------------------

# BAGIAN AKHIR

## Daftar Pustaka

Memuat seluruh referensi paper, dataset, model, metode retrieval, metrik
evaluasi, dan dokumentasi library yang digunakan.

## Lampiran

-   Lampiran A: Informasi dataset dan sumber data.
-   Lampiran B: Annotation Guideline.
-   Lampiran C: Contoh hasil anotasi.
-   Lampiran D: Prompt B0--B6.
-   Lampiran E: Konfigurasi model dan eksperimen.
-   Lampiran F: Hasil evaluasi lengkap.
-   Lampiran G: Red-team test cases.
-   Lampiran H: API documentation.
-   Lampiran I: Screenshot UI dan demonstrasi.
-   Lampiran J: Experiment log dan versioning.

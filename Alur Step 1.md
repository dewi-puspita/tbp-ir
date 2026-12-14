# Alur Fase 1 — Persiapan, Cleaning, Anotasi Domain, dan Pembagian Dataset

Dokumen ini merangkum seluruh pekerjaan yang telah diselesaikan pada **Fase 1 (Step 1 s.d. Step 6)** beserta penjelasan rinci mengenai setiap skrip Python, file output, serta kegunaan dataset yang dihasilkan (khususnya yang berada di `dataset/processed/` dan `dataset/`).

---

## Ringkasan Alur Pipeline Fase 1

```text
dataset/raw/Multilabel Sentiment and Emotion Dataset from Indonesian Mobile Application Review.csv (21.696 baris)
   │
   ├──► [Step 2] src/data/inspect_dataset.py
   │       └──► output/initial_data_inspection_report.json
   │
   ├──► [Step 3] src/data/clean_dataset.py
   │       ├──► dataset/processed/cleaned_dataset.csv (21.514 baris)
   │       └──► output/cleaning_log.json
   │
   ├──► [Step 4] src/data/annotate_domains.py
   │       ├──► output/domain_discovery_report.json
   │       ├──► dataset/processed/annotated_dataset.csv (21.514 baris + kolom domain)
   │       ├──► output/domain_distribution_report.json
   │       └──► output/domain_validation_sample.csv (100 sampel validasi manual)
   │
   └──► [Step 5 & 6] src/data/split_dataset.py
           ├──► dataset/train.csv (300 baris)
           ├──► dataset/validation.csv (60 baris)
           ├──► dataset/test.csv (100 baris - locked)
           ├──► output/sampling_report.csv
           └──► output/split_manifest.json
```

---

## 1. Penjelasan Detail Kode per Step

### Step 1 — Pengambilan & Penyimpanan Raw Dataset (Manual)
* **Tindakan:** Memindahkan dataset asli Riccosan & Saputra (2023) ke folder `dataset/raw/` dengan nama file:
  `dataset/raw/Multilabel Sentiment and Emotion Dataset from Indonesian Mobile Application Review.csv`
* **Tujuan:** Menjaga data mentah tetap utuh (*immutable*) sebagai acuan pembanding agar setiap proses *cleaning* dan transformasi bersifat *reproducible*.

---

### Step 2 — Pemeriksaan Struktur Dataset (`src/data/inspect_dataset.py`)
* **Library yang dipakai:** `pandas`, `json`, `pathlib`.
* **Cara menjalankan:**
  ```powershell
  python src/data/inspect_dataset.py
  ```
* **Apa yang dilakukan skrip:**
  1. Membaca CSV mentah dengan pemisah titik koma (`sep=";"`, `encoding="utf-8"`).
  2. Memisahkan kolom utama (`content`, `Sentiment`, `Emotion`) dari 9 kolom ekstra `Unnamed: 3` s.d. `Unnamed: 11` yang muncul akibat *trailing semicolon*, serta menghitung apakah ada sel `Unnamed` yang berisi nilai.
  3. Memeriksa tipe data (`dtypes`) dan jumlah *missing values* di setiap kolom.
  4. Menghitung duplikasi baris identik (*exact duplicates*) dan duplikasi hanya pada kolom `content`.
  5. Memeriksa kualitas teks: teks kosong/*whitespace*, keberadaan karakter rusak `\ufffd`, serta statistik panjang karakter dan jumlah kata (`min`, `median`, `mean`, `max`).
  6. Memeriksa distribusi `Sentiment`, `Emotion`, anomali spasi/kapitalisasi label, serta 6 kombinasi pasangan `Sentiment × Emotion`.
* **Temuan utama yang berhasil diidentifikasi:**
  * Dimensi mentah: **21.696 baris × 12 kolom**.
  * Terdapat 32 baris dengan label `<MISSING>`, 5 baris yang memiliki nilai pada `Unnamed: 3..11`, inkonsistensi penulisan label (`'Negative '` 71, `'negative'` 6, `' Positive'` 1), serta duplikat (*exact* maupun konflik label).

---

### Step 3 — Data Cleaning (`src/data/clean_dataset.py`)
* **Library yang dipakai:** `pandas`, `argparse`, `json`, `pathlib`.
* **Cara menjalankan:**
  * Mode dry-run / inspeksi kandidat tanpa menulis dataset bersih:
    ```powershell
    python src/data/clean_dataset.py --inspect-only
    ```
  * Mode eksekusi cleaning final:
    ```powershell
    python src/data/clean_dataset.py
    ```
* **Apa yang dilakukan skrip (5 tahap berurutan):**
  1. **Perbaikan Pergeseran Kolom (`_repair_shifted_columns`):**
     * Memeriksa baris yang memiliki nilai di `Unnamed: 3..11` atau label kosong.
     * Menggabungkan sel non-null lalu memecah dari kanan menggunakan `rsplit("\t", 2)` (karena ditemukan label menempel dengan pemisah tab `\t`), atau mengambil 2 kolom akhir jika membentuk pasangan `(Sentiment, Emotion)` yang valid.
     * **Hasil:** Semua **5/5** baris dengan kolom `Unnamed` berhasil dipulihkan.
  2. **Penghapusan Data Hilang & Teks Kosong:**
     * Menghapus **27 baris** yang label `Sentiment` atau `Emotion`-nya memang benar-benar kosong (`NaN`), serta menghapus spasi berlebih di awal/akhir `content` (`.str.strip()`).
  3. **Normalisasi & Validasi Label:**
     * Menyeragamkan `Sentiment` dan `Emotion` dengan `.str.strip().str.title()` sehingga hanya ada 3 kelas Sentimen (`Negative`, `Neutral`, `Positive`) dan 6 kelas Emosi (`Neutral`, `Happy`, `Sad`, `Anger`, `Fear`, `Love`).
  4. **Penanganan Duplikat & Konflik Label:**
     * Menghapus *exact duplicates* pada `(content, Sentiment, Emotion)` (`keep="first"`).
     * Untuk 11 grup duplikat `content` yang memiliki label berbeda (*label conflict*), diterapkan kamus resolusi manual `CONFLICT_RESOLUTION_MAP`: **9 grup** dipertahankan dengan 1 label paling tepat (mis. `"nguras paketan"` → `Negative/Anger`, `"saya suka"` → `Positive/Love`, `"Bagus tapi kurang lengkap"` → `Neutral/Neutral`), sedangkan **2 grup** (*"Semoga dapat jodoh"* dan *"Omagon"*) dihapus.
  5. **Penyaringan Anomali Panjang/Kualitas Teks:**
     * Menyaring teks dengan panjang `< 3` karakter (`MIN_CHAR_LENGTH = 3`) atau tidak memiliki karakter alfanumerik Unicode (`_has_alphanumeric` berbasis `ch.isalnum()`), serta membuang noise simbol murni pada `NOISE_TEXT_EXACT = {"ᥬ᭄ ᥬ᭄"}`.
     * Mengecualikan singkatan singkat bermakna pada `VALID_SHORT_TOKENS = {"gg", "ew", "ok", "0k"}` dan tetap mempertahankan kata negasi, slang, tanda baca, serta *kaomoji* sesuai aturan Fase 1.
  6. **Pemberian ID Unik:**
     * Menambahkan kolom `content_id` berformat `C_00001` s.d. `C_21514` sebagai kunci utama lintas fase.
* **Ringkasan hasil:** 21.696 baris awal → **21.514 baris bersih** (182 baris dihapus).

---

### Step 4 — Domain Discovery & Hybrid Domain Annotation (`src/data/annotate_domains.py`)
* **Konteks dari Paper Asli:** Berdasarkan paper *Riccosan & Saputra (2023)*, data diambil dari 10 aplikasi mobile Indonesia di Google PlayStore, namun nama dan ID aplikasi sengaja dianonimkan oleh penulis. Oleh karena itu, identifikasi domain diturunkan langsung dari teks ulasan.
* **Library yang dipakai:** `pandas`, `numpy`, `scikit-learn` (`TfidfVectorizer`, `MiniBatchKMeans`, `cosine_similarity`), `re`, `collections.Counter`, `argparse`, `json`, `pathlib`.
* **Cara menjalankan:**
  * Menjalankan discovery (4A) + anotasi hybrid (4B) sekaligus:
    ```powershell
    python src/data/annotate_domains.py
    ```
  * Menjalankan tahap discovery (4A) saja:
    ```powershell
    python src/data/annotate_domains.py --discover-only
    ```
* **Apa yang dilakukan skrip:**
  1. **Tahap 4A — Topic & Keyword Discovery (`discover_domains`):**
     * Menghitung frekuensi 50 *unigram* dan 40 *bigram* teratas setelah menyaring *stopword* umum ulasan aplikasi (`GENERIC_STOPWORDS`).
     * Melakukan klastering TF-IDF + `MiniBatchKMeans` (12 klaster) untuk melihat topik nyata yang muncul di dataset: **Game** (mis. `game`, `bus`, `simulator`, `map`, `mabar`), **Finance** (mis. `transfer`, `oy`, `uang`, `bank`, `pulsa`), **News** (mis. `berita`, `hoax`, `pemerintah`), **Education** (mis. `kbbi`, `kamus`, `kata`, `buku`, `pelajar`), dan ulasan **General**.
  2. **Tahap 4B — Hybrid Domain Annotation (`annotate_domains`):**
     * **Layer 1 (Keyword/Regex Matching):** Mencocokkan kata kunci spesifik per domain dengan batas kata (`(?<!\w)...(?!\w)`), menghasilkan **8.941 baris**.
     * **Layer 2 (TF-IDF Centroid Similarity):** Untuk ulasan $\ge 8$ kata yang belum tertangkap Layer 1, dihitung *cosine similarity* terhadap vektor centroid tiap domain hasil Layer 1 (ambang batas `sim_threshold=0.28`, `sim_margin=0.05`), menghasilkan **26 baris**.
     * **Layer 3 (General Fallback):** Ulasan generik atau terlalu pendek tanpa petunjuk domain masuk ke `General` (**12.547 baris**).
     * **Pembuatan Sampel Validasi Manusia:** Mengambil 100 sampel acak terstratifikasi (20 per domain) ke `output/domain_validation_sample.csv` (dilengkapi proteksi agar tidak menimpa file jika `human_domain` sudah diisi).
* **Distribusi Domain Final (21.514 baris):**
  * `General`: **12.547** (58,32%)
  * `Game`: **4.385** (20,38%)
  * `Finance`: **2.461** (11,44%)
  * `News`: **1.430** (6,65%)
  * `Education`: **691** (3,21%)
* **Hasil Validasi Manusia:** Dari 100 sampel di `output/domain_validation_sample.csv`, setelah koreksi keyword `"buku"` dan konfirmasi label `C_01345` sebagai `News`, seluruh **100/100** sampel validasi sesuai dengan ekspektasi.

---

### Step 5 & 6 — Pembagian Dataset (460 Data) & Stratified Sampling (`src/data/split_dataset.py`)
* **Library yang dipakai:** `pandas`, `numpy`, `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`), `hashlib`, `re`, `json`, `pathlib`.
* **Cara menjalankan:**
  ```powershell
  python src/data/split_dataset.py
  ```
* **Apa yang dilakukan skrip:**
  1. Membaca `dataset/processed/annotated_dataset.csv` lalu melakukan deduplikasi teks ternormalisasi (`_normalize_text`) pada pool kandidat agar tidak ada teks kembar/mirip yang masuk ke split berbeda.
  2. Membentuk strata berdasarkan 3 dimensi sekaligus: **`(Sentiment, Emotion, domain)`** (total 30 sel strata).
  3. Mengalokasikan kuota secara proporsional menggunakan **Largest Remainder Method (Hamilton apportionment)** dengan jaminan setiap pasangan `(Sentiment, Emotion)` tetap terwakili di semua split (`_ensure_min_pair_coverage`), dengan ukuran:
     * `test.csv`: **100** baris (*locked*)
     * `validation.csv`: **60** baris
     * `train.csv`: **300** baris
  4. Memeriksa kebocoran lintas split (`_find_cross_split_near_dups`) menggunakan pencocokan teks ternormalisasi dan kemiripan TF-IDF cosine $\ge 0.90$ (mengganti baris bila ditemukan). Hasil verifikasi akhir: **0 near-duplicate lintas split**.
  5. Menghitung checksum **SHA-256** untuk seluruh file split dan file sumber lalu menyimpannya ke `output/split_manifest.json`.

---

## 2. Daftar & Fungsi Setiap File Output

### A. File di Folder `output/`
| Nama File | Dihasilkan Oleh | Fungsi & Kegunaan |
| :--- | :--- | :--- |
| `output/initial_data_inspection_report.json` | `inspect_dataset.py` (Step 2) | Dokumentasi kondisi awal dataset mentah (dimensi, *missing values*, duplikasi, anomali label, panjang teks, dan distribusi 6 pasangan label). |
| `output/cleaning_log.json` | `clean_dataset.py` (Step 3) | Log audit lengkap proses pembersihan data: jumlah baris yang diperbaiki (`\t`), baris yang dihapus di tiap tahap, detail resolusi konflik duplikat, dan distribusi label final. |
| `output/domain_discovery_report.json` | `annotate_domains.py` (Step 4A) | Bukti eksplorasi topik (Top 50 unigram, Top 40 bigram, dan 12 klaster TF-IDF) yang menjadi dasar penentuan 5 kategori domain. |
| `output/domain_validation_sample.csv` | `annotate_domains.py` (Step 4B) | Lembar audit validasi manusia berisi 100 sampel (20 per domain) lengkap dengan kolom `human_domain` untuk membuktikan akurasi pelabelan domain otomatis. |
| `output/domain_distribution_report.json` | `annotate_domains.py` (Step 4B) | Ringkasan distribusi 5 domain pada 21.514 baris, proporsi metode anotasi (`keyword`, `tfidf_centroid`, `general_fallback`), serta tabulasi silang `domain × Sentiment` dan `domain × Emotion`. |
| `output/sampling_report.csv` | `split_dataset.py` (Step 5 & 6) | Tabel perbandingan jumlah dan persentase di tiap strata `(Sentiment, Emotion, domain)` antara dataset penuh (21.514), sampel total (460), `train` (300), `validation` (60), dan `test` (100). |
| `output/split_manifest.json` | `split_dataset.py` (Step 5 & 6) | Manifest reproduksibilitas (`random_state=42`), hasil cek *cross-split near-duplicate* (`0`), dan hash **SHA-256** untuk menjamin integritas *locked test set* sesuai standar riset `NLP_IR.pdf`. |

### B. File di Folder `dataset/` (Hasil Split Utama)
| Nama File | Ukuran | Fungsi & Kegunaan |
| :--- | :--- | :--- |
| `dataset/train.csv` | 300 baris | Sumber utama **Retrieval Corpus** (Fase 3), sumber **few-shot examples** pada B1, serta data pelatihan **LoRA/QLoRA** pada B5. |
| `dataset/validation.csv` | 60 baris | Digunakan untuk *tuning* prompt, pemilihan nilai *top-k*, pemilihan konfigurasi B0–B6 terbaik, dan eksperimen **ablation study** (A1–A7). |
| `dataset/test.csv` | 100 baris | **Benchmark evaluasi akhir (*locked*)** yang akan dianotasi secara *blind* oleh 3 annotator pada Fase 2 dan dilarang keras dipakai saat pengembangan/tuning. |

---

## 3. Kegunaan Dataset di Folder `dataset/processed/`

Di dalam folder `dataset/processed/`, terdapat dua file dataset utama hasil pemrosesan penuh (**21.514 baris**):

1. **`dataset/processed/cleaned_dataset.csv`**
   * **Kolom:** `content_id, content, Sentiment, Emotion`
   * **Kegunaan:**
     * Sebagai **dataset bersih kanonik** (tanpa kolom `Unnamed`, tanpa label kosong, tanpa duplikat konflik, dan sudah punya `content_id` stabil).
     * Menjadi input utama bagi skrip anotasi domain (`annotate_domains.py`).
     * Disimpan sebagai artefak pembanding jika sewaktu-waktu ingin mengubah aturan taksonomi domain tanpa harus mengulang proses *cleaning* dari awal.

2. **`dataset/processed/annotated_dataset.csv`**
   * **Kolom:** `content_id, content, Sentiment, Emotion, domain, domain_method, domain_confidence`
   * **Kegunaan:**
     * Menjadi **sumber utama stratified sampling** (`split_dataset.py`) untuk menghasilkan `train.csv` (300), `validation.csv` (60), dan `test.csv` (100).
     * Menjadi **referensi analisis *domain drift*** dan penyusunan **`data_card.md`** (Fase 8), karena menyimpan informasi lengkap distribusi domain di seluruh populasi data.
     * Menyediakan cadangan **data berizin dari populasi yang sama** di luar 460 sampel (jika nanti pada tahap evaluasi *Out-of-Domain* / *ablation* atau pengujian tambahan dibutuhkan sampel ekstra di luar split utama tanpa menyentuh `test.csv` yang sudah dikunci).

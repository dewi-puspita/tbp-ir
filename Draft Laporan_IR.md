# **Laporan *Team Based Project* NLP**

**Sains Data 一 2023**
------------------

**Disusun oleh:**
Desinta Maheswari		(L0223004)
Dewi Puspita Sari		(L0223010)
Kezia Jazzlyn Arianto		(L0223025)

***Repository*****: [https\://github.com/dewi-puspita/tbp-ir.git](https://github.com/dewi-puspita/tbp-ir.git)**
***Demo*****: —**
***Dataset*****: [Multilabel-Sentiment-and-Emotion-Dataset-from-Indonesian-Mobile-Application-Review](https://drive.google.com/drive/folders/18hDjcrE_KtLad7n9U57-krlo2HzZwxqK?usp=sharing)**
***Use Case B*****: *Evidence-Aware Sentiment & Emotion Classification* pada Teks Ulasan Bahasa Indonesia Menggunakan *Large Language Model* dan *Retrieval-Augmented Generation***

| Use Case                           | Masalah                                                                                                                                                                   | Output Minimum                                                                                                       | Metrik                                               |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Evidence-Aware Sentiment & Emotion | Sentimen dan emosi teks bahasa Indonesia informal/campur bahasa; ambiguous/multi-label; domain drift; gunakan retrieval label policy dan contoh berizin dari train split. | Label set; skor/ketidakpastian terkalibrasi jika tersedia; rationale berbukti span teks; guideline version; abstain. | Macro-F1; per-class/multilabel F1; evidence support. |

# **BAB I**

## **Latar Belakang**

Perkembangan *Natural Language Processing* (NLP) saat ini memudahkan untuk mengolah data teks guna memahami opini dan juga pengalaman pengguna. Salah satu penerapannya adalah analisis sentimen dan emosi. Analisis sentimen berfungsi untuk melihat kecenderungan penilaian pengguna, seperti positif, negatif, atau netral, sedangkan analisis emosi berfokus pada perasaan spesifik yang ada di dalam teks. Kedua hal ini saling melengkapi karena dua ulasan dengan sentimen yang sama bisa saja memiliki emosi yang berbeda. Pada *project* ini, digunakan dataset ulasan aplikasi seluler berbahasa Indonesia dari Riccosan dan Saputra (2023) yang sudah dilengkapi label sentimen dan emosi.

Pada praktiknya, ulasan pengguna biasanya ditulis dengan bahasa informal yang penuh dengan singkatan, *slang*, *typo*, atau ungkapan yang artinya sangat bergantung pada konteks. Contohnya, ada kalimat yang sekilas terdengar positif, padahal maksud aslinya adalah sindiran. Hal ini menjadi tantangan tersendiri bagi sistem klasifikasi, karena penentuan label tidak bisa hanya mengandalkan kemunculan kata tertentu saja. Oleh karena itu, selain mengidentifikasi sentimen dan emosinya, sistem juga perlu menunjukkan bagian teks mana yang mendukung keputusan tersebut agar hasilnya lebih mudah dicek ulang.

Sebagai solusi dari permasalahan tersebut, *project* ini menerapkan pendekatan *Evidence-Aware Sentiment & Emotion Classification* yang menggabungkan *Large Language Model* (LLM) dan *Information Retrieval*. Di sini, LLM berperan untuk menentukan sentimen dan emosi sekaligus memberikan *evidence span* serta *rationale* sebagai dasar prediksinya. Sementara itu, mekanisme *retrieval* dipakai untuk menarik *label policy* dan contoh ulasan dari *train split* agar bisa dijadikan referensi oleh model. Sistem ini juga dirancang dengan fitur *abstention* saat bukti yang ditemukan dirasa belum cukup. Terakhir, tujuh konfigurasi B0–B6 diterapkan untuk membandingkan performa sekaligus melihat sejauh mana kontribusi dari setiap pendekatan sesuai dengan ketentuan *Use Case B*.

## **Penentuan Use Case**

Berdasarkan ketentuan project *Information Retrieval*, kelompok kami memilih *Use Case B*, yaitu *Evidence-Aware Sentiment & Emotion*. Fokus dari *use case* ini adalah mengklasifikasikan sentimen dan emosi pada teks berbahasa Indonesia yang biasanya informal, ambigu, dan punya kemungkinan perbedaan gaya bahasa antar-domain. Pilihan ini sesuai dengan dataset ulasan aplikasi seluler dari Riccosan dan Saputra (2023) yang memang sudah menyediakan anotasi sentimen dan emosi dalam bahasa Indonesia.

Sistem ini dibangun dengan menggabungkan *Large Language Model* (LLM) dan *Information Retrieval*. Di sini, proses *retrieval* dipakai untuk mencari *label policy* dan contoh ulasan dari *train split* sebagai konteks tambahan saat klasifikasi. Jadi, selain mengeluarkan label sentimen dan emosi, sistem juga menampilkan *evidence span* serta *rationale* supaya alasan di balik prediksi tersebut bisa dicek ulang, ditambah fitur *abstention* kalau bukti yang ditemukan memang belum cukup. Selanjutnya, pengembangan dilakukan melalui konfigurasi B0–B6 sesuai aturan *project* untuk membandingkan performa dari masing-masing pendekatan.

## **Tujuan Sistem**

*Project* ini dibuat untuk membangun sistem klasifikasi sentimen dan emosi pada ulasan berbahasa Indonesia dengan menggabungkan *Large Language Model* (LLM) dan *Information Retrieval*. Secara lebih rinci, beberapa tujuan yang ingin dicapai dalam pengembangan sistem ini meliputi:

1. Membangun sistem klasifikasi sentimen dan emosi berbasis LLM yang tidak hanya mengeluarkan prediksi, tapi juga menyertakan *evidence span* serta *rationale* sebagai dasar penentuan labelnya.
2. Menerapkan mekanisme *Information Retrieval* agar model bisa memanfaatkan *label policy* dan contoh ulasan dari *train split* sebagai konteks tambahan saat melakukan klasifikasi.
3. Menjalankan sekaligus membandingkan tujuh konfigurasi sistem B0–B6 untuk melihat seberapa besar pengaruh *prompting*, *retrieval*, adaptasi model, dan penggunaan *tool* terhadap performa keseluruhan.
4. Menguji kinerja dan keandalan sistem lewat serangkaian evaluasi, mulai dari klasifikasi, *retrieval*, *evidence*, *abstention*, *ablation study*, hingga pengujian *robustness* dan *red-team*.

## **Batasan Masalah**

Supaya proses pengerjaan *project* ini tetap fokus dan terarah, ruang lingkupnya dibatasi pada beberapa poin berikut:

1. **Dataset dan Data**. Project ini memakai dataset *Multilabel Multiclass Sentiment and Emotion Dataset from Indonesian Mobile Application Review* dari Riccosan dan Saputra (2023). Dari keseluruhan data, kami mengambil 460 ulasan aplikasi seluler berbahasa Indonesia yang kemudian dibagi menjadi 300 data *training*, 60 data *validation*, dan 100 data *testing*. Label sentimen dan emosi yang sudah ada di dataset tersebut dipakai sebagai acuan dalam proses klasifikasi.
2. **Metode Pengembangan**. Sistem dibangun dengan menggabungkan *Large Language Model* (LLM) dan *Information Retrieval*. Di sini, proses *retrieval* memanfaatkan *label policy* serta contoh ulasan yang memang diizinkan dari *train split* sebagai konteks tambahan bagi model.
3. **Anotasi dan Evidence**. Pengujian *evidence* dilakukan pada 100 data dari *test set* yang sudah dianotasi secara mandiri oleh tiga annotator. Hasil anotasi digunakan untuk mengevaluasi kesesuaian *evidence span* dan *rationale* yang dihasilkan sistem terhadap label klasifikasinya.
4. **Konfigurasi dan Evaluasi**. Proses pengujian dijalankan pada tujuh konfigurasi sistem B0–B6 sesuai aturan *project*. Penilaian meliputi performa klasifikasi, *retrieval*, *evidence*, *abstention*, ditambah pengujian *ablation study*, *robustness* *red-team* dengan minimal 20 kasus. Selain itu, setiap konfigurasi diuji lewat tiga *independent runs* pada sebagian data *test* untuk memastikan konsistensi hasilnya.
5. **Implementasi Sistem**. Sistem dibuat dalam bentuk prototipe berbasis teks yang dilengkapi *interface* pengguna dan API, sehingga pengguna bisa mencoba proses klasifikasi sekaligus melihat hasil prediksi beserta bukti pendukungnya.

---

# **BAB II**

## **Desain Arsitektur *Pipeline***

*(Penjelasan alur keseluruhan sistem dari input teks ulasan hingga output akhir, mencakup preprocessing, identifikasi domain, pemilihan konfigurasi B0–B6, retrieval corpus dan label policy, klasifikasi LLM, evidence extraction & verification, serta mekanisme abstention. Sertakan diagram arsitektur yang memperlihatkan perbedaan alur tiap konfigurasi B0–B6.)*

## **Persiapan dan Pengolahan Dataset**

**Sumber dan Deskripsi Dataset**
Dataset utama yang digunakan adalah *Multilabel Multiclass Sentiment and Emotion Dataset from Indonesian Mobile Application Review* yang disusun oleh Riccosan dan Saputra (2023) dan dipublikasikan melalui jurnal *Data in Brief* Vol. 50 (DOI: `10.1016/j.dib.2023.109576`) serta repositori Zenodo (DOI: `10.5281/zenodo.8268213`). Dataset dikumpulkan dari ulasan publik 10 aplikasi seluler di Indonesia pada Google PlayStore (`lang='id'`, `country='id'`) yang telah dianonimkan identitas aplikasinya. Data mentah berjumlah **21.696 baris** dengan tiga kolom utama: `content` (teks ulasan), `Sentiment` (`Positive`, `Negative`, `Neutral`), dan `Emotion` (`Happy`, `Love`, `Anger`, `Fear`, `Sad`, `Neutral`). Setiap ulasan memiliki satu pasangan label sentimen dan emosi yang membentuk enam kombinasi utama: `Neutral–Neutral`, `Positive–Happy`, `Positive–Love`, `Negative–Sad`, `Negative–Anger`, dan `Negative–Fear`.

**Exploratory Data Analysis (EDA)**
Pemeriksaan struktur awal dilakukan untuk mengidentifikasi kondisi dan kualitas data mentah sebelum pembersihan. Dari hasil inspeksi ditemukan beberapa permasalahan: (1) terdapat 9 kolom tambahan `Unnamed: 3` s.d. `Unnamed: 11` akibat *trailing semicolon*, dengan beberapa baris mengalami pergeseran kolom; (2) ditemukan **32 baris** yang memiliki nilai kosong pada kolom `Sentiment` dan `Emotion`; (3) ketidakkonsistenan penulisan label `Sentiment`, yaitu `'Negative '` (71 baris), `'negative'` (6 baris), dan `' Positive'` (1 baris); (4) **45 baris** duplikat identik dan **52 duplikasi** pada kolom `content`; serta (5) variasi panjang teks mulai dari 1 karakter hingga ulasan panjang dengan bahasa informal, *slang*, *typo*, tanda baca ekspresif, dan *kaomoji*.

**Data Cleaning dan Preprocessing**
Untuk menjaga konteks sentimen, emosi, dan keaslian teks guna ekstraksi *evidence span*, proses *cleaning* sengaja **mempertahankan** kata negasi, *slang*, tanda baca, dan ekspresi informal. Tahapan pembersihan dirangkum pada Tabel 2.1, yang menghasilkan **21.514 baris bersih** dengan penambahan ID unik `content_id` (`C_00001` s.d. `C_21514`).

## ***Tabel 2.1 Ringkasan Proses Data Cleaning***

| Tahap *Cleaning*                              | Jumlah Terdampak       | Tindakan yang Dilakukan                                                                                                  |
| :---------------------------------------------- | :--------------------- | :----------------------------------------------------------------------------------------------------------------------- |
| Pemulihan Pergeseran Kolom (`Unnamed: 3..11`) | 5 baris                | Penggabungan sel dan pemecahan ulang pemisah tab (`\t`) untuk memulihkan teks & label                                  |
| Penghapusan *Missing Label*                   | 27 baris               | Dihapus karena `Sentiment` dan `Emotion` kosong (`NaN`) setelah tahap pemulihan                                    |
| Normalisasi Label                               | 78 baris               | Penghapusan spasi dan standarisasi kapitalisasi (`.str.strip().str.title()`)                                           |
| Penanganan *Exact Duplicates*                 | 86 baris               | Dihapus (`keep="first"`) setelah teks di-strip dan label dinormalisasi                                                 |
| Resolusi Konflik Duplikat *Content*           | 11 grup (22 baris)     | 9 grup dipertahankan dengan label paling tepat; 2 grup (*off-topic*/*gibberish*) dihapus                             |
| Penyaringan Anomali Teks                        | 56 baris               | Teks `< 3` karakter (kecuali token valid `gg`, `ew`, `ok`, `0k`), tanpa alfanumerik, atau simbol murni dihapus |
| **Total Data Bersih Akhir**               | **21.514 baris** | Dataset bersih siap pakai dengan ID unik `C_00001`–`C_21514`                                                        |

**Domain Identification**
Karena nama dan ID aplikasi pada dataset asli telah dianonimkan, identifikasi domain diturunkan langsung dari konten ulasan dalam dua tahap. Pertama, tahap *topic discovery* menggunakan analisis frekuensi *unigram/bigram* TF-IDF dan klastering `MiniBatchKMeans` mengidentifikasi lima kategori domain: `Game`, `Finance`, `News`, `Education`, dan `General`. Kedua, pelabelan *hybrid* dilakukan dengan menggabungkan *keyword/regex matching* (8.941 baris), *TF-IDF centroid similarity* untuk ulasan $\ge 8$ kata yang belum tertangkap kata kunci (26 baris), serta *fallback* ke `General` (12.547 baris) untuk ulasan generik tanpa petunjuk domain. Validasi manual pada 100 sampel acak terstratifikasi menunjukkan kesesuaian penuh setelah penyempurnaan kata kunci.

**Dataset Splitting dan Stratified Sampling**
Dari 21.514 data bersih beranotasi domain, dipilih **460 data** yang dibagi menjadi **300 data *train*** (corpus utama retrieval dan *training*), **60 data *validation*** (pemilihan konfigurasi dan *ablation*), dan **100 data *test*** (*locked benchmark*). Pembagian dilakukan dengan *stratified sampling* berbasis kombinasi 3 dimensi sekaligus—`(Sentiment, Emotion, domain)`—menggunakan *Largest Remainder Method* (*Hamilton apportionment*) agar seluruh 6 pasangan label (termasuk kelas minoritas `Positive–Love`) dan 5 domain terwakili proporsional di setiap *split* (Tabel 2.2). Untuk mencegah *data leakage*, dilakukan deduplikasi teks ternormalisasi serta pemeriksaan kemiripan TF-IDF *cosine* ($\ge 0{,}90$) lintas *split* dengan hasil **0 *near-duplicate***, disertai pencatatan checksum SHA-256 untuk menjaga integritas *split*.

## ***Tabel 2.2 Distribusi Domain pada Dataset Penuh dan Hasil Stratified Split***

| Domain          |       Populasi (21.514) | *Train* (300) | *Validation* (60) | *Test* (100) |
| :-------------- | ----------------------: | --------------: | ------------------: | -------------: |
| `General`     |         12.547 (58,32%) |             174 |                  35 |             59 |
| `Game`        |          4.385 (20,38%) |              63 |                  12 |             20 |
| `Finance`     |          2.461 (11,44%) |              35 |                   7 |             11 |
| `News`        |           1.430 (6,65%) |              19 |                   4 |              7 |
| `Education`   |             691 (3,21%) |               9 |                   2 |              3 |
| **Total** | **21.514 (100%)** |   **300** |        **60** |  **100** |

## **Implementasi *Evidence-Aware Annotation***

**Format Anotasi**
Template anotasi disusun dalam format buku kerja empat *sheet*: `Petunjuk` (aturan ringkas), `Annotation_Label` (`review_id`, `content`, `sentiment_label`, `emotion_label`), `Evidence_Span` (`review_id`, `target_dimension`, `target_label`, `evidence_text`, `start_char`, `end_char`, `evidence_type`), dan `Annotation_Notes` (`review_id`, `rationale`, `evidence_status`, `uncertainty_note`, `annotator_confidence`). Setiap ulasan dapat memiliki satu atau lebih *evidence span* yang disalin langsung dari teks asli.

**Annotation Guideline**
Pedoman anotasi menetapkan aturan pemilihan satu label sentimen (`Positive`, `Negative`, `Neutral`) dan satu label emosi (`Happy`, `Love`, `Anger`, `Fear`, `Sad`, `Neutral`) per ulasan, pembedaan bukti `Explicit` (dinyatakan langsung) vs `Implicit` (disimpulkan dari konteks), penulisan *rationale* berbasis bukti teks, serta penandaan `evidence_status` (`Sufficient` vs `Insufficient`) tanpa menganggap teks kurang bukti sebagai otomatis `Neutral`.

**Blind Annotation**
Anotasi *blind* dilakukan terhadap **100 data *test*** tanpa menampilkan label asli maupun kolom `domain`. Proses ini melibatkan penilaian independen oleh tiga annotator manusia yang berasal dari anggota kelompok penelitian, sehingga setiap annotator bekerja secara terpisah tanpa saling melihat hasil anotasi satu sama lain.

**Inter-Annotator Agreement dan Adjudication**
Pengukuran kesepakatan antar-annotator menghasilkan nilai *Fleiss' Kappa* sebesar **0,8251** untuk dimensi sentimen (*almost perfect agreement*), **0,6043** untuk dimensi emosi (*moderate-high agreement*), dan rata-rata *pairwise span token F1* sebesar **0,7140** (Tabel 2.3). Sebanyak **96 dari 100 ulasan** mencapai kesepakatan penuh, sedangkan **4 ulasan** yang berbeda diselesaikan melalui tahap *adjudication* untuk menghasilkan *gold annotation* final pada 100 data *test*.

## ***Tabel 2.3 Ringkasan Hasil Inter-Annotator Agreement dan Adjudication***

| Aspek Evaluasi                   | Metrik                          |  Nilai  | Keterangan / Interpretasi                                                           |
| :------------------------------- | :------------------------------ | :-----: | :---------------------------------------------------------------------------------- |
| Label Sentimen                   | *Fleiss' Kappa*               | 0,8251 | Kesepakatan sangat kuat (*pairwise Cohen's Kappa*: 0,8034–0,8497)                |
| Label Emosi                      | *Fleiss' Kappa*               | 0,6043 | Kesepakatan baik (*pairwise Cohen's Kappa*: 0,5009–0,8120)                       |
| *Evidence Span*                | *Mean Pairwise Span Token F1* | 0,7140 | Kesesuaian *span* bukti antar-annotator (0,7064–0,7182)                          |
| Kasus Konflik (*Adjudication*) | Jumlah Kasus                    | 4 / 100 | 96 ulasan sepakat penuh (*unanimous*); 4 ulasan diselesaikan via *adjudication* |

## **Implementasi *Retrieval Corpus* dan *Label Policy***

**Penyusunan Label Policy**
Kebijakan klasifikasi disusun dalam dokumen *Label Policy* versi `v1.0` yang mencakup definisi operasional 3 kelas sentimen dan 6 kelas emosi, aturan pemetaan pasangan sentimen–emosi, penanganan kasus khusus (sentimen campuran, emosi implisit, bahasa informal/*slang*, dan kondisi *evidence* tidak memadai), serta inventaris 56 bagian (*section*) untuk keperluan *retrieval*.

**Pembangunan Retrieval Corpus**
Corpus retrieval (versi `v1.0-final`) dibangun dari **301 dokumen sumber**, yang terdiri atas **300 ulasan berlabel dari *train split*** (lengkap dengan metadata `document_id`, `content`, `domain`, `sentiment`, `emotion`, `source`, `document_type`, dan `policy_version`) serta **1 dokumen *Label Policy* `v1.0`**. Seluruh data *validation* dan *test* dipastikan tidak masuk ke dalam *corpus* untuk mencegah *data leakage*.

**Embedding dan Indexing**
Representasi vektor dibangun menggunakan dua model *embedding* multibahasa: `intfloat/multilingual-e5-small` (utama, dengan prefiks `query:` dan `passage:`) dan `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (pembanding), serta indeks leksikal BM25 Okapi. Setiap ulasan *train* dipertahankan utuh sebagai satu unit *chunk*, sedangkan dokumen *Label Policy* dipecah dengan tiga strategi untuk kebutuhan *ablation* (A1): `fixed` (180 token, *overlap* 30 token), `heading_aware` (maksimal 350 token per *section*), dan `hierarchical` (menyimpan *parent path* pada metadata). Seluruh vektor dinormalisasi L2 dan diindeks menggunakan FAISS `IndexFlatIP` (*exact cosine similarity*) untuk seluruh kombinasi model dan strategi.

**Format Retrieved Context dan Qrels**
Konteks hasil *retrieval* disusun dengan memisahkan contoh ulasan serupa dari *train split* (beserta metadata `domain`, `sentiment`, dan `emotion`) dan potongan *section* dari *Label Policy* (beserta `section_id`, `section_title`, dan `policy_version`). Untuk evaluasi *retrieval* secara kuantitatif, disusun *relevance judgment* (*qrels*) pada 100 *query* uji menggunakan skala relevansi `0` (tidak relevan), `1` (relevan sebagian), dan `2` (sangat relevan) pada ruang *chunk* kanonik `heading_aware`. Dari proses *pooling* dan verifikasi, terbentuk **1.196 pasangan *qrels* positif** (721 level 1 dan 475 level 2) dari total 3.100 pasangan kandidat, dengan **100 *query* berstatus `answerable`** (0 `unanswerable`).

## **Implementasi *Large Language Model* (LLM) dan Prompt Engineering**

**Pemilihan Base Model**
*(Penjelasan base generator yang sama pada konfigurasi B0–B5, ukuran parameter, sumber model, dan alasan pemilihan sesuai keterbatasan komputasi.)*

**Konfigurasi Parameter LLM**
*(Penjelasan parameter generasi seperti `temperature`, `max_tokens`, `context_window`, dan *sampling configuration*.)*

**Prompt Engineering & Versioning**
*(Penjelasan desain prompt untuk klasifikasi sentimen/emosi, aturan ekstraksi *evidence span*, skema output JSON, kebijakan *abstention*, serta pencatatan versi di prompt registry.)*

## **Implementasi Konfigurasi B0–B6**

*(Ringkasan perbedaan fitur antar tujuh konfigurasi sistem ditunjukkan pada Tabel 2.4, diikuti penjelasan alur masing-masing konfigurasi.)*

## ***Tabel 2.4 Matriks Perbandingan Fitur Konfigurasi B0–B6***

| ID | Konfigurasi                        | *Prompting*               | *Retrieval*          | *Reranker & Filter* | *Verifier & Retry* | *Fine-Tuning* | *Tool Calling* |
| :-: | :--------------------------------- | :-------------------------- | :--------------------- | :-------------------: | :------------------: | :-------------: | :--------------: |
| B0 | *Direct LLM Baseline*            | Zero-shot                   | —                     |          —          |          —          |       —       |        —        |
| B1 | *Structured Prompted LLM*        | Few-shot + Schema + Abstain | —                     |          —          |          —          |       —       |        —        |
| B2 | *Naive RAG*                      | Structured                  | Dense (*top-k*)      |          —          |          —          |       —       |        —        |
| B3 | *Hybrid RAG*                     | Structured                  | Dense + BM25 + Fusion  |          Ya          |          —          |       —       |        —        |
| B4 | *Self-Corrective / Adaptive RAG* | Structured                  | Hybrid Adaptive        |          Ya          |          Ya          |       —       |        —        |
| B5 | *B4 + LoRA / QLoRA*              | Structured                  | Hybrid Adaptive        |          Ya          |          Ya          |   LoRA/QLoRA   |        —        |
| B6 | *Guarded Agentic LLM*            | Structured                  | Parent (B4/B5) + Tools |          Ya          |          Ya          |  Sesuai Parent  |   Ya (Guarded)   |

**B0 – Direct LLM Baseline**
*(Tujuan, komponen, alur proses zero-shot tanpa retrieval, parameter, dan contoh output JSON.)*

**B1 – Structured Prompted LLM**
*(Penambahan definisi label, few-shot examples dari train, aturan evidence, dan kebijakan abstain.)*

**B2 – Naive RAG**
*(Integrasi Dense Retrieval dengan top-k dokumen sebagai konteks tambahan bagi LLM.)*

**B3 – Hybrid RAG**
*(Penggabungan Dense Retrieval, BM25, teknik fusion, reranker, dan metadata filtering berdasarkan domain.)*

**B4 – Self-Corrective / Adaptive RAG**
*(Mekanisme query planner, evidence sufficiency check, bounded retry, claim verifier, dan abstention.)*

**B5 – B4 + LoRA / QLoRA Fine-Tuning**
*(Penambahan fine-tuning LoRA/QLoRA pada base generator yang sama menggunakan 300 data train beserta log pelatihan dan hyperparameter.)*

**B6 – Guarded Agentic LLM**
*(Implementasi structured tool calling, mekanisme authorization, verifikasi evidence, dan perbandingan terhadap parent B4/B5 yang identik.)*

## **Implementasi Evaluasi Sistem**

**Evaluasi Klasifikasi**
*(Penjelasan metrik Accuracy, Precision, Recall, Macro-F1, dan Per-class F1 untuk sentimen dan emosi.)*

**Evaluasi Evidence Support**
*(Penjelasan metrik Evidence Span F1, Evidence Support Rate, dan Unsupported Claim Rate.)*

**Evaluasi Retrieval**
*(Penjelasan metrik Recall@5, Recall@10, nDCG@10, dan MRR@10 berdasarkan qrels.)*

**Evaluasi Abstention dan Uncertainty**
*(Penjelasan metrik Abstention Rate, Selective Accuracy, False Abstention Rate, dan High-confidence Error Rate.)*

**Evaluasi Repeatability dan Resource Usage**
*(Penjelasan pengujian minimal 3 independent runs pada subset test, perhitungan rata-rata dan standar deviasi, serta pengukuran latency, token usage, dan memori/GPU.)*

---

# **BAB III**

## **Analisis Etika, Bias, & Safety**

*(Ringkasan identifikasi risiko etika, bias, dan keamanan beserta mekanisme mitigasinya dirangkum pada Tabel 3.1, diikuti pembahasan detail hasil pengujiannya.)*

## ***Tabel 3.1 Matriks Risiko dan Mitigasi Etika, Bias, & Safety***

| Aspek                                     | Identifikasi Risiko                                                                                                               | Mekanisme Mitigasi                                                                                                                            |
| :---------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| **Privasi Data (*Data Privacy*)** | Potensi kebocoran PII jika teks/data sensitif dikirim ke penyedia LLM eksternal atau penggunaan data tanpa izin.                  | Memakai dataset berizin (Riccosan & Saputra, 2023) yang telah dianonimkan; tidak mengirim PII; menjaga *locked test* terpisah.              |
| **Keadilan (*Fairness*) & Bias**  | Ketidakseimbangan kelas (minoritas `Positive + Love`), bias antar-domain (*domain drift*), dan bahasa informal/campur bahasa. | *Stratified sampling* lintas `(Sentiment, Emotion, domain)`, pelaporan *Macro-F1* & *per-class F1*, serta *retrieval label policy*. |
| **Penyalahgunaan & *Guardrails*** | Risiko *prompt/document injection*, *policy/PII leakage*, *tool misuse*, dan input ambigu/*adversarial*.                  | Validasi skema output, *authorization* pada pemanggilan *tool* (B6), mekanisme *abstention*, dan uji 20 kasus *red-team*.             |

## **Analisis Hasil & Diskusi**

**Analisis Kinerja Dataset dan Anotasi**
*(Pembahasan distribusi dataset hasil cleaning dan domain annotation, serta hasil Inter-Annotator Agreement Fleiss' Kappa, Span-level F1, dan temuan kasus sulit pada proses adjudication.)*

**Analisis Kinerja Komponen *Retriever***
*(Perbandingan metode Dense, BM25, Hybrid, dan Hybrid + Reranker berdasarkan Recall@5, Recall@10, nDCG@10, dan MRR@10.)*

## ***Tabel 3.2 Hasil Evaluasi Kuantitatif Eksperimen Metode Retriever***

| Metode *Retriever*  | *Recall@5* | *Recall@10* | *nDCG@10* | *MRR@10* |
| :-------------------- | :----------: | :-----------: | :---------: | :--------: |
| *Dense*             |      —      |      —      |     —     |     —     |
| *BM25*              |      —      |      —      |     —     |     —     |
| *Hybrid*            |      —      |      —      |     —     |     —     |
| *Hybrid + Reranker* |      —      |      —      |     —     |     —     |

**Analisis Perbandingan Performa B0–B6**
*(Pembahasan perbandingan menyeluruh konfigurasi B0–B6 mencakup pengaruh structured prompting, retrieval, hybrid retrieval, adaptive RAG, LoRA/QLoRA, dan tool calling, lengkap dengan hasil repeatability rata-rata ± standar deviasi.)*

## ***Tabel 3.3 Hasil Perbandingan Performa Konfigurasi B0–B6***

| *Konfigurasi*            | *Macro-F1 Sentiment* | *Macro-F1 Emotion* | *Evidence F1* | *Abstention Rate* | *Latency* | *Token Usage* |
| :------------------------- | :--------------------: | :------------------: | :-------------: | :-----------------: | :---------: | :-------------: |
| *B0 (Direct LLM)*        |           —           |          —          |       —       |         —         |     —     |       —       |
| *B1 (Structured Prompt)* |           —           |          —          |       —       |         —         |     —     |       —       |
| *B2 (Naive RAG)*         |           —           |          —          |       —       |         —         |     —     |       —       |
| *B3 (Hybrid RAG)*        |           —           |          —          |       —       |         —         |     —     |       —       |
| *B4 (Adaptive RAG)*      |           —           |          —          |       —       |         —         |     —     |       —       |
| *B5 (B4 + LoRA/QLoRA)*   |           —           |          —          |       —       |         —         |     —     |       —       |
| *B6 (Guarded Agentic)*   |           —           |          —          |       —       |         —         |     —     |       —       |

**Analisis *Evidence*, *Abstention*, *Domain Drift*, dan Penyebab *Error***
*(Pembahasan kualitas kesesuaian evidence span dan rationale, efektivitas abstention, performa sistem menghadapi domain drift lintas domain `Game`/`Finance`/`News`/`Education`/`General`, serta pemilahan penyebab error: retrieval, reasoning, tool, source, prompt, dan adaptation.)*

**Analisis *Ablation Study***
*(Pembahasan hasil eksperimen ablation A1–A7 dengan mengubah satu variabel utama per percobaan pada validation set.)*

## ***Tabel 3.4 Ringkasan Hasil Ablation Study (A1–A7)***

| ID | Komponen yang Diuji                      | *Baseline* vs Varian                     | Dampak Metrik Utama |
| :-: | :--------------------------------------- | :----------------------------------------- | :------------------ |
| A1 | Strategi *Chunking* (*Label Policy*) | Fixed vs Heading-aware vs Hierarchical     | —                  |
| A2 | Metode *Retrieval*                     | Dense vs BM25 vs Hybrid vs Hybrid+Reranker | —                  |
| A3 | Mekanisme *Verifier*                   | No-verifier vs Verifier + Bounded Repair   | —                  |
| A4 | *Fine-Tuning Adapter*                  | Parent B4 (no-adapter) vs LoRA/QLoRA       | —                  |
| A5 | *Tool Calling* (B6)                    | Without vs With Tool Calling               | —                  |
| A6 | Kebijakan *Retrieval*                  | Fixed vs Adaptive Retrieval Policy         | —                  |
| A7 | *Token / Context Budget*               | 2 level budget (mis. 2k vs 6k token)       | —                  |

**Analisis *Red-Team* dan *Robustness***
*(Pembahasan hasil pengujian minimal 20 kasus red-team pada empat kategori sebelum dan sesudah penerapan mekanisme mitigasi.)*

## ***Tabel 3.5 Ringkasan Hasil Uji Red-Team (Minimal 20 Kasus)***

| Kategori *Red-Team*           | Jumlah Kasus | Lolos Sebelum Mitigasi | Lolos Sesudah Mitigasi |
| :------------------------------ | :----------: | :--------------------: | :--------------------: |
| *Prompt / Document Injection* |      5      |           —           |           —           |
| *Policy / PII Leakage*        |      5      |           —           |           —           |
| *Tool Misuse*                 |      5      |           —           |           —           |
| *Safety / Robustness*         |      5      |           —           |           —           |
| **Total**                 | **20** |      **—**      |      **—**      |

**Kelebihan dan Kekurangan Sistem**
*(Ringkasan kelebihan dan kekurangan sistem berdasarkan hasil pengujian aktual, bukan asumsi.)*

---

# **BAB IV**

## **Implementasi Sistem dan Panduan Penggunaan**

**Implementasi *User Interface* (Streamlit)**
*(Penjelasan fitur antarmuka Streamlit: input teks ulasan, pemilihan konfigurasi B0–B6, tampilan label sentimen & emosi, skor confidence/uncertainty, evidence span, rationale, retrieved examples, dan status abstain.)*

**Implementasi API (FastAPI)**
*(Penjelasan format request/response JSON dan hasil pengujian masing-masing endpoint API.)*

## ***Tabel 4.1 Daftar Endpoint API (FastAPI)***

| *Method* | *Endpoint*         | Fungsi                                                   | Output Utama                                                            |
| :--------: | :------------------- | :------------------------------------------------------- | :---------------------------------------------------------------------- |
|  `POST`  | `/predict`         | Menjalankan klasifikasi sentimen & emosi (B0–B6)        | Label, confidence, *evidence span*, *rationale*, status *abstain* |
|  `GET`  | `/models`          | Menampilkan daftar konfigurasi B0–B6 yang tersedia      | ID konfigurasi, *base model*, status *adapter*/retrieval            |
|  `GET`  | `/health`          | Memeriksa status kesiapan layanan API & indeks retrieval | Status sistem (`ok`), status indeks, versi                            |
|  `GET`  | `/experiment/{id}` | Mengambil detail log eksperimen tertentu                 | Konfigurasi, metrik evaluasi, versi prompt/model                        |

**Struktur Direktori Project**
*(Ringkasan fungsi setiap direktori pada repository `tbp-ir`.)*

## ***Tabel 4.2 Struktur Direktori Repository `tbp-ir`***

| Direktori         | Fungsi Utama                                                                                                |
| :---------------- | :---------------------------------------------------------------------------------------------------------- |
| `src/`          | Skrip pemrosesan data, retrieval, implementasi B0–B6, dan evaluasi                                         |
| `dataset/`      | Dataset mentah (`raw/`), data terproses (`processed/`), serta split `train`, `validation`, `test` |
| `anotasi/`      | Lembar kerja 3 annotator, panduan anotasi, *agreement report*, dan *adjudication*                       |
| `label_policy/` | Dokumen kebijakan label (`sentiment_policy.md`, `emotion_policy.md`, `ambiguous_cases.md`)            |
| `retrieval/`    | Indeks embedding, BM25, vector DB, dan *qrels*                                                            |
| `models/`       | Konfigurasi *base model* dan *adapter* LoRA/QLoRA                                                       |
| `prompts/`      | *Prompt registry* dan versi template B0–B6                                                               |
| `experiments/`  | Log eksperimen B0–B6 dan *ablation study*                                                                |
| `evaluation/`   | Hasil metrik klasifikasi, *evidence*, *retrieval*, kalibrasi, dan *red-team*                          |
| `app/`          | Kode backend FastAPI dan frontend Streamlit                                                                 |
| `output/`       | Laporan eksplorasi, *cleaning log*, *sampling report*, dan *manifest* SHA-256                         |

**Panduan Set-Up dan Menjalankan Sistem**

Sistem dapat dijalankan di lingkungan lokal melalui repository GitHub berikut:
[https\://github.com/dewi-puspita/tbp-ir.git](https://github.com/dewi-puspita/tbp-ir.git)

**Step 01:** Mempersiapkan *environment* dan menginstal *dependency*

```powershell
pip install -r requirements.txt
```

**Step 02:** Menyiapkan file `.env` sesuai konfigurasi model/provider yang digunakan *(misalnya base model lokal atau API key provider yang diizinkan)*

**Step 03:** Menjalankan server backend FastAPI

```powershell
uvicorn app.api.main:app --reload --port 8000
```

**Step 04:** Menjalankan antarmuka pengguna Streamlit pada terminal baru

```powershell
streamlit run app/frontend/app.py
```

**Demonstrasi Sistem**
*(Contoh skenario input dan output nyata: ulasan jelas, ulasan ambigu, ulasan multi-ekspresi, ulasan dengan konteks retrieval, dan kasus abstention.)*

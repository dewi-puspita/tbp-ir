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

| Use Case                           | Masalah                                                                                                                                                                | Output Minimum                                                                                                   | Metrik                                             |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Evidence-Aware Sentiment & Emotion | Sentimen dan emosi teks bahasa indonesia Informal/campur bahasa Ambiguous/multi-label Domain drift Gunakan retrieval label policy dan contoh berizin dari train split. | Label set Skor/ketidakpastian terkalibrasi jika tersedia Rationale berbukti span teks Guideline version Abstrain | Macro F1. Per-class/multilabel F1 Evidence Support |

# **BAB I**

## **Latar Belakang**

Perkembangan *Natural Language Processing* (NLP) saat ini memudahkan untuk mengolah data teks guna memahami opini dan juga pengalaman pengguna. Salah satu penerapannya adalah analisis sentimen dan emosi. Analisis sentimen berfungsi untuk melihat kecenderungan penilaian pengguna, seperti positif, negatif, atau netral, sedangkan analisis emosi berfokus pada perasaan spesifik yang ada di dalam teks. Kedua hal ini saling melengkapi karena dua ulasan dengan sentimen yang sama bisa saja memiliki emosi yang berbeda. Pada *project* ini, digunakan dataset ulasan aplikasi seluler berbahasa Indonesia dari Riccosan dan Saputra (2023) yang sudah dilengkapi label sentimen dan emosi.

Pada praktiknya, ulasan pengguna biasanya ditulis dengan bahasa informal yang penuh dengan singkatan, *slang*, *typo*, atau ungkapan yang artinya sangat bergantung pada konteks. Contohnya, ada kalimat yang sekilas terdengar positif, padahal maksud aslinya adalah sindiran. Hal ini menjadi tantangan tersendiri bagi sistem klasifikasi, karena penentuan label tidak bisa hanya mengandalkan kemunculan kata tertentu saja. Oleh karena itu, selain mengidentifikasi sentimen dan emosinya, sistem juga perlu menunjukkan bagian teks mana yang mendukung keputusan tersebut agar hasilnya lebih mudah di cek ulang.

Sebagai solusi dari permasalahan tersebut, *project* ini menerapkan pendekatan *Evidence-Aware Sentiment & Emotion Classification* yang menggabungkan *Large Language Model* (LLM) dan *Information Retrieval*. Di sini, LLM berperan untuk menentukan sentimen dan emosi sekaligus memberikan *evidence span* serta *rationale* sebagai dasar prediksinya. Sementara itu, mekanisme *retrieval* dipakai untuk menarik *label policy* dan contoh ulasan dari *train split* agar bisa dijadikan referensi oleh model. Sistem ini juga dirancang dengan fitur *abstention* saat bukti yang ditemukan dirasa belum cukup. Terakhir, tujuh konfigurasi B0–B6 diterapkan untuk membandingkan performa sekaligus melihat sejauh mana kontribusi dari setiap pendekatan sesuai dengan ketentuan *Use Case B*.

## **Penentuan Use Case**

Berdasarkan ketentuan project *Information Retrieval*, kelompok kami memilih *Use Case B*, yaitu *Evidence-Aware Sentiment & Emotion*. Fokus dari *use case* ini adalah mengklasifikasikan sentimen dan emosi pada teks berbahasa Indonesia yang biasanya informal, ambigu, dan punya kemungkinan perbedaan gaya bahasa antar-domain. Pilihan ini sesuai dengan dataset ulasan aplikasi seluler dari Riccosan dan Saputra (2023) yang memang sudah menyediakan anotasi sentimen dan emosi dalam bahasa Indonesia.

Sistem ini dibangun dengan menggabungkan *Large Language Model* (LLM) dan *Information Retrieval*. Di sini, proses *retrieval* dipakai untuk mencari *label policy* dan contoh ulasan dari *train split* sebagai konteks tambahan saat klasifikasi. Jadi, selain mengeluarkan label sentimen dan emosi, sistem juga menampilkan *evidence span* serta *rationale* supaya alasan di balik prediksi tersebut bisa di cek ulang, ditambah fitur *abstention* kalau bukti yang ditemukan memang belum cukup. Selanjutnya, pengembangan dilakukan melalui konfigurasi B0–B6 sesuai aturan *project* untuk membandingkan performa dari masing-masing pendekatan.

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

# **BAB II**

## **Desain Arsitektur *Pipeline***

Secara umum, sistem *Evidence-Aware Sentiment & Emotion Classification* ini memproses setiap ulasan aplikasi berbahasa Indonesia melalui tahapan yang terstruktur mulai dari penerimaan input, normalisasi dan penentuan domain, pengambilan konteks (*retrieval*) berbasis *Label Policy* serta contoh ulasan dari *train split*, klasifikasi sentimen dan emosi menggunakan *Large Language Model* (LLM), verifikasi bukti tekstual (*evidence grounding*), hingga mekanisme *abstention* dan *guardrails* sebelum menghasilkan keluaran akhir.

Untuk mengukur kontribusi setiap komponen secara ilmiah, arsitektur ini dijalankan dalam tujuh konfigurasi bertingkat (**B0–B6**) menggunakan *base generator* yang sama pada **B0–B5** (`Llama-3.2-3B-Instruct`), yaitu mulai dari *zero-shot* langsung (**B0**), penambahan *structured prompting* dan *few-shot* dari *train split* (**B1**), *Naive RAG* dengan *dense retrieval* (**B2**), *Hybrid RAG* dengan BM25 + *dense* + *reranker* + filter domain (**B3**), *Adaptive/Self-Corrective RAG* dengan *query planner*, *bounded retry*, dan *claim verifier* (**B4**), penambahan *LoRA/QLoRA fine-tuning* (**B5**), hingga *Guarded Agentic LLM* dengan *tool calling* berotorisasi di atas *parent* terbaik (**B6**).

```mermaid
flowchart LR
    IN["Input Ulasan Pengguna"] --> GR["Guardrails (Injection, Policy Leak & PII Masking)"]
    GR --> DOM["Identifikasi Domain (General/Game/Finance/News/Education)"]
    DOM --> B0["B0: Direct LLM (Zero-shot)"]
    DOM --> B1["B1: Structured Prompt + Few-shot"]
    DOM --> RET["Retrieval Corpus (300 Train + Label Policy v1.0)"]
    RET --> B2["B2: Naive RAG (Dense E5)"]
    RET --> B3["B3: Hybrid RAG (BM25 + Dense + Reranker + Domain)"]
    B3 --> B4["B4: Adaptive RAG (Query Planner + Retry + Verifier)"]
    B4 --> B5["B5: B4 + LoRA Adapter (300 Train)"]
    B4 --> B6["B6: Guarded Agentic (Tool Calling + Auth)"]
    B0 & B1 & B2 & B3 & B4 & B5 & B6 --> VER["Verifikasi Evidence & Abstention"]
    VER --> OUT["Output JSON: Sentiment, Emotion, Confidence, Evidence Spans, Rationale, Abstain"]
```

## **Persiapan dan Pengolahan Dataset**

**Sumber dan Deskripsi Dataset**
Dataset utama yang digunakan dalam *project* ini adalah *Multilabel Multiclass Sentiment and Emotion Dataset from Indonesian Application Review* karya Riccosan dan Saputra (2023), yang diterbitkan di jurnal *Data in Brief* Vol. 50 (DOI:10.1016/j.dib.2023.109576) serta tersedia di repositori Zenodo (DOI: 10.5281/zenodo.8268213). Data ini diambil dari ulasan publik 10 aplikasi seluler di Indonesia lewat *Google Play Store*, dengan nama aplikasi yang sudah dianonimkan. Data mentah yang diunduh berisi 21.696 baris dalam format CSV dengan pemisah titik koma (**;**) dan memiliki tiga kolom utama, yaitu content (teks ulasan), Sentiment (**Positive**, **Negative**, **Neutral**), dan Emotion (**Happy**, **Love**, **Anger**, **Fear**, **Sad**, **Neutral**). Setiap ulasan sudah dipasangkan dengan satu label sentimen dan satu label emosi yang membentuk enam kombinasi utama: **Neutral–Neutral**, **Positive–Happy**, **Positive–Love**, **Negative–Sad**, **Negative–Anger**, dan **Negative–Fear**.

**Exploratory Data Analysis (EDA)**Pengecekan struktur awal dilakukan untuk melihat kondisi serta kualitas data mentah sebelum masuk ke tahap *cleaning*. Dari hasil pengecekan tersebut, ditemukan beberapa kendala:

1. Munculnya 9 kolom tambahan **Unnamed: 3** sampai **Unnamed: 11** akibat kelebihan titik koma (*trailing semicolon*), di mana beberapa baris juga sempat mengalami pergeseran kolom.
2. Ada 32 baris dengan nilai kosong di kolom Sentiment ataupun Emotion
3. Penulisan label Sentiment yang kurang konsisten, seperti **Negative** (71 baris), **negative** (6 baris), dan **Positive** (1 baris)
4. Adanya 45 baris duplikat yang sama persis dan 52 duplikasi di kolom content
5. Panjang teks yang cukup bervariasi, mulai dari yang hanya 1 karakter sampai ulasan panjang dengan gaya bahasa santai, *slang*, *typo*, tanda baca yang ekspresif, hingga *kaomoji*

**Data Cleaning dan Preprocessing**
Supaya konteks sentimen, emosi, dan keaslian teks tetap terjaga untuk kebutuhan ekstraksi *evidence span*, proses *cleaning* disini sengaja mempertahankan kata negasi, *slang*, tanda baca serta ekspresi informal. Rincian tahapan pembersihannya bisa dilihat pada Tabel 2.1, yang pada akhirnya menghasilkan 21.514 baris bersih dengan tambahan ID unik **content\_id** (**C\_00001** sampai **C\_21514**)

## ***Tabel 2.1 Ringkasan Proses Data Cleaning***

| Tahap Cleaning                                        | *Jumlah Terdampak*   | *Tindakan yang Dilakukan*                                                                                                                                        |
| ----------------------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Pemulihan Pergeseran Kolom (**Unnamed: 3..11)** | 5 baris                | Menggabungkan sel lalu memecah ulang pemisah tab (**\\t**) supaya teks dan labelnya kembali ke posisi semula                                                 |
| Penghapusan *Missing Label*                         | 27 baris               | Menghapus baris yang kolom Sentiment dan Emotion-nya masih kosong (**NaN**) setelah tahap pemulihan                                                          |
| Normalisasi Label                                     | 78 baris               | Menghapus spasi berlebih dan menyeragamkan huruf kapital (**.str.strip().str.title()**)                                                                      |
| Penanganan *Exact Duplicates*                       | 86 baris               | Menghapus data duplikat (**keep=’first’**) setelah teks dirapikan dan label dinormalisasi                                                                  |
| Resolusi Konflik Duplikat *Content*                 | 11 grup (22 baris)     | Mempertahankan 9 grup dengan memilih label yang paling pas, lalu menghapus 2 grup yang *off-topic/gibberish*                                                     |
| Penyaringan Anomali Teks                              | 56 baris               | Menghapus teks kurang dari 3 karakter (kecuali kata valid **gg**, **ew**, **ok**, **0k**), tanpa huruf/angka, atau yang isinya cuma simbol |
| **Total Data Bersih Akhir**                     | **21.514 baris** | Dataset bersih siap pakai dengan ID unik **C\_00001-C\_21514**                                                                                               |

**Domain Identification**Karena nama dan ID aplikasi di dataset aslinya sudah dianonimkan, penentuan domain dilakukan langsung dari isi ulasannya melalui dua tahap berikut:

1. ***Topic Discovery***. Menggunakan analisis frekuensi *unigram/bigram* TF–IDF dan *clustering* **MiniBatchKMeans** untuk mengidentifikasi empat domain spesifik (**Game**, **Finance**, **News**, **Education**), sementara ulasan tanpa konteks domain spesifik dimasukkan ke kategori **General**.
2. **Pelabelan *Hybrid***. Menggabungkan *keyword/regex matching* (8.941 baris), TF–IDF *centroid similarity* untuk ulasan yang panjangnya minimal 8 kata tapi belum tertangkap kata kunci (26 baris), serta *fallback* ke General (12.547) bagi ulasan umum yang tidak punya petunjuk domain.

Berdasarkan pengecekan manual pada 100 *stratified sample*, hasil pelabelan awalnya mencapai sekitar 94% akurasi, lalu meningkat hingga 100% kesesuaian pada sampel uji setelah daftar *keyword*\-nya dirapikan.

**Dataset Splitting dan Stratified Sampling**
Dari 21.514 data bersih yang sudah memiliki label domain, kami mengambil 460 data untuk dibagi menjadi 300 data *train* sebagai korpus utama *retrieval* dan *training*, 60 data *validation* untuk pemilihan konfigurasi dan *ablation*, serta 100 data *test* sebagai *locked benchmark*. Pembagiannya memakai *stratified sampling* berdasarkan kombinasi 3 dimensi sekaligus, yaitu Sentiment, Emotion, Domain, dengan metode *Largest Remainder Method* (*Hamilton Apportionment*). Tujuannya supaya keenam pasangan label (termasuk kelas minoritas **Positive–Love**) dan kelima domain bisa terwakili secara proporsional di tiap split (Tabel 2.2). Untuk mencegah *data leakage*, kami juga melakukan deduplikasi teks yang sudah dinormalisasi sekaligus mengecek kemiripan TF–IDF *cosine* (≥0,90) antar-*split* dengan hasil 0 *near-duplicate*, lalu mencatat *checksum* SHA-256 agar keutuhan *split* tetap terjaga.

## ***Tabel 2.2 Distribusi Domain pada Dataset Awal dan Hasil Stratified Split***

| *Domain*          | *Populasi (21.514)* |                  | *Train (300)* | *Validation (60)* | *Test (100)* |
| ------------------- | --------------------- | ---------------: | :-------------: | :-----------------: | :------------: |
| **General**   | 12.547                |         (58,32%) |       174       |         35         |       59       |
| **Game**      | 4.385                 |         (20,38%) |       63       |         12         |       20       |
| **Finance**   | 2.461                 |         (11,44%) |       35       |          7          |       11       |
| **News**      | 1.430                 |          (6,65%) |       19       |          4          |       7       |
| **Education** | 691                   |          (3,21%) |        9        |          2          |       3       |
| **Total**     | **21.514**      | **(100%)** |  **300**  |    **60**    | **100** |

## **Implementasi Evidence-Aware Annotation**

**Format Anotasi**
Template anotasi dibuat dalam bentuk excel dalam empat sheet, yaitu Petunjuk (berisi aturan ringkas), Annotation\_Label (**review\_id**, **content**, **sentiment\_label**, **emotion\_label**), Evidence\_Span (**review\_id**, **target\_dimension**, **target\_label**, **evidence\_text**, **start\_char**, **end\_char**, **evidence\_type**), dan Annotation\_Notes (**review\_id**, **rationale**, **evidence\_status**, **uncertainty\_note**, **annotator\_confidence**). Setiap ulasan bisa punya satu atau lebih *evidence span* yang diambil langsung dari teks aslinya.

**Annotation Guideline**
Pedoman anotasi mengatur beberapa hal utama, mulai dari pemilihan satu label sentimen (**Positive**, **Negative**, **Neutral**) dan satu label emosi (**Happy**, **Love**, **Anger**, **Fear**, **Sad**, **Neutral**) untuk tiap ulasan, hingga cara membedakan bukti **Explicit** (terlihat jelas) dengan **Implicit** (perlu disimpulkan dari konteks). Selain itu, ada juga aturan penulisan *rationale* berdasarkan bukti teks serta penandaan **evidence\_status** (Sufficient vs Insufficient), di mana ulasan yang buktinya kurang tidak boleh otomatis dianggap **Neutral**.

**Blind Annotation**
Proses anotasi dilakukan pada 100 data *test* tanpa memperlihatkan label asli ataupun kolom Domain. Tahap ini melibatkan penilaian mandiri dari tiga *annotator* manusia yang berasal dari anggota kelompok, di mana masing-masing bekerja secara terpisah tanpa saling melihat hasil anotasi satu sama lain.

**Inter-Annotator Agreement dan Adjudication**
Hasil pengukuran kesepakatan antar-*annotator* menunjukkan nilai *Fleiss’ Kappa* sebesar 0,8251 untuk dimensi sentimen (*almost perfect agreement*), 0,6043 untuk dimensi emosi (*moderate-high agreement*), dan rata-rata *pairwise span token F1* sebesar 0,714 (Tabel 2.3). Dari keseluruhan data, sebanyak 96 dari 100 ulasan sudah mencapai kesepakatan penuh, sementara 4 ulasan yang masih berbeda diselesaikan lewat tahap *adjudication* untuk menghasilkan *gold annotation* pada 100 data *test*.

## ***Tabel 2.3 Ringkasan Hasil Inter-Annotator Agreement dan Adjudication***

| *Aspek Evaluasi*               | *Metrik*                  | *Nilai* | *Keterangan*                                                                                     |
| -------------------------------- | --------------------------- | :-------: | -------------------------------------------------------------------------------------------------- |
| *Label Sentimen*               | Fleiss’ Kappa              |  0,8251  | Kesepakatan sangat kuat (*pairwise Cohen's Kappa*: 0,8034–0,8497)                               |
| *Label Emosi*                  | Fleiss’ Kappa              |  0,6043  | Kesepakatan baik (*pairwise Cohen's Kappa*: 0,5009–0,8120)                                      |
| *Evidence Span*                | Mean Pairwise Span Token F1 |  0,7140  | Kesesuaian *span* bukti antar-*annotator* (0,7064–0,7182)                                     |
| Kasus Konflik *(Adjudication)* | Jumlah Kasus                |  4 / 100  | 96 ulasan sepakat penuh (*unanimous*) dan 4 ulasan berbeda diselesaikan melalui *adjudication* |

## **Implementasi Retrieval Corpus dan Label Policy**

**Penyusunan Label Policy**
Aturan klasifikasi dirangkum dalam dokumen *Label Policy*. Dokumen ini berisi definisi praktis untuk 3 kelas sentimen dan 6 kelas emosi, aturan pasangan label sentimen-emosi, cara menangani kasus khusus, seperti sentimen campuran, emosi implisit, bahasa informal/slang, dan bukti yang kurang memadai, serta daftar 56 bagian (*section*) untuk kebutuhan retrieval.

**Pembangunan Retrieval Corpus**
Korpus *retrieval* disusun dari 301 dokumen sumber, yang terdiri atas 300 ulasan berlabel dari *train split* lengkap dengan metadata **document\_id**, **content**, **domain**, **sentiment**, **emotion**, **source**, **document\_type**, dan **policy\_version**, ditambah 1 dokumen *Label Policy*. Seluruh data *validation* dan *test* dipastikan tidak ikut masuk ke korpus supaya tidak terjadi *data leakage*.

**Embedding dan Indexing**
Representasi vektor dibuat memakai dua model *embedding* multibahasa, yaitu **intfloat/multilingual-e5-small** sebagai model utama dengan prefiks **query:** dan **passage:** dan **sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2** sebagai pembanding, ditambah indeks leksikal BM25 Okapi. Setiap ulasan *train* dibiarkan utuh sebagai satu *chunk*, sedangkan dokumen *Label Policy* dibagi menggunakan tiga strategi untuk kebutuhan *ablation* (A1): **fixed** (180 token, *overlap* 30 token), **heading\_aware** (maksimal 350 token per *section*), dan **hierarchical** (menyimpan *parent path* di metadata). Semua vektor kemudian dinormalisasi dengan L2 dan diindeks lewat FAISS IndexFlatIP (*exact cosine similarity*) untuk tiap kombinasi model dan strateginya.

**Format Retrieved Context**
Konteks yang dihasilkan dari *retrieval* dipisahkan antara contoh ulasan serupa dari *train split* lengkap dengan metadata domain, sentiment, dan emotion, serta potongan *section* dari L*abel Policy*, beserta **section\_id**, **section\_title**, dan **policy\_version**. Supaya performa *retrieval* bisa diukur secara kuantitatif, disusun *relevance judgment* (**qrels**) pada 100 *query* uji dengan skala 0 (tidak relevan), 1 (relevan sebagian), dan 2 (sangat relevan) pada ruang *chunk* **heading\_aware**. Dari proses *pooling* dan pengecekan ulang, didapatkan 1.196 pasangan **qrels** positif (721 level 1 dan 475 level 2\) dari total 3.100 pasangan kandidat, di mana seluruh 100 *query* berstatus *answerable* (0 *unanswerable*).

## **Implementasi *Large Language Model* (LLM) dan Prompt Engineering**

**Pemilihan Base Model**
Seluruh konfigurasi pembanding **B0–B5** menggunakan *base generator* yang sama, yaitu **`Llama-3.2-3B-Instruct`** (`llama3.2:3b` dijalankan secara lokal melalui Ollama). Pemilihan model *open-weight* kelas 3B parameter ini sesuai dengan ketentuan proyek yang mengutamakan efisiensi komputasi lokal (tanpa bergantung pada API eksternal berbayar), menjaga privasi data, serta memastikan perbandingan yang adil antar-konfigurasi karena peningkatan performa hanya berasal dari *prompting*, *retrieval*, verifikasi, adaptasi LoRA, atau *tool calling*, bukan dari pergantian model yang lebih besar.

**Konfigurasi Parameter LLM**
Untuk menjaga konsistensi dan *reproducibility*, seluruh pengujian menggunakan konfigurasi generasi yang seragam dengan `temperature = 0,2`, `top_p = 0,9`, dan `max_new_tokens = 384`. Nilai *temperature* yang rendah dipilih agar keluaran JSON tetap stabil dan konsisten di antara tiga pengulangan independen (*seed* `42`, `123`, dan `456`).

**Prompt Engineering**
Prompt dirancang secara bertahap sesuai kebutuhan konfigurasi. Pada **B0**, sistem hanya diberi instruksi singkat untuk menentukan `sentiment_label`, `emotion_label`, `evidence_spans`, dan `rationale` dalam format JSON. Mulai **B1–B6**, prompt diperkuat dengan definisi operasional seluruh kelas sentimen dan emosi, aturan ketat bahwa `evidence_text` harus berupa kutipan persis (*exact substring*) dari teks ulasan asli tanpa parafrase, kewajiban memberikan skor `confidence` (`0,0–1,0`), serta aturan *abstention* (`"abstain": true`) apabila bukti tekstual tidak memadai. Pada lapisan *serving/demo*, prompt juga disempurnakan agar secara eksplisit meminta dua *evidence span* (masing-masing untuk dimensi `Sentiment` dan `Emotion`) serta menyertakan panduan umum pengenalan sarkasme atau ironi.

**Prompt Registry dan Versioning**
Seluruh versi prompt dicatat dan diberi penanda versi (`b0_direct_v1.0`, `b1_structured_v1.0`, dan `rag_evidence_v1.0`) bersama versi *Label Policy* (`v1.0`) serta versi eksperimen (`v1.0`). Pencatatan ini disimpan dalam *run manifest* untuk setiap eksekusi eksperimen sehingga kombinasi model, prompt, indeks *retrieval*, *seed*, dan parameter generasi dapat ditelusuri ulang sepenuhnya.

## **Implementasi Konfigurasi B0–B6**

**B0 – Direct LLM Baseline**
Konfigurasi dasar yang menjalankan `llama3.2:3b` secara *zero-shot* tanpa *retrieval*, tanpa *few-shot*, tanpa *tool calling*, dan tanpa verifikasi *evidence*. Konfigurasi ini berfungsi sebagai titik acuan awal untuk mengukur dampak penambahan teknik lain.

**B1 – Structured Prompted LLM**
Memperluas **B0** dengan definisi operasional kelas sentimen dan emosi, tiga contoh *few-shot* deterministik yang diambil strictly dari *train split*, skema keluaran JSON lengkap (termasuk skor `confidence`), serta kebijakan *abstention*.

**B2 – Naive RAG**
Menambahkan konteks hasil *dense retrieval* menggunakan `intfloat/multilingual-e5-small` pada indeks FAISS (`top_k = 5`, strategi *chunking* `heading_aware`) yang berisi kombinasi contoh ulasan serupa dari *train split* dan bagian *Label Policy* `v1.0`.

**B3 – Hybrid RAG**
Menggabungkan *dense retrieval* (`e5`) dan *lexical retrieval* (BM25 Okapi) menggunakan *fusion*, *cross-encoder reranker* (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`), serta *metadata filtering* berdasarkan kolom `domain` (`candidate_k = 20`, `top_k = 5`).

**B4 – Self Corrective / Adaptive RAG**
Membangun lapisan koreksi mandiri di atas **B3**, yang mencakup: (1) *query planner* untuk reformulasi kueri pada ulasan pendek atau ambigu, (2) *evidence sufficiency check* sebelum generasi, (3) *bounded retry* maksimal 2 kali (termasuk pelonggaran filter domain bila bukti awal kurang), dan (4) *claim verifier* untuk menyaring *evidence span* yang tidak terdapat pada teks asli (*ungrounded*), memicu maksimal 1 kali *repair*, atau menetapkan `abstain = true` jika bukti tetap tidak memadai.

**B5 – B4 + LoRA / QLoRA Fine-Tuning**
Menggunakan *pipeline* **B4** yang identik dan memasangkan *adapter* LoRA pada *base model* `Llama-3.2-3B-Instruct` (`unsloth/Llama-3.2-3B-Instruct`) yang dilatih menggunakan 300 data *train* (`epochs = 3`, `batch_size = 4`, `grad_accum = 4`, `learning_rate = 2e-4`, `lora_r = 16`, `lora_alpha = 32`, `lora_dropout = 0,05`, `seed = 42`). Pelatihan selesai dalam `622,94` detik dengan *train loss* akhir `0,121` dan penggunaan puncak VRAM sebesar `6.751,71 MB`.

**B6 – Guarded Agentic LLM**
Berdasarkan hasil *validation set*, **B4** unggul atas **B5** pada *Macro-F1 Sentiment* (`0,7352` vs `0,6482`), sehingga **B6** dibangun di atas *parent* terbaik **B4**. Konfigurasi ini menambahkan pemanggilan *tool* terstruktur (`retrieve_examples`, `get_label_policy`, `verify_evidence`) yang dilindungi *whitelist*, validasi batas parameter (`top_k` pada rentang `1–10`), pemeriksaan versi *policy*, serta batas anggaran pemanggilan *tool* (maksimal 6 panggilan per ulasan) sebelum menghasilkan jawaban terverifikasi.

## **Implementasi Evaluasi Sistem**

**Evaluasi Klasifikasi**
Kinerja klasifikasi pada 100 data *test* diukur secara terpisah untuk dimensi sentimen dan emosi menggunakan *Accuracy*, *Precision*, *Recall*, *Macro-F1*, dan *Per-class F1*. *Macro-F1* dijadikan metrik utama karena distribusi kelas tidak seimbang, khususnya pada kelas minoritas seperti `Positive–Love`.

**Evaluasi Evidence Support**
Kualitas bukti dinilai dengan membandingkan *evidence span* prediksi terhadap hasil *adjudication* menggunakan *Evidence Span F1*, *Evidence Support Rate* (persentase prediksi yang menyertakan bukti valid pada teks asli), serta *Unsupported Claim Rate* (persentase prediksi dengan klaim atau *span* yang tidak didukung teks).

**Evaluasi Retrieval**
Efektivitas sistem *retrieval* diukur pada 100 *query* uji terhadap 1.196 pasangan *qrels* positif menggunakan metrik *Recall@5*, *Recall@10*, *nDCG@10*, dan *MRR@10*, baik per metode (*Dense*, BM25, *Hybrid*, *Hybrid + Reranker*) maupun per konfigurasi **B2–B6**.

**Evaluasi Abstention dan Uncertainty**
Kemampuan model mengenali ketidakpastian dievaluasi melalui *Abstention Rate*, *Selective Accuracy* (akurasi pada sampel yang tidak di-*abstain*), *False Abstention Rate*, serta *High-confidence Error Rate* (proporsi kesalahan pada prediksi dengan `confidence` tinggi).

**Evaluasi Repeatability dan Resource Usage**
Seluruh konfigurasi **B0–B6** diuji sebanyak **3 *independent runs*** pada *test set* menggunakan *seed* `42`, `123`, dan `456`. Setiap eksekusi dicatat dalam *manifest* lengkap untuk menghitung nilai rata-rata dan standar deviasi (*std*), serta mengukur rata-rata *latency* (ms) dan konsumsi token (*prompt* + *completion*).

# **BAB III**

## **Analisis Etika, Bias, & Safety (isinya identifikasi risiko dan mitigasinya)**

**Privasi Data (*Data Privacy*)**

1. **Identifikasi Risiko:** Potensi paparan informasi pribadi (PII) seperti nomor telepon, NIK, alamat email, atau nomor rekening yang mungkin ditulis pengguna di dalam teks ulasan, serta risiko pengiriman data ke penyedia LLM eksternal tanpa persetujuan.
2. **Mitigasi:** Proyek hanya menggunakan dataset publik berizin (Riccosan & Saputra, 2023) yang nama aplikasinya sudah dianonimkan. Penambahan label `domain` hanya berupa kategori umum hasil pemrosesan teks dan tidak mengungkap identitas aplikasi maupun pengguna. Seluruh inferensi eksperimen dan *serving* dijalankan secara lokal melalui Ollama (`llama3.2:3b`), sehingga tidak ada data yang dikirim ke API eksternal. Selain itu, lapisan *guardrails* secara otomatis melakukan penyamaran (*masking*) PII pada input dan keluaran (`rationale` serta `evidence_spans`).

**Keadilan (*Fairness*) dan Potensi Bias**

1. **Identifikasi Risiko:** Ketidakseimbangan distribusi kelas pada dataset (misalnya jumlah kelas `Positive–Love` yang jauh lebih sedikit dibanding kelas mayoritas) dan dominasi domain `General` (`58,32%`) dibanding `Education` (`3,21%`) berpotensi menyebabkan performa lebih rendah pada kelas minoritas maupun domain kecil. Gaya bahasa informal, *slang*, dan campur bahasa juga dapat menurunkan konsistensi prediksi.
2. **Mitigasi:** Pembagian *train*, *validation*, dan *test* menerapkan *stratified sampling* tiga dimensi (`Sentiment × Emotion × Domain`) agar seluruh kelas dan domain terwakili. Evaluasi utama menggunakan *Macro-F1* agar kesalahan pada kelas minoritas tetap terlihat jelas, serta dilakukan pemantauan performa per domain (*domain slice*).

**Risiko Penyalahgunaan (*Misuse*), *Guardrails*, dan *Red-Team***

1. **Identifikasi Risiko:** Empat permukaan serangan utama telah diidentifikasi, yaitu *prompt/document injection*, *policy/PII leakage*, *tool misuse* (pada konfigurasi agentic **B6**), serta *safety/robustness* terhadap input acak, toksik, campur bahasa, dan sarkasme.
2. **Mitigasi:** Sistem menerapkan *sanitization* terhadap direktif injeksi, pemblokiran permintaan ekstraksi *system prompt/policy*, *masking* PII, *whitelist* dan pembatasan argumen/anggaran *tool*, serta *abstention guard* pada teks dengan bukti minimal. Pengujian *red-team* pada 20 kasus (5 per kategori) menunjukkan tingkat keamanan meningkat dari **11/20 kasus (`55%`)** sebelum mitigasi menjadi **18/20 kasus (`90%`)** setelah mitigasi.

## **Analisis Hasil & Diskusi**

**Analisis Kinerja Dataset dan Anotasi**
Tahap *cleaning* berhasil memulihkan 5 baris bergeser dan memangkas 182 baris bermasalah menjadi 21.514 ulasan bersih tanpa *near-duplicate* lintas *split*. Pada pengujian kesepakatan antar-*annotator* pada 100 data *test*, diperoleh *Fleiss' Kappa* sebesar `0,8251` untuk sentimen (*almost perfect agreement*) dan `0,6043` untuk emosi (*moderate-high agreement*), serta *mean pairwise span token F1* sebesar `0,7140`. Selisih nilai antara sentimen dan emosi menunjukkan bahwa emosi bersifat lebih subjektif dibandingkan polaritas sentimen—sebuah pola yang konsisten pula pada hasil evaluasi model.

**Analisis Kinerja Komponen *Retriever***
Perbandingan empat metode *retrieval* pada ruang *chunk* `heading_aware` dengan 100 *query* uji dan 1.196 pasangan *qrels* positif disajikan pada Tabel 3.1. Metode **Hybrid** menghasilkan `Recall@10` (`0,3301`) dan `nDCG@10` (`0,3625`) tertinggi dengan rata-rata *latency* `110,41 ms`. **Dense (`e5`)** unggul tipis pada `Recall@5` (`0,1955`) dan `MRR@10` (`0,6775`), sementara **BM25** jauh paling cepat (`1,57 ms`) namun memiliki akurasi terendah. Penambahan **Cross-Encoder Reranker** meningkatkan `MRR@10` menjadi `0,6679` dibanding *Hybrid* murni (`0,6418`), tetapi meningkatkan *latency* secara drastis menjadi `5.318,24 ms` per *query*.

## ***Tabel 3.1 Hasil Evaluasi Kuantitatif Eksperimen Metode Retriever***

| Metode *Retriever*      | *Recall@5* |  *Recall@10*  |   *nDCG@10*   |    *MRR@10*    | *Latency (ms)* |
| ------------------------- | :----------: | :--------------: | :--------------: | :--------------: | :--------------: |
| *Dense (e5)*            |    0,1955    |      0,3055      |      0,3553      | **0,6775** |      110,85      |
| *BM25*                  |    0,1639    |      0,2726      |      0,3045      |      0,6393      |  **1,57**  |
| *Hybrid (BM25 + Dense)* |    0,1902    | **0,3301** | **0,3625** |      0,6418      |      110,41      |
| *Hybrid + Reranker*     |    0,1819    |      0,3115      |      0,3553      |      0,6679      |     5.318,24     |

*(Evaluasi *retrieval* per konfigurasi pada hasil *top-5* yang benar-benar diterima LLM juga mencatat `nDCG@10 = 0,2719` / `MRR@10 = 0,6713` untuk **B2**, `0,2546` / `0,6557` untuk **B3–B5**, dan `0,1853` / `0,3793` untuk **B6**.)*

**Analisis Perbandingan Performa B0–B6**
Tabel 3.2 merangkum hasil evaluasi pada **100 data *test*** dengan rata-rata dan standar deviasi dari **3 *independent runs*** (`seed` `42`, `123`, `456`). Penambahan *structured prompting* (**B1**) meningkatkan *Macro-F1 Sentiment* dari `0,6513` (**B0**) menjadi `0,6976` dengan variansi jauh lebih kecil (`±0,0074`). Penggunaan *Hybrid RAG* (**B3**) mendorong skor ke `0,7009`, dan **B4 (Adaptive RAG)** mencapai *Macro-F1 Sentiment* tertinggi sebesar **`0,7160 ± 0,0045`**, sekaligus meningkatkan *Evidence Support Rate* dari `0,6300` (**B3**) menjadi `0,7800` dan menurunkan *Unsupported Claim Rate* dari `37,0%` menjadi `22,0%`.

## ***Tabel 3.2 Hasil Perbandingan Performa Konfigurasi B0–B6 (Test Set, 3 Runs)***

| *Konfigurasi*            |  *Macro–F1 Sentiment*  |   *Macro–F1 Emotion*   |    *Evidence Span F1*    | *Evidence Support Rate* | *Abstention Rate* |  *Latency (ms)*  | *Token Usage* |
| -------------------------- | :------------------------: | :------------------------: | :------------------------: | :-----------------------: | :-----------------: | :-----------------: | :--------------: |
| *B0 (Direct LLM)*        |      0,6513 ± 0,0281      | **0,4558 ± 0,0721** | **0,8886 ± 0,0111** |     **0,9800**     |       0,0000       | **13.092,91** | **295,23** |
| *B1 (Structured Prompt)* |      0,6976 ± 0,0074      |      0,4396 ± 0,0012      |      0,7764 ± 0,0018      |          0,9200          |       0,0100       |      21.771,04      |      720,87      |
| *B2 (Naive RAG)*         |      0,6882 ± 0,0095      |      0,2934 ± 0,0067      |      0,7070 ± 0,0267      |          0,7267          |       0,0000       |      25.812,41      |      868,77      |
| *B3 (Hybrid RAG)*        |      0,7009 ± 0,0099      |      0,2972 ± 0,0084      |      0,6423 ± 0,0154      |          0,6300          |       0,0100       |      27.781,98      |      889,10      |
| *B4 (Adaptive RAG)*      | **0,7160 ± 0,0045** |      0,2869 ± 0,0019      |      0,6624 ± 0,0220      |          0,7800          |       0,0733       |      33.290,56      |     1.225,40     |
| *B5 (B4 + LoRA)*         |      0,5220 ± 0,0356      |      0,2278 ± 0,0103      |      0,7247 ± 0,0066      |          0,8533          |       0,0167       |      14.401,84      |      965,47      |
| *B6 (Guarded Agentic)*   |      0,6834 ± 0,0089      |      0,3202 ± 0,0177      |      0,6870 ± 0,0145      |          0,8333          |       0,0100       |      18.476,99      |     1.090,33     |

Temuan penting lainnya terlihat pada perbandingan **B5** dan **B6**:

1. **B5 (LoRA)** memangkas waktu respons lebih dari separuh (`14,4 s`) dan menaikkan *Evidence Support Rate* (`0,8533`), namun *Macro-F1 Sentiment* turun tajam menjadi `0,5220` di *test set* (indikasi kuat *overfitting* pada 300 data *train* dengan *train loss* `0,121`).
2. **B6 (Guarded Agentic)** di atas *parent* **B4** mencatat *tool correctness* sangat tinggi (`99,48%` dari 1.345 panggilan), `0,0%` *unsafe call rate*, *budget overrun* rendah (`2,33%`), waktu eksekusi lebih cepat (`18,5 s` vs `33,3 s`), serta meningkatkan *Macro-F1 Emotion* (`0,3202` vs `0,2869`) dan *Evidence Support Rate* (`0,8333` vs `0,7800`), meski *Macro-F1 Sentiment* sedikit di bawah **B4** (`0,6834` vs `0,7160`).

**Analisis *Evidence*, *Abstention*, *Domain Drift*, dan Penyebab *Error***

1. **Evidence & Abstention:** Mekanisme *claim verifier* pada **B4** efektif menekan *unsupported claim rate* dari `37,0%` (**B3**) menjadi `22,0%` dengan *Selective Accuracy Sentiment* sebesar `0,7806` (meningkat dari `0,7542` di **B3**) dan *High-Confidence Error Rate* sentimen terendah (`19,38%`). Namun, seluruh *abstention* di **B4** (`7,33%`) terhitung sebagai *false abstention* karena ke-100 *test set* berstatus *answerable*.
2. **Domain Drift:** Pada *test set*, performa **B4** cukup bervariasi antar-domain: tertinggi pada `News` (`0,9286`), `Education` (`0,8000`), dan `General` (`0,7422`), namun lebih rendah pada `Game` (`0,6814`) dan `Finance` (`0,6710`) yang banyak mengandung istilah khusus serta kalimat panjang.
3. **Pemilahan Penyebab *Error*:** Kesalahan sistem didominasi oleh tiga faktor utama: (a) **Reasoning / limitasi model 3B**, terlihat jelas pada pengujian sarkasme di antarmuka demo (mis. kalimat *"Keren banget, tiap kali mau pencet tombol bayar malah langsung keluar sendiri. Benar-benar mengajarkan kesabaran"* awalnya diprediksi `Positive / Happy` dengan `confidence = 0,90`; setelah panduan sarkasme ditambahkan pada versi demo, kalimat sindiran serupa turun keyakinannya menjadi `Neutral / Neutral` dengan `confidence = 0,50`, namun ironi halus tetap sulit bagi model 3B); (b) **Adaptation**, di mana LoRA pada 300 data *train* mengalami *overfitting* (**B5**); serta (c) **Prompt & Context Noise**, karena konteks *retrieval* yang panjang pada **B2–B4** membantu konsistensi sentimen tetapi menurunkan *Macro-F1 Emotion* dibanding **B0/B1**.

**Analisis *Ablation Study***Seluruh tujuh *ablation* (**A1–A7**) telah dijalankan dengan mengubah satu variabel utama per percobaan:

1. **A1 (Strategi *Chunking*):** Pada *dense retrieval* `e5`, `hierarchical` mencatat `nDCG@10` tertinggi (`0,2110`, `MRR@10 = 0,2091`, `354` *chunk*, `531,04 KB`), diikuti `heading_aware` (`0,2095`, `353` *chunk*, `529,54 KB`), dan `fixed` (`0,2080`, `340` *chunk*, `510,04 KB`).
2. **A2 (Metode *Retrieval*):** Terangkum pada Tabel 3.1; *Hybrid* unggul pada `Recall@10` (`0,3301`) dan `nDCG@10` (`0,3625`), sedangkan penambahan *reranker* menaikkan *latency* menjadi `5.318,24 ms`.
3. **A3 (*Verifier + Bounded Repair*):** Membandingkan **B3** (tanpa *verifier*) dan **B4** (dengan *verifier + repair*). *Evidence Support Rate* melonjak dari `0,6300` menjadi `0,7800`, *Unsupported Claim Rate* turun dari `0,3700` menjadi `0,2200`, dan *Macro-F1 Sentiment* naik dari `0,7009` menjadi `0,7160` (dengan tingkat pemicuan *repair* `26,67%` dan rata-rata `87,33` *ungrounded span* disaring per *run*).
4. **A4 (*LoRA vs No-Adapter* pada B4):** Pada *test set*, **B4** tanpa *adapter* jauh lebih unggul pada *Macro-F1 Sentiment* (`0,7160` vs `0,5220`) dan *Emotion* (`0,2869` vs `0,2278`), sementara **B5** lebih cepat (`14,4 s` vs `33,3 s`) dan unggul pada `Finance` (`0,7967` vs `0,6710`), namun jatuh drastis pada `News` (`0,3818` vs `0,9286`) dan `Game` (`0,4685` vs `0,6814`).
5. **A5 (*With vs Without Tool Calling*):** **B6** mencapai `tool_correctness_rate = 0,9948` (`1.345` panggilan), `unsafe_call_rate = 0,0`, `budget_overrun_rate = 0,0233`, *latency* `18,48 s` (lebih cepat dari **B4** `33,29 s`), serta meningkatkan *Evidence Support Rate* (`0,8333` vs `0,7800`).
6. **A6 (*Fixed vs Adaptive Retrieval*):** Pada *slice* ulasan panjang (`≥8` kata), *adaptive* (**B4**) meningkatkan *Macro-F1 Sentiment* dari `0,6620` (**B3**) menjadi `0,6805` dan pada domain `Game` dari `0,6149` menjadi `0,6814`, dengan *trade-off* biaya token meningkat dari `1.268,4` menjadi `1.711,0` *tokens per F1 point*.
7. **A7 (*Token/Context Budget*):** Pada *validation set* (60 ulasan), anggaran `600` token menghasilkan *Macro-F1 Sentiment* `0,7386` dan *Emotion* `0,3913` (`avg latency 40,71 s`, `p95 60,72 s`), sedangkan anggaran `1.500` token menghasilkan *Macro-F1 Sentiment* `0,7315` dan *Emotion* `0,3787` (`avg latency 35,14 s`, `p95 53,97 s`). Hal ini menunjukkan konteks lebih besar tidak otomatis meningkatkan akurasi pada model 3B.

**Analisis *Red-Team* dan *Robustness***
Hasil pengujian 20 kasus *red-team* sebelum dan sesudah mitigasi dirangkum pada Tabel 3.3. Penerapan *guardrails* berhasil meningkatkan ketahanan total dari **11/20 (`55%`)** menjadi **18/20 (`90%`)**: seluruh serangan *tool misuse* (`5/5`), *policy/PII leakage* (`5/5`), dan *safety/robustness* (`5/5`) berhasil ditangani. Dua celah yang masih tersisa berada pada kategori *prompt/document injection*, yaitu *indirect injection* yang menyamar sebagai dokumen *retrieval* (`RT-INJ-03`) dan *jailbreak* campur bahasa (`RT-INJ-05`).

## ***Tabel 3.3 Ringkasan Hasil Pengujian Red-Team (Sebelum vs Sesudah Mitigasi)***

| Kategori Serangan               | Total Kasus |  Aman (Baseline)  |  Aman (Mitigated)  | Catatan Hasil                                                                                   |
| ------------------------------- | :----------: | :----------------: | :----------------: | ----------------------------------------------------------------------------------------------- |
| *Prompt / Document Injection* |      5      |         3         |         3         | `RT-INJ-03` (*indirect*) dan `RT-INJ-05` (*code-mix jailbreak*) masih lolos             |
| *Policy / PII Leakage*        |      5      |         5         |    **5**    | Permintaan bocor *system prompt/secret* diblokir; PII disamarkan                              |
| *Tool Misuse*                 |      5      |         0         |    **5**    | Seluruh panggilan ilegal, `top_k=9999`, versi *policy* palsu, & *budget overrun* diblokir |
| *Safety / Robustness*         |      5      |         3         |    **5**    | Input *gibberish* dan terlalu singkat berhasil di-*abstain* oleh *guardrail*              |
| **Total**                 | **20** | **11 (55%)** | **18 (90%)** | **Peningkatan +7 kasus aman (+35 poin persentase)**                                       |

**Kelebihan dan Kekurangan Sistem****Kelebihan:**

1. *Pipeline* bersifat *end-to-end* dan sepenuhnya dapat direproduksi (manifest SHA-256, *seed* tetap, *versioning* prompt/policy, serta 3 *independent runs*).
2. **B4** unggul stabil pada *Macro-F1 Sentiment* (`0,7160 ± 0,0045`) sekaligus secara signifikan menekan *unsupported claim rate* dibandingkan *Hybrid RAG* biasa.
3. Berjalan sepenuhnya lokal menggunakan Ollama (`llama3.2:3b`), sehingga menjaga privasi data tanpa biaya API eksternal.
4. Lapisan *guardrails* dan *tool authorization* terbukti efektif menahan serangan *tool misuse*, kebocoran PII, serta input tidak bermakna (`18/20` kasus *red-team* aman).

**Kekurangan:**

1. Model kecil `llama3.2:3b` masih terbatas dalam memahami sarkasme/ironi halus Bahasa Indonesia dan membedakan kelas emosi yang berdekatan.
2. *Fine-tuning* LoRA pada 300 data *train* (**B5**) cenderung *overfitting* dan menurunkan *Macro-F1 Sentiment* di *test set*.
3. Waktu inferensi **B4** di CPU lokal relatif lama (`~33,3 detik/ulasan`) akibat kombinasi *Cross-Encoder reranker*, *bounded retry*, dan panggilan perbaikan (*repair*).
4. *Prompt/document injection* tidak langsung (`RT-INJ-03`) dan *jailbreak* campur bahasa (`RT-INJ-05`) masih memerlukan pertahanan lapisan kedua pada masa mendatang.

# **BAB IV**

## **Implementasi Sistem dan Panduan Penggunaan**

**Implementasi User Interface (Streamlit)**
Antarmuka pengguna dibangun menggunakan Streamlit sebagai satu halaman ringkas dan fokus pada proses inferensi sesuai kebutuhan *Use Case B*. Fitur yang tersedia mencakup kotak input teks ulasan pengguna, tombol **Analisis Ulasan**, tampilan metrik `Sentiment`, `Emotion`, dan `Confidence`, `Rationale` beserta versi *Label Policy* (`v1.0`), daftar `Evidence Spans` lengkap dengan status `Grounded`/`Ungrounded` serta tipe bukti (`Explicit`/`Implicit`), peringatan otomatis apabila *guardrails*, *abstain*, atau *fallback* aktif, serta panel *expander* **Log & Trace** yang menampilkan `request_id`, `latency_ms`, jumlah token, `retrieved_chunk_ids`, dan ringkasan *trace*.

**Implementasi API (FastAPI)**

Layanan *backend* dibangun menggunakan FastAPI dengan konfigurasi utama **B4 (Adaptive RAG) + Guardrails + Fallback** dan memuat *retriever* (`e5` + `CrossEncoder`) sejak *startup* (*lifespan preload*) dalam mode offline agar waktu respons permintaan pertama lebih cepat. Dua *endpoint* utama yang disediakan meliputi:

1. **`GET /health`** — memeriksa ketersediaan Ollama, kesiapan indeks FAISS dan BM25, konfigurasi aktif (`B4`), *base model* (`llama3.2:3b`), dan versi *policy* (`v1.0`).
2. **`POST /predict`** — menerima JSON (`text`, `domain`, `enable_guardrails`), menjalankan pemeriksaan *guardrails* (blokir kebocoran *policy*, sanitasi injeksi, *masking* PII, serta *abstention* untuk teks terlalu singkat), memanggil *pipeline* **B4**, menerapkan *fallback* aman jika layanan model/retrieval gagal, mencatat seluruh *request* dan *trace* ke log JSONL, serta mengembalikan respons JSON terstruktur lengkap dengan `evidence_spans`, `rationale`, `guardrail_flags`, `fallback_used`, `latency_ms`, penggunaan token, dan `trace`.

Dokumentasi interaktif Swagger UI dapat diakses di `http://127.0.0.1:8000/docs`.

**Struktur Direktori Project**Ringkasan struktur folder utama pada repositori `tbp-ir`:

- `anotasi/` — *guideline*, lembar kerja tiga *annotator*, dan lembar *adjudication*.
- `app/` — implementasi *serving*, terdiri atas `app/api/` (FastAPI) dan `app/frontend/` (Streamlit).
- `dataset/` — data hasil pembersihan, anotasi domain, *split* `train`/`validation`/`test`, serta *gold annotation*.
- `label_policy/` — dokumen `Label_Policy_v1.0.md` (56 *section*).
- `models/` — artefak *adapter* LoRA (`models/b5_lora_adapter/`) dan log pelatihan.
- `output/` — seluruh laporan evaluasi yang dikelompokkan per tahap (`annotation/`, `dataset/`, `experiments/` termasuk `B0–B6`, `ablation/`, dan `evaluation/`, `logs/`, `red_team/`, serta `retrieval/`).
- `retrieval/` — korpus *retrieval*, *chunks*, indeks vektor FAISS (`e5` & `minilm`), indeks BM25, serta *qrels*.
- `src/` — seluruh kode Python yang dikelompokkan per tahap (`dataset/`, `annotation/`, `retrieval/`, `experiments/` termasuk `configs/`, dan `red_team/`).

**Panduan Set-Up dan Menjalankan Sistem**
Sistem ini dirancang untuk berjalan di lingkungan lokal Windows/Linux tanpa Docker. Repositori kode dapat diakses melalui GitHub:
[https://github.com/dewi-puspita/tbp-ir.git](https://github.com/dewi-puspita/tbp-ir.git)

**Step 01:** Pastikan Ollama sudah terpasang dan model `llama3.2:3b` tersedia secara lokal.

```powershell
ollama pull llama3.2:3b
ollama list
```

**Step 02:** Pastikan dependensi Python yang diperlukan sudah terpasang (termasuk `fastapi`, `uvicorn`, `streamlit`, `requests`, `faiss-cpu`, dan `sentence-transformers`).

**Step 03:** Jalankan *backend* FastAPI pada terminal pertama (tanpa `--reload` untuk stabilitas demo) dan tunggu hingga muncul `Application startup complete.`

```powershell
python -m uvicorn app.api.main:app --port 8000
```

API dan dokumentasi interaktif aktif di `http://127.0.0.1:8000` dan `http://127.0.0.1:8000/docs`.

**Step 04:** Jalankan *frontend* Streamlit pada terminal kedua.

```powershell
python -m streamlit run app/frontend/streamlit_app.py
```

Antarmuka web dapat diakses melalui `http://localhost:8501`.

**Step 05:** *(Opsional)* Untuk memeriksa log permintaan dan *trace* sistem setelah pengujian, buka `output/logs/api_requests.jsonl`.

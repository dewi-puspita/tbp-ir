# Evidence-Aware Sentiment & Emotion Classification (Use Case B — TBP IR)

Proyek ini adalah sistem klasifikasi **sentimen dan emosi** ulasan aplikasi seluler berbahasa Indonesia berbasis *Large Language Model* (`Llama-3.2-3B-Instruct` via Ollama) dan *Retrieval-Augmented Generation* (RAG). Sistem menghasilkan label sentimen dan emosi, skor *confidence*, *evidence span* yang terverifikasi pada teks asli, *rationale*, versi *Label Policy*, mekanisme *abstention*, serta lapisan *guardrails* dan *fallback*.

## 📂 Struktur Direktori Proyek

- `app/`: Implementasi *serving* lokal (FastAPI + Streamlit).
  - `api/main.py`: Entry point server FastAPI (`GET /health`, `POST /predict`) berbasis **B4 (Adaptive RAG) + Guardrails + Fallback** dengan *preload* model di awal dan pencatatan log JSONL.
  - `api/schemas.py`: Skema *request* dan *response* API.
  - `frontend/streamlit_app.py`: Antarmuka web interaktif Streamlit untuk menguji klasifikasi dan melihat *evidence spans*, *rationale*, serta *trace*.
- `src/`: Seluruh kode sumber Python yang dikelompokkan berdasarkan tahapan.
  - `dataset/`: Inspeksi, pembersihan, pelabelan domain *hybrid*, dan *stratified split* (`inspect_dataset.py`, `clean_dataset.py`, `annotate_domains.py`, `split_dataset.py`).
  - `annotation/`: Evaluasi kesepakatan antar-*annotator* (*Fleiss' Kappa*, *pairwise span F1*, *adjudication*) pada `evaluate_agreement.py` serta utilitas anotasi `llm_blind_annotate.py`.
  - `retrieval/`: *Chunking*, pembangunan indeks FAISS & BM25, *hybrid retriever* + *reranker*, *context formatter*, pembuatan *qrels*, dan evaluasi *retrieval*.
  - `experiments/`: Runner eksperimen **B0–B6** (`run_experiment.py`), *prompt registry* (`prompts.py`), backend Ollama (`llm_backend.py`), *adapter* *retrieval* (`retrieval_adapter.py`), *tool calling* **B6** (`agent_tools.py`), *training* LoRA **B5** (`train_lora_b5.py`), skrip evaluasi (`evaluate_runs.py`, `evaluate_fase5_full.py`), skrip *ablation* **A1–A7**, serta konfigurasi di `configs/experiment_config.json`.
  - `red_team/`: Modul *guardrails* (`guardrails.py`), 20 kasus uji *red-team* (`red_team_suite.json`), dan runner pengujian sebelum/sesudah mitigasi (`run_red_team.py`).
- `dataset/`: Dataset bersih, hasil anotasi domain, *split* `train.csv` (300), `validation.csv` (60), `test.csv` (100), dan *gold annotation*.
- `anotasi/`: Panduan anotasi, lembar kerja *annotator*, dan `adjudication_sheet.xlsx`.
- `label_policy/`: Dokumen `Label_Policy_v1.0.md` (56 *section*).
- `retrieval/`: Korpus *retrieval* (301 dokumen), *chunks*, indeks vektor FAISS (`e5` & `minilm`), indeks BM25, dan *qrels*.
- `models/`: Artefak *adapter* LoRA untuk **B5** (`models/b5_lora_adapter/`) dan log pelatihan.
- `output/`: Seluruh hasil evaluasi, log eksperimen **B0–B6**, *ablation* **A1–A7**, *red-team*, dan log API (`output/logs/api_requests.jsonl`).

## 🚀 Panduan Ringkas Cara Menjalankan Aplikasi

### 1. Persiapan Model Lokal (Ollama)

Pastikan Ollama sudah terpasang dan model `llama3.2:3b` sudah diunduh:

```powershell
ollama pull llama3.2:3b
ollama list
```

### 2. Setup Dependensi Python

Pastikan dependensi berikut sudah terpasang di environment Python yang sama:

```powershell
pip install fastapi uvicorn streamlit requests faiss-cpu sentence-transformers rank-bm25 openpyxl
```

### 3. Jalankan Backend (FastAPI)

Buka terminal pertama di root proyek, lalu jalankan:

```powershell
python -m uvicorn app.api.main:app --port 8000
```

Tunggu hingga muncul `Application startup complete.` Server API dan Swagger UI aktif di `http://127.0.0.1:8000/docs`.

### 4. Jalankan Frontend (Streamlit)

Buka terminal kedua di root proyek, lalu jalankan:

```powershell
python -m streamlit run app/frontend/streamlit_app.py
```

Antarmuka web dapat diakses melalui `http://localhost:8501`.

### 5. Jalankan Evaluasi & Pengujian

Untuk mereproduksi laporan evaluasi eksperimen, *ablation*, dan pengujian *red-team*:

```powershell
# Evaluasi ringkasan B0-B6 (test set)
python src/experiments/evaluate_runs.py --split test

# Evaluasi lengkap Fase 5 (klasifikasi, retrieval per config, abstention/uncertainty)
python src/experiments/evaluate_fase5_full.py

# Pengujian red-team (baseline & mitigated)
python src/red_team/run_red_team.py --mode baseline
python src/red_team/run_red_team.py --mode mitigated
```

Seluruh hasil evaluasi tersimpan rapi di dalam folder `output/`.

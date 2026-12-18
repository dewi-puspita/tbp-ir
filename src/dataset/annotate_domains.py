# Domain Annotation
"""
Fase 1 - Step 4: Domain Discovery & Hybrid Domain Annotation

Menggabungkan:
- Tahap 4A (Discovery): Analisis top unigram/bigram & klaster topik TF-IDF.
- Tahap 4B (Annotation): Pelabelan domain hybrid pada seluruh dataset bersih (21.514 baris):
  1. Layer 1: Keyword / Regex matching berbasis temuan discovery.
  2. Layer 2: TF-IDF Centroid Similarity untuk ulasan >= 8 kata yang belum tertangkap keyword.
  3. Layer 3: Fallback ke 'General' untuk ulasan generik/pendek tanpa konteks domain.

Output:
- output/domain_discovery_report.json
- dataset/processed/annotated_dataset.csv
- output/domain_distribution_report.json
- output/domain_validation_sample.csv (100 sampel terstratifikasi; tidak ditimpa jika sudah diisi)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CLEANED_DATASET_PATH = Path("dataset") / "processed" / "cleaned_dataset.csv"
DISCOVERY_REPORT_PATH = Path("output") / "domain_discovery_report.json"
ANNOTATED_DATASET_PATH = Path("dataset") / "processed" / "annotated_dataset.csv"
DOMAIN_REPORT_PATH = Path("output") / "domain_distribution_report.json"
VALIDATION_SAMPLE_PATH = Path("output") / "domain_validation_sample.csv"

# Stopword umum ulasan aplikasi Indonesia (non-domain) untuk tahap discovery
GENERIC_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "nya", "yg", "ga", "gak", "nggak",
    "gk", "tidak", "tak", "aja", "saja", "ada", "untuk", "buat", "kalau", "kalo", "kl",
    "bisa", "udah", "sudah", "sdh", "belum", "blm", "lagi", "lg", "sama", "sma", "dengan",
    "dgn", "atau", "tapi", "tp", "tetapi", "karena", "krn", "jadi", "jdi", "apa", "kenapa",
    "knp", "kok", "sih", "deh", "dong", "nih", "lah", "kah", "pun", "juga", "jg", "masih",
    "msh", "banget", "bgt", "sekali", "sangat", "terlalu", "lebih", "kurang", "banyak",
    "semua", "tiap", "setiap", "pas", "saat", "waktu", "mau", "ingin", "harap",
    "tolong", "tlong", "mohon", "min", "mimin", "admin", "saya", "aku", "sy", "gw", "gue",
    "kamu", "kalian", "kita", "dia", "mereka", "ya", "yah", "iya", "ok", "oke",
    "bagus", "baik", "keren", "mantap", "mantul", "jelek", "buruk", "parah", "aneh",
    "susah", "sulit", "enak", "nyaman", "seru", "asik", "asyik", "kecewa", "kesal",
    "bikin", "kasih", "kasi", "beri", "coba", "pakai", "pake", "guna", "gunakan", "aplikasi",
    "apk", "app", "bintang", "star", "download", "unduh", "update", "up",
    "versi", "baru", "lama", "terus", "trus", "trs", "selalu", "sering", "kadang", "malah",
    "padahal", "pdhl", "cuma", "cm", "hanya", "biar", "supaya", "agar", "pada", "dalam",
    "akan", "harus", "boleh", "jangan", "jgn", "bukan", "bkn", "udh", "dah", "dr",
    "dri", "utk", "u", "si", "seperti", "sprti", "spt", "kayak", "kyk", "gini", "gitu",
    "begitu", "begini", "sekarang", "skrg", "nanti", "ntar", "tadi", "kemarin", "dulu",
    "pernah", "paling", "cukup", "agak", "lumayan", "bener", "benar", "betul", "salah",
    "punya", "pny", "dapet", "dapat", "dpt", "masuk", "keluar", "buka", "bukanya", "hp",
    "android", "error", "eror", "bug", "lemot", "lag", "ngelag", "loading", "iklan",
    "ads", "sinyal", "jaringan", "koneksi", "offline", "online", "akun", "login",
    "gratis", "bayar", "mahal", "murah", "data", "kuota", "memori", "ram", "gb", "mb",
    "1", "2", "3", "4", "5", "10", "the", "and", "to", "is", "it", "for", "of", "in", "this",
}

SPECIFIC_DOMAINS = ["Game", "Finance", "News", "Education"]

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "Game": [
        "game", "gamenya", "gem", "geme", "mabar", "narik", "bus", "bussid",
        "simulator", "map", "mod", "grafik", "livery", "klakson", "telolet",
        "supir", "sopir", "traffic", "traffik", "pejalan kaki", "lampu merah",
        "terminal", "level", "main bareng", "mode pariwisata", "mode narik",
        "mode mabar", "main game", "player", "multiplayer", "gameplay",
        "setir", "stir", "kendaraan", "truk", "mobil", "bis", "jalan tol",
        "rute", "spion", "strobo", "bensin", "penumpang", "pariwisata",
        "gme", "ratangga", "moda raya terpadu", "lintas rel terpadu",
    ],
    "Finance": [
        "transfer", "oy", "uang", "duit", "saldo", "bank", "rekening",
        "transaksi", "pulsa", "virtual account", "biaya admin", "biaya transfer",
        "kirim uang", "pengiriman uang", "tarik tunai", "top up", "topup",
        "redeem", "redem", "kode unik", "debit", "kartu", "e-wallet", "ewallet",
        "dompet", "dana", "ovo", "gopay", "bca", "bri", "bni", "mandiri",
        "crypto", "market", "trading", "coin", "saham", "investasi",
        "pinjaman", "tagihan", "bayar tagihan", "cashback", "promo", "atm",
    ],
    "News": [
        "berita", "beritanya", "hoax", "hoaks", "jurnalis", "media", "artikel",
        "redaksi", "pemerintah", "presiden", "jokowi", "menteri", "dpr",
        "politik", "pilpres", "pemilu", "hukum", "polisi", "kpk", "korupsi",
        "headline", "kabar", "warta", "liputan", "cnn", "kompas", "detik",
        "tribun", "wartawan", "pers", "isu", "netralitas", "fakta",
    ],
    "Education": [
        "kbbi", "kamus", "lema", "kosakata", "kosa kata", "arti kata",
        "kata baku", "antonim", "sinonim", "ejaan", "eyd", "puebi",
        "tata bahasa", "bahasa indonesia", "pelajar", "mahasiswa", "belajar",
        "sekolah", "kuliah", "materi", "soal", "ujian", "tugas", "istilah",
        "definisi", "makna kata", "edukasi", "pelajaran", "matematika",
        "bahasa inggris", "literasi", "kamusnya",
        "b.indonesia", "b.indo", "abjad", "alfabet", "kemendikbud", "tesaurus",
        "buku",
    ],
}

DOMAIN_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    domain: [
        (kw, re.compile(rf"(?<!\w){re.escape(kw)}(?!\w)", flags=re.IGNORECASE))
        for kw in keywords
    ]
    for domain, keywords in DOMAIN_KEYWORDS.items()
}


def _tokenize_simple(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens >= 2 chars excluding generic stopwords."""
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [t for t in tokens if t not in GENERIC_STOPWORDS and not t.isdigit()]


def discover_domains(
    df: pd.DataFrame,
    input_csv: Path,
    output_json: Path = DISCOVERY_REPORT_PATH,
    n_clusters: int = 12,
    top_n_terms: int = 15,
    samples_per_cluster: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run TF-IDF keyword frequency and MiniBatchKMeans clustering for domain discovery."""
    texts = df["content"].fillna("").astype(str).tolist()

    unigram_counter: Counter[str] = Counter()
    bigram_counter: Counter[str] = Counter()
    for text in texts:
        toks = _tokenize_simple(text)
        unigram_counter.update(toks)
        if len(toks) >= 2:
            bigram_counter.update(f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1))

    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        stop_words=list(GENERIC_STOPWORDS),
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.5,
        max_features=8000,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        batch_size=1024,
        n_init=5,
    )
    cluster_labels = kmeans.fit_predict(tfidf_matrix)
    distances = kmeans.transform(tfidf_matrix)

    clusters_summary: list[dict[str, Any]] = []
    for cid in range(n_clusters):
        mask = cluster_labels == cid
        size = int(mask.sum())
        center = kmeans.cluster_centers_[cid]
        top_idx = center.argsort()[::-1][:top_n_terms]
        top_terms = [
            {"term": str(feature_names[i]), "weight": round(float(center[i]), 4)}
            for i in top_idx
            if center[i] > 0
        ]

        cluster_indices = np.where(mask)[0]
        samples: list[dict[str, Any]] = []
        if len(cluster_indices) > 0:
            nearest_order = cluster_indices[np.argsort(distances[cluster_indices, cid])]
            seen_texts: set[str] = set()
            for idx in nearest_order:
                txt = str(df.at[idx, "content"])
                if txt not in seen_texts:
                    seen_texts.add(txt)
                    samples.append(
                        {
                            "content_id": str(df.at[idx, "content_id"]),
                            "Sentiment": str(df.at[idx, "Sentiment"]),
                            "Emotion": str(df.at[idx, "Emotion"]),
                            "content": txt[:250],
                        }
                    )
                if len(samples) >= samples_per_cluster:
                    break

        clusters_summary.append(
            {
                "cluster_id": cid,
                "row_count": size,
                "percentage": round(size / len(df) * 100, 2),
                "top_terms": top_terms,
                "representative_samples": samples,
            }
        )

    clusters_summary.sort(key=lambda x: x["row_count"], reverse=True)

    report: dict[str, Any] = {
        "input_file": str(input_csv).replace("\\", "/"),
        "total_rows": len(df),
        "n_clusters": n_clusters,
        "top_unigrams": [
            {"term": term, "count": int(cnt)} for term, cnt in unigram_counter.most_common(50)
        ],
        "top_bigrams": [
            {"term": term, "count": int(cnt)} for term, cnt in bigram_counter.most_common(40)
        ],
        "clusters": clusters_summary,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def _match_keywords(text: str) -> tuple[str | None, float]:
    """Return best-matching domain via keyword hits and confidence score."""
    hits_per_domain: dict[str, list[str]] = {}
    for domain, patterns in DOMAIN_PATTERNS.items():
        matched = [kw for kw, pat in patterns if pat.search(text)]
        if matched:
            hits_per_domain[domain] = matched

    if not hits_per_domain:
        return None, 0.0

    best_domain = max(
        hits_per_domain.keys(),
        key=lambda d: (len(hits_per_domain[d]), -SPECIFIC_DOMAINS.index(d)),
    )
    confidence = min(1.0, 0.65 + 0.1 * len(hits_per_domain[best_domain]))
    return best_domain, round(confidence, 4)


def annotate_domains(
    df: pd.DataFrame,
    input_csv: Path,
    output_csv: Path = ANNOTATED_DATASET_PATH,
    report_json: Path = DOMAIN_REPORT_PATH,
    sample_csv: Path = VALIDATION_SAMPLE_PATH,
    sim_threshold: float = 0.28,
    sim_margin: float = 0.05,
    min_words_for_sim: int = 8,
    sample_per_domain: int = 20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run hybrid domain annotation and export annotated dataset + report + validation sample."""
    df = df.copy()
    texts = df["content"].fillna("").astype(str).tolist()

    # Layer 1: Keyword / Regex Matching
    domains: list[str] = []
    methods: list[str] = []
    confidences: list[float] = []

    for text in texts:
        dom, conf = _match_keywords(text)
        if dom is not None:
            domains.append(dom)
            methods.append("keyword")
            confidences.append(conf)
        else:
            domains.append("General")
            methods.append("general_fallback")
            confidences.append(0.5)

    # Layer 2: TF-IDF Centroid Similarity untuk sisa ulasan >= min_words_for_sim
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.6,
        max_features=10000,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)

    centroids = []
    valid_centroid_domains: list[str] = []
    domain_arr = np.array(domains)
    for dom in SPECIFIC_DOMAINS:
        idx = np.where(domain_arr == dom)[0]
        if len(idx) > 0:
            centroid = np.asarray(tfidf_matrix[idx].mean(axis=0)).ravel()
            centroids.append(centroid)
            valid_centroid_domains.append(dom)

    if centroids:
        centroid_matrix = np.vstack(centroids)
        fallback_indices = [
            i for i, m in enumerate(methods)
            if m == "general_fallback" and len(texts[i].split()) >= min_words_for_sim
        ]
        if fallback_indices:
            sims = cosine_similarity(tfidf_matrix[fallback_indices], centroid_matrix)
            for row_pos, orig_idx in enumerate(fallback_indices):
                row_sims = sims[row_pos]
                sorted_idx = np.argsort(row_sims)[::-1]
                top_score = float(row_sims[sorted_idx[0]])
                second_score = float(row_sims[sorted_idx[1]]) if len(sorted_idx) > 1 else 0.0
                if top_score >= sim_threshold and (top_score - second_score) >= sim_margin:
                    domains[orig_idx] = valid_centroid_domains[int(sorted_idx[0])]
                    methods[orig_idx] = "tfidf_centroid"
                    confidences[orig_idx] = round(min(0.85, top_score + 0.35), 4)

    df["domain"] = domains
    df["domain_method"] = methods
    df["domain_confidence"] = confidences

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    # Buat sampel validasi manusia (terstratifikasi per domain),
    # jangan timpa jika user sudah mengisi human_domain.
    should_write_sample = True
    if sample_csv.exists():
        existing_sample = pd.read_csv(sample_csv, encoding="utf-8")
        if "human_domain" in existing_sample.columns and existing_sample["human_domain"].notna().any():
            should_write_sample = False

    if should_write_sample:
        sample_frames = []
        for dom in SPECIFIC_DOMAINS + ["General"]:
            sub = df[df["domain"] == dom]
            n_take = min(sample_per_domain, len(sub))
            if n_take > 0:
                sample_frames.append(sub.sample(n=n_take, random_state=random_state))
        df_sample = pd.concat(sample_frames, ignore_index=True)
        df_sample["human_domain"] = ""
        df_sample["is_correct"] = ""
        df_sample["notes"] = ""
        sample_csv.parent.mkdir(parents=True, exist_ok=True)
        df_sample.to_csv(sample_csv, index=False, encoding="utf-8")

    domain_counts = {str(k): int(v) for k, v in df["domain"].value_counts().items()}
    method_counts = {str(k): int(v) for k, v in df["domain_method"].value_counts().items()}
    cross_sentiment = {
        str(dom): {str(s): int(c) for s, c in grp.items()}
        for dom, grp in df.groupby("domain")["Sentiment"].value_counts().groupby(level=0)
    }
    cross_emotion = {
        str(dom): {str(e): int(c) for e, c in grp.items()}
        for dom, grp in df.groupby("domain")["Emotion"].value_counts().groupby(level=0)
    }

    report: dict[str, Any] = {
        "input_file": str(input_csv).replace("\\", "/"),
        "output_file": str(output_csv).replace("\\", "/"),
        "validation_sample_file": str(sample_csv).replace("\\", "/"),
        "total_rows": len(df),
        "domain_distribution": domain_counts,
        "domain_percentage": {
            k: round(v / len(df) * 100, 2) for k, v in domain_counts.items()
        },
        "annotation_method_distribution": method_counts,
        "domain_by_sentiment": cross_sentiment,
        "domain_by_emotion": cross_emotion,
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fase 1 - Step 4: Domain Discovery (4A) & Hybrid Domain Annotation (4B)"
    )
    parser.add_argument(
        "--discover-only",
        action="store_true",
        help="Jalankan tahap 4A (discovery) saja tanpa membuat annotated_dataset.csv.",
    )
    args = parser.parse_args()

    if not CLEANED_DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset bersih tidak ditemukan di: {CLEANED_DATASET_PATH}")

    df_clean = pd.read_csv(CLEANED_DATASET_PATH, encoding="utf-8")

    discovery = discover_domains(df_clean, CLEANED_DATASET_PATH)
    print("=== Step 4A: Domain Discovery Selesai ===")
    print("Top 10 Unigrams:", ", ".join(f"{x['term']}({x['count']})" for x in discovery["top_unigrams"][:10]))
    print(f"Laporan discovery : {DISCOVERY_REPORT_PATH}")

    if args.discover_only:
        return

    report = annotate_domains(df_clean, CLEANED_DATASET_PATH)
    print("\n=== Step 4B: Hybrid Domain Annotation Selesai ===")
    print(f"Total baris       : {report['total_rows']}")
    for dom, cnt in report["domain_distribution"].items():
        print(f"  - {dom:<10}: {cnt} ({report['domain_percentage'][dom]}%)")
    print(f"Metode anotasi    : {report['annotation_method_distribution']}")
    print(f"Dataset output    : {report['output_file']}")
    print(f"Laporan distribusi: {DOMAIN_REPORT_PATH}")


if __name__ == "__main__":
    main()

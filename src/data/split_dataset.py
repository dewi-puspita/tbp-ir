# Split Dataset (Stratified Sampling)
"""
Fase 1 - Step 5 & 6: Pembagian Dataset (460 Data) & Stratified Sampling

Membagi dataset beranotasi (dataset/processed/annotated_dataset.csv) menjadi:
- dataset/train.csv       (300 data — corpus utama retrieval & training)
- dataset/validation.csv  (60 data  — pemilihan konfigurasi & parameter)
- dataset/test.csv        (100 data — benchmark akhir yang dikunci / locked)

Stratifikasi dilakukan berdasarkan kombinasi (Sentiment, Emotion, domain)
menggunakan Largest Remainder Method (Hamilton apportionment), disertai
pengecekan dedup & near-duplicate lintas split (TF-IDF cosine >= 0.90) serta
pembuatan manifest SHA-256.

Output:
- dataset/train.csv
- dataset/validation.csv
- dataset/test.csv
- output/sampling_report.csv
- output/split_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ANNOTATED_DATASET_PATH = Path("dataset") / "processed" / "annotated_dataset.csv"
TRAIN_PATH = Path("dataset") / "train.csv"
VALIDATION_PATH = Path("dataset") / "validation.csv"
TEST_PATH = Path("dataset") / "test.csv"
SAMPLING_REPORT_PATH = Path("output") / "sampling_report.csv"
SPLIT_MANIFEST_PATH = Path("output") / "split_manifest.json"

SPLIT_SIZES = {"train": 300, "validation": 60, "test": 100}
STRATA_COLS = ["Sentiment", "Emotion", "domain"]
CORE_COLS = ["content_id", "content", "Sentiment", "Emotion", "domain"]
NEAR_DUP_THRESHOLD = 0.90


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(text: str) -> str:
    """Normalize text for exact/near-duplicate checking."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _hamilton_apportion(counts: pd.Series, target_total: int) -> pd.Series:
    """Allocate integer counts summing to target_total proportionally (Hamilton method)."""
    total = counts.sum()
    if total == 0:
        return pd.Series(0, index=counts.index, dtype=int)
    exact = counts * (target_total / total)
    floored = np.floor(exact).astype(int)
    remainder = exact - floored
    deficit = int(target_total - floored.sum())
    if deficit > 0:
        top_keys = remainder.sort_values(ascending=False).index[:deficit]
        floored.loc[top_keys] += 1
    return floored


def _ensure_min_pair_coverage(
    alloc: pd.Series,
    pair_counts: pd.Series,
) -> pd.Series:
    """Ensure every (Sentiment, Emotion) pair gets at least 1 row when possible."""
    alloc = alloc.copy()
    pairs = alloc.index.droplevel("domain").unique()
    for s, e in pairs:
        sub_idx = [idx for idx in alloc.index if idx[0] == s and idx[1] == e]
        if alloc.loc[sub_idx].sum() == 0:
            # Take 1 from the largest allocated stratum and give to the largest available stratum in this pair
            best_target = max(sub_idx, key=lambda idx: pair_counts.loc[idx])
            donor = alloc.idxmax()
            if alloc.loc[donor] > 1:
                alloc.loc[donor] -= 1
                alloc.loc[best_target] += 1
    return alloc


def _find_cross_split_near_dups(
    df_splits: dict[str, pd.DataFrame],
    threshold: float = NEAR_DUP_THRESHOLD,
) -> list[dict[str, Any]]:
    """Detect cross-split pairs with normalized exact match or TF-IDF cosine >= threshold."""
    combined = pd.concat(
        [df.assign(_split=name) for name, df in df_splits.items()],
        ignore_index=True,
    )
    texts = combined["content"].astype(str).tolist()
    norm_texts = [_normalize_text(t) for t in texts]

    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
    tfidf = vectorizer.fit_transform(texts)
    sim_matrix = cosine_similarity(tfidf)

    near_dups: list[dict[str, Any]] = []
    n = len(combined)
    for i in range(n):
        for j in range(i + 1, n):
            if combined.at[i, "_split"] == combined.at[j, "_split"]:
                continue
            cos_sim = float(sim_matrix[i, j])
            exact_norm = norm_texts[i] == norm_texts[j] and norm_texts[i] != ""
            if exact_norm or cos_sim >= threshold:
                near_dups.append(
                    {
                        "split_a": str(combined.at[i, "_split"]),
                        "id_a": str(combined.at[i, "content_id"]),
                        "split_b": str(combined.at[j, "_split"]),
                        "id_b": str(combined.at[j, "content_id"]),
                        "cosine_sim": round(cos_sim, 4),
                        "exact_normalized_match": exact_norm,
                    }
                )
    return near_dups


def split_dataset(
    input_csv: Path = ANNOTATED_DATASET_PATH,
    train_csv: Path = TRAIN_PATH,
    val_csv: Path = VALIDATION_PATH,
    test_csv: Path = TEST_PATH,
    report_csv: Path = SAMPLING_REPORT_PATH,
    manifest_json: Path = SPLIT_MANIFEST_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Perform stratified sampling into train (300), validation (60), and test (100)."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Dataset beranotasi tidak ditemukan di: {input_csv}")

    df = pd.read_csv(input_csv, encoding="utf-8")
    df["_norm_text"] = df["content"].astype(str).apply(_normalize_text)

    # Deduplikasi teks ternormalisasi pada pool kandidat agar tidak ada near-duplicate identik
    df_pool = df.drop_duplicates(subset=["_norm_text"], keep="first").copy()

    strata_counts = df_pool.groupby(STRATA_COLS).size()

    # Alokasi kuota berurutan: test (100), validation (60), train (300)
    alloc_test = _ensure_min_pair_coverage(
        _hamilton_apportion(strata_counts, SPLIT_SIZES["test"]), strata_counts
    )
    remaining_after_test = strata_counts - alloc_test
    alloc_val = _ensure_min_pair_coverage(
        _hamilton_apportion(remaining_after_test, SPLIT_SIZES["validation"]), remaining_after_test
    )
    remaining_after_val = remaining_after_test - alloc_val
    alloc_train = _ensure_min_pair_coverage(
        _hamilton_apportion(remaining_after_val, SPLIT_SIZES["train"]), remaining_after_val
    )

    rng = np.random.default_rng(random_state)
    used_ids: set[str] = set()
    split_frames: dict[str, pd.DataFrame] = {}

    for split_name, alloc in [("test", alloc_test), ("validation", alloc_val), ("train", alloc_train)]:
        chosen_parts = []
        for stratum_key, n_take in alloc.items():
            if n_take <= 0:
                continue
            s_val, e_val, d_val = stratum_key
            candidates = df_pool[
                (df_pool["Sentiment"] == s_val)
                & (df_pool["Emotion"] == e_val)
                & (df_pool["domain"] == d_val)
                & (~df_pool["content_id"].isin(used_ids))
            ]
            seed_val = int(rng.integers(0, 1_000_000))
            sampled = candidates.sample(n=int(n_take), random_state=seed_val)
            used_ids.update(sampled["content_id"].tolist())
            chosen_parts.append(sampled[CORE_COLS])

        split_df = pd.concat(chosen_parts, ignore_index=True)
        split_df = split_df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
        split_frames[split_name] = split_df

    # Cek dan ganti jika ada near-duplicate lintas split (TF-IDF cosine >= 0.90)
    near_dups = _find_cross_split_near_dups(split_frames, threshold=NEAR_DUP_THRESHOLD)
    if near_dups:
        # Ganti item dari split selain 'test' (utamakan jaga test tetap stabil)
        for dup in near_dups:
            target_split = dup["split_b"] if dup["split_a"] == "test" else dup["split_a"]
            target_id = dup["id_b"] if dup["split_a"] == "test" else dup["id_a"]
            target_df = split_frames[target_split]
            row_match = target_df[target_df["content_id"] == target_id]
            if row_match.empty:
                continue
            r = row_match.iloc[0]
            repl_pool = df_pool[
                (df_pool["Sentiment"] == r["Sentiment"])
                & (df_pool["Emotion"] == r["Emotion"])
                & (df_pool["domain"] == r["domain"])
                & (~df_pool["content_id"].isin(used_ids))
            ]
            if not repl_pool.empty:
                repl = repl_pool.sample(n=1, random_state=random_state)
                used_ids.update(repl["content_id"].tolist())
                idx_to_replace = row_match.index[0]
                for col in CORE_COLS:
                    split_frames[target_split].at[idx_to_replace, col] = repl.iloc[0][col]
        near_dups = _find_cross_split_near_dups(split_frames, threshold=NEAR_DUP_THRESHOLD)

    # Simpan train.csv, validation.csv, test.csv
    for path, name in [(train_csv, "train"), (val_csv, "validation"), (test_csv, "test")]:
        path.parent.mkdir(parents=True, exist_ok=True)
        split_frames[name].to_csv(path, index=False, encoding="utf-8")

    # Buat sampling_report.csv
    sample_460 = pd.concat(split_frames.values(), ignore_index=True)
    report_rows: list[dict[str, Any]] = []
    full_strata = df.groupby(STRATA_COLS).size()
    sample_strata = sample_460.groupby(STRATA_COLS).size()
    train_strata = split_frames["train"].groupby(STRATA_COLS).size()
    val_strata = split_frames["validation"].groupby(STRATA_COLS).size()
    test_strata = split_frames["test"].groupby(STRATA_COLS).size()

    for key in full_strata.index:
        s_val, e_val, d_val = key
        full_cnt = int(full_strata.get(key, 0))
        smp_cnt = int(sample_strata.get(key, 0))
        tr_cnt = int(train_strata.get(key, 0))
        va_cnt = int(val_strata.get(key, 0))
        te_cnt = int(test_strata.get(key, 0))
        report_rows.append(
            {
                "Sentiment": s_val,
                "Emotion": e_val,
                "domain": d_val,
                "full_count": full_cnt,
                "full_pct": round(full_cnt / len(df) * 100, 2),
                "sample_460_count": smp_cnt,
                "sample_460_pct": round(smp_cnt / len(sample_460) * 100, 2),
                "train_300_count": tr_cnt,
                "validation_60_count": va_cnt,
                "test_100_count": te_cnt,
            }
        )

    report_df = pd.DataFrame(report_rows)
    report_csv.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(report_csv, index=False, encoding="utf-8")

    # Simpan manifest SHA-256 & hasil cek kebocoran
    manifest: dict[str, Any] = {
        "random_state": random_state,
        "stratified_by": STRATA_COLS,
        "split_sizes": {k: len(v) for k, v in split_frames.items()},
        "total_sampled": len(sample_460),
        "near_duplicate_threshold": NEAR_DUP_THRESHOLD,
        "cross_split_near_duplicates_remaining": len(near_dups),
        "cross_split_near_duplicate_details": near_dups,
        "sha256": {
            "source_annotated": _sha256_file(input_csv),
            "train": _sha256_file(train_csv),
            "validation": _sha256_file(val_csv),
            "test": _sha256_file(test_csv),
            "sampling_report": _sha256_file(report_csv),
        },
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    with manifest_json.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest


def main() -> None:
    manifest = split_dataset()
    print("=== Step 5 & 6: Stratified Sampling & Split Selesai ===")
    print(f"Split sizes       : {manifest['split_sizes']} (Total: {manifest['total_sampled']})")
    print(f"Cross-split near-dup remaining: {manifest['cross_split_near_duplicates_remaining']}")
    print(f"Train CSV         : {TRAIN_PATH}")
    print(f"Validation CSV    : {VALIDATION_PATH}")
    print(f"Test CSV (locked) : {TEST_PATH}")
    print(f"Sampling report   : {SAMPLING_REPORT_PATH}")
    print(f"Split manifest    : {SPLIT_MANIFEST_PATH}")


if __name__ == "__main__":
    main()

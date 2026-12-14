# Data Cleaning
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


RAW_DATASET_PATH = (
    Path("dataset")
    / "raw"
    / "Multilabel Sentiment and Emotion Dataset from Indonesian Mobile Application Review.csv"
)
CLEANED_DATASET_PATH = Path("dataset") / "processed" / "cleaned_dataset.csv"
CLEANING_LOG_PATH = Path("output") / "cleaning_log.json"
INSPECT_REPORT_PATH = Path("output") / "cleaning_inspect_report.json"

VALID_SENTIMENTS = {"Positive", "Negative", "Neutral"}
VALID_EMOTIONS = {"Happy", "Love", "Neutral", "Anger", "Sad", "Fear"}
MIN_CHAR_LENGTH = 3
VALID_SHORT_TOKENS = {"gg", "ew", "ok", "0k"}
NOISE_TEXT_EXACT = {"ᥬ᭄ ᥬ᭄"}

# Resolusi manual untuk grup duplikat content yang memiliki konflik label.
# Nilai tuple (Sentiment, Emotion) berarti dipertahankan 1 baris dengan label tersebut;
# nilai None berarti seluruh baris untuk teks tersebut dihapus.
CONFLICT_RESOLUTION_MAP: dict[str, tuple[str, str] | None] = {
    "nguras paketan": ("Negative", "Anger"),
    "Bagus tapi kurang lengkap": ("Neutral", "Neutral"),
    "saya suka": ("Positive", "Love"),
    "nicee": ("Positive", "Happy"),
    "top": ("Positive", "Happy"),
    "Siip": ("Positive", "Happy"),
    "Siipp": ("Positive", "Happy"),
    "Okayy": ("Neutral", "Neutral"),
    "Kapan update": ("Neutral", "Neutral"),
    "Semoga dapat jodoh": None,
    "Omagon": None,
}


def _is_valid_label_pair(sentiment: Any, emotion: Any) -> bool:
    """Check whether normalized sentiment and emotion belong to valid label sets."""
    if pd.isna(sentiment) or pd.isna(emotion):
        return False
    s_norm = str(sentiment).strip().title()
    e_norm = str(emotion).strip().title()
    return s_norm in VALID_SENTIMENTS and e_norm in VALID_EMOTIONS


def _repair_shifted_columns(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Inspect rows that have non-null values in Unnamed: 3..11 or missing labels
    with tab-delimited values inside `content`.
    Recovers rows where:
    - joining non-null cells and splitting with rsplit('\\t', 2) yields valid (Sentiment, Emotion), OR
    - the last two non-null semicolon-separated cells form a valid (Sentiment, Emotion) pair.
    """
    unnamed_cols = [c for c in df_raw.columns if c.startswith("Unnamed:")]
    has_unnamed = df_raw[unnamed_cols].notna().any(axis=1) if unnamed_cols else pd.Series(False, index=df_raw.index)
    missing_label = df_raw["Sentiment"].isna() | df_raw["Emotion"].isna()
    candidate_indices = df_raw.index[has_unnamed | missing_label].tolist()

    repair_logs: list[dict[str, Any]] = []
    df = df_raw.copy()

    for idx in candidate_indices:
        row_vals = [df.at[idx, col] for col in df_raw.columns if pd.notna(df.at[idx, col])]
        row_strs = [str(v) for v in row_vals]

        repaired = False
        repair_method: str | None = None

        joined = "; ".join(row_strs)
        if "\t" in joined:
            tab_parts = joined.rsplit("\t", 2)
            if len(tab_parts) == 3 and _is_valid_label_pair(tab_parts[1], tab_parts[2]):
                df.at[idx, "content"] = tab_parts[0].strip()
                df.at[idx, "Sentiment"] = tab_parts[1].strip().title()
                df.at[idx, "Emotion"] = tab_parts[2].strip().title()
                repaired = True
                repair_method = "tab_rsplit"

        if not repaired and len(row_strs) >= 3 and _is_valid_label_pair(row_strs[-2], row_strs[-1]):
            df.at[idx, "content"] = "; ".join(row_strs[:-2]).strip()
            df.at[idx, "Sentiment"] = row_strs[-2].strip().title()
            df.at[idx, "Emotion"] = row_strs[-1].strip().title()
            repaired = True
            repair_method = "semicolon_tail"

        if has_unnamed.loc[idx] or repaired:
            repair_logs.append(
                {
                    "row_index": int(idx),
                    "had_unnamed": bool(has_unnamed.loc[idx]),
                    "repaired": repaired,
                    "repair_method": repair_method,
                    "non_null_values": row_strs,
                }
            )

    main_cols = [c for c in df_raw.columns if not c.startswith("Unnamed:")]
    return df[main_cols].copy(), repair_logs


def _has_alphanumeric(text: str) -> bool:
    """Return True if text contains at least one Unicode letter or digit."""
    return any(ch.isalnum() for ch in text)


def clean_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    output_csv_path: Path = CLEANED_DATASET_PATH,
    log_path: Path = CLEANING_LOG_PATH,
    inspect_report_path: Path = INSPECT_REPORT_PATH,
    min_char_length: int = MIN_CHAR_LENGTH,
    inspect_only: bool = False,
) -> dict[str, Any]:
    """
    Run cleaning pipeline (or dry-run inspection when inspect_only=True).
    When inspect_only=True, no cleaned CSV is written and full candidate details
    are saved to inspect_report_path for manual review.
    """
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {raw_path}")

    df_raw = pd.read_csv(raw_path, sep=";", encoding="utf-8", on_bad_lines="warn")
    initial_rows = len(df_raw)

    # 1. Periksa dan perbaiki pergeseran kolom (Unnamed: 3..11)
    df, unnamed_repair_logs = _repair_shifted_columns(df_raw)

    # 2. Hapus baris dengan content kosong atau label Sentiment/Emotion kosong
    df["content"] = df["content"].fillna("").astype(str).str.strip()
    missing_label_mask = df["Sentiment"].isna() | df["Emotion"].isna()
    empty_content_mask = df["content"] == ""
    drop_missing_mask = missing_label_mask | empty_content_mask

    dropped_missing_count = int(drop_missing_mask.sum())
    dropped_missing_samples = (
        df.loc[drop_missing_mask, ["content", "Sentiment", "Emotion"]]
        .head(10)
        .fillna("<MISSING>")
        .to_dict(orient="records")
    )
    df = df.loc[~drop_missing_mask].copy()

    # 3. Normalisasi penulisan label Sentiment & Emotion (whitespace + case)
    raw_sentiment_counts = df["Sentiment"].value_counts().to_dict()
    df["Sentiment"] = df["Sentiment"].astype(str).str.strip().str.title()
    df["Emotion"] = df["Emotion"].astype(str).str.strip().str.title()

    invalid_label_mask = ~(
        df["Sentiment"].isin(VALID_SENTIMENTS) & df["Emotion"].isin(VALID_EMOTIONS)
    )
    dropped_invalid_labels_count = int(invalid_label_mask.sum())
    dropped_invalid_samples = (
        df.loc[invalid_label_mask, ["content", "Sentiment", "Emotion"]]
        .head(10)
        .to_dict(orient="records")
    )
    df = df.loc[~invalid_label_mask].copy()

    # 4. Penanganan duplikat (exact duplicates & konflik label pada duplikat content)
    exact_dup_count = int(df.duplicated(subset=["content", "Sentiment", "Emotion"]).sum())
    df = df.drop_duplicates(subset=["content", "Sentiment", "Emotion"], keep="first").copy()

    # Deteksi content yang sama tetapi memiliki kombinasi label berbeda
    label_nunique = df.groupby("content")[["Sentiment", "Emotion"]].transform("nunique")
    conflict_mask = (label_nunique["Sentiment"] > 1) | (label_nunique["Emotion"] > 1)

    conflict_records: list[dict[str, Any]] = []
    resolved_rows: list[dict[str, str]] = []
    resolved_groups = 0
    dropped_conflict_groups = 0

    if conflict_mask.any():
        conflict_df = df.loc[conflict_mask]
        for content_val, group in conflict_df.groupby("content"):
            orig_labels = group[["Sentiment", "Emotion"]].to_dict(orient="records")
            resolution = CONFLICT_RESOLUTION_MAP.get(str(content_val))
            if resolution is not None:
                resolved_rows.append(
                    {
                        "content": str(content_val),
                        "Sentiment": resolution[0],
                        "Emotion": resolution[1],
                    }
                )
                resolved_groups += 1
                action = f"resolved_to_{resolution[0]}/{resolution[1]}"
            else:
                dropped_conflict_groups += 1
                action = "dropped"

            conflict_records.append(
                {
                    "content": str(content_val),
                    "original_labels": orig_labels,
                    "action": action,
                }
            )

    dropped_conflict_rows_before_recovery = int(conflict_mask.sum())
    df = df.loc[~conflict_mask].copy()
    if resolved_rows:
        df = pd.concat([df, pd.DataFrame(resolved_rows)], ignore_index=True)

    # 5. Penanganan anomali panjang/kualitas teks (< min_char_length, tanpa alfanumerik, atau noise simbol)
    is_whitelisted_short = df["content"].str.lower().isin(VALID_SHORT_TOKENS)
    short_mask = (df["content"].str.len() < min_char_length) & (~is_whitelisted_short)
    no_alnum_mask = ~df["content"].apply(_has_alphanumeric)
    exact_noise_mask = df["content"].isin(NOISE_TEXT_EXACT)
    text_anomaly_mask = short_mask | no_alnum_mask | exact_noise_mask

    dropped_anomaly_count = int(text_anomaly_mask.sum())
    anomaly_cols = ["content", "Sentiment", "Emotion"]
    dropped_anomaly_samples = (
        df.loc[text_anomaly_mask, anomaly_cols]
        .to_dict(orient="records")
        if inspect_only
        else df.loc[text_anomaly_mask, anomaly_cols].head(20).to_dict(orient="records")
    )
    df = df.loc[~text_anomaly_mask].copy()

    # Reset index dan tambahkan ID unik yang stabil
    df = df.reset_index(drop=True)
    df.insert(0, "content_id", [f"C_{i + 1:05d}" for i in range(len(df))])

    if not inspect_only:
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv_path, index=False, encoding="utf-8")

    # Susun cleaning log
    pair_counts = (
        df.groupby(["Sentiment", "Emotion"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .to_dict(orient="records")
    )

    cleaning_log: dict[str, Any] = {
        "mode": "inspect_only" if inspect_only else "clean",
        "input_file": str(raw_path).replace("\\", "/"),
        "output_file": None if inspect_only else str(output_csv_path).replace("\\", "/"),
        "summary": {
            "initial_rows": initial_rows,
            "final_rows": len(df),
            "total_rows_removed": initial_rows - len(df),
        },
        "step_1_column_shift_repair": {
            "candidate_rows_checked": len(unnamed_repair_logs),
            "repaired_count": sum(1 for item in unnamed_repair_logs if item["repaired"]),
            "details": unnamed_repair_logs,
        },
        "step_2_missing_labels_or_empty_text": {
            "rows_removed": dropped_missing_count,
            "sample_removed": dropped_missing_samples,
        },
        "step_3_label_normalization": {
            "raw_sentiment_counts_before_norm": {
                str(k): int(v) for k, v in raw_sentiment_counts.items()
            },
            "invalid_label_rows_removed": dropped_invalid_labels_count,
            "sample_invalid_removed": dropped_invalid_samples,
        },
        "step_4_duplicates": {
            "exact_duplicates_removed": exact_dup_count,
            "conflicting_content_groups": len(conflict_records),
            "conflicting_rows_before_recovery": dropped_conflict_rows_before_recovery,
            "resolved_groups_recovered": resolved_groups,
            "dropped_conflict_groups": dropped_conflict_groups,
            "net_conflicting_rows_removed": dropped_conflict_rows_before_recovery - resolved_groups,
            "conflict_details": conflict_records,
        },
        "step_5_text_anomalies": {
            "min_char_length_threshold": min_char_length,
            "whitelisted_short_tokens": sorted(VALID_SHORT_TOKENS),
            "rows_removed": dropped_anomaly_count,
            "sample_removed": dropped_anomaly_samples,
        },
        "final_distributions": {
            "sentiment": {str(k): int(v) for k, v in df["Sentiment"].value_counts().items()},
            "emotion": {str(k): int(v) for k, v in df["Emotion"].value_counts().items()},
            "sentiment_emotion_pairs": pair_counts,
        },
    }

    target_log_path = inspect_report_path if inspect_only else log_path
    target_log_path.parent.mkdir(parents=True, exist_ok=True)
    with target_log_path.open("w", encoding="utf-8") as f:
        json.dump(cleaning_log, f, indent=2, ensure_ascii=False)

    return cleaning_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Fase 1 - Step 3: Data Cleaning")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Cek dan simpan laporan kandidat cleaning ke output/cleaning_inspect_report.json tanpa menulis cleaned_dataset.csv.",
    )
    args = parser.parse_args()

    log = clean_dataset(inspect_only=args.inspect_only)
    if args.inspect_only:
        print("=== Mode Inspect-Only (Dry Run) ===")
        print(f"Baris awal            : {log['summary']['initial_rows']}")
        print(f"Estimasi baris akhir  : {log['summary']['final_rows']}")
        print(f"Estimasi total hapus  : {log['summary']['total_rows_removed']}")
        print(f"Konflik duplikat      : {log['step_4_duplicates']['conflicting_content_groups']} grup")
        print(f"Anomali teks (<3/non) : {log['step_5_text_anomalies']['rows_removed']} baris")
        print(f"Laporan inspect       : {INSPECT_REPORT_PATH}")
    else:
        print("=== Data Cleaning Selesai ===")
        print(f"Baris awal  : {log['summary']['initial_rows']}")
        print(f"Baris akhir : {log['summary']['final_rows']}")
        print(f"Total hapus : {log['summary']['total_rows_removed']}")
        print(f"Output CSV  : {log['output_file']}")
        print(f"Cleaning log: {CLEANING_LOG_PATH}")


if __name__ == "__main__":
    main()

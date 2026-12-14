# Pemeriksaan Struktur Dataset (Initial Data Inspection)

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


RAW_DATASET_PATH = (
    Path("dataset")
    / "raw"
    / "Multilabel Sentiment and Emotion Dataset from Indonesian Mobile Application Review.csv"
)
REPORT_OUTPUT_PATH = Path("dataset") / "processed" / "initial_data_inspection_report.json"


def _to_serializable_counts(series: pd.Series) -> dict[str, int]:
    """Convert value_counts series (including NaN) into JSON-safe dict."""
    counts = series.value_counts(dropna=False)
    result: dict[str, int] = {}
    for key, val in counts.items():
        label = "<MISSING>" if pd.isna(key) else repr(key) if isinstance(key, str) and key != key.strip() else str(key)
        result[label] = int(val)
    return result


def inspect_dataset(raw_path: Path, output_path: Path) -> dict[str, Any]:
    """Run initial structural and quality inspection on the raw dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {raw_path}")

    df_raw = pd.read_csv(raw_path, sep=";", encoding="utf-8", on_bad_lines="warn")

    main_cols = [c for c in df_raw.columns if not c.startswith("Unnamed:")]
    unnamed_cols = [c for c in df_raw.columns if c.startswith("Unnamed:")]
    unnamed_non_null = {
        col: int(df_raw[col].notna().sum())
        for col in unnamed_cols
        if df_raw[col].notna().sum() > 0
    }

    df = df_raw[main_cols].copy()

    # Deteksi nilai teks bermasalah
    content_series = df["content"].astype(str)
    empty_or_whitespace_text = int((content_series.str.strip() == "").sum())
    encoding_replacement_char = int(content_series.str.contains("\ufffd", regex=False).sum())

    # Statistik panjang teks (karakter dan kata)
    char_lengths = content_series.str.len()
    word_counts = content_series.str.split().str.len()

    # Cek duplikasi
    exact_duplicates = int(df.duplicated().sum())
    duplicate_content = int(df["content"].duplicated().sum())

    # Kombinasi Sentiment x Emotion
    raw_pairs = (
        df.groupby(["Sentiment", "Emotion"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    raw_pair_list = [
        {
            "sentiment": "<MISSING>" if pd.isna(r["Sentiment"]) else str(r["Sentiment"]),
            "emotion": "<MISSING>" if pd.isna(r["Emotion"]) else str(r["Emotion"]),
            "count": int(r["count"]),
        }
        for _, r in raw_pairs.iterrows()
    ]

    df_norm = df.dropna(subset=["Sentiment", "Emotion"]).copy()
    df_norm["Sentiment_norm"] = df_norm["Sentiment"].astype(str).str.strip().str.title()
    df_norm["Emotion_norm"] = df_norm["Emotion"].astype(str).str.strip().str.title()

    norm_pairs = (
        df_norm.groupby(["Sentiment_norm", "Emotion_norm"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    normalized_pair_list = [
        {
            "sentiment": str(r["Sentiment_norm"]),
            "emotion": str(r["Emotion_norm"]),
            "count": int(r["count"]),
        }
        for _, r in norm_pairs.iterrows()
    ]

    # Cek anomali label (whitespace atau huruf tidak standar)
    sentiment_anomalies = {
        repr(val): int(cnt)
        for val, cnt in df["Sentiment"].value_counts(dropna=False).items()
        if pd.notna(val) and (val != val.strip() or val != val.strip().title())
    }
    emotion_anomalies = {
        repr(val): int(cnt)
        for val, cnt in df["Emotion"].value_counts(dropna=False).items()
        if pd.notna(val) and (val != val.strip() or val != val.strip().title())
    }

    report: dict[str, Any] = {
        "file_info": {
            "path": str(raw_path).replace("\\", "/"),
            "delimiter": ";",
            "raw_shape": {"rows": int(df_raw.shape[0]), "columns": int(df_raw.shape[1])},
            "main_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
            "raw_columns": list(df_raw.columns),
            "main_columns": main_cols,
            "unnamed_columns_count": len(unnamed_cols),
            "unnamed_columns_with_values": unnamed_non_null,
        },
        "schema_and_missing": {
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_values": {col: int(cnt) for col, cnt in df.isnull().sum().items()},
        },
        "duplicates": {
            "exact_duplicate_rows": exact_duplicates,
            "duplicate_content_only": duplicate_content,
        },
        "text_quality": {
            "empty_or_whitespace_only": empty_or_whitespace_text,
            "contains_replacement_char_ufffd": encoding_replacement_char,
            "char_length_stats": {
                "min": int(char_lengths.min()),
                "median": float(char_lengths.median()),
                "mean": round(float(char_lengths.mean()), 2),
                "max": int(char_lengths.max()),
            },
            "word_count_stats": {
                "min": int(word_counts.min()),
                "median": float(word_counts.median()),
                "mean": round(float(word_counts.mean()), 2),
                "max": int(word_counts.max()),
            },
        },
        "label_distributions": {
            "sentiment_raw": _to_serializable_counts(df["Sentiment"]),
            "emotion_raw": _to_serializable_counts(df["Emotion"]),
            "sentiment_label_anomalies": sentiment_anomalies,
            "emotion_label_anomalies": emotion_anomalies,
            "sentiment_emotion_pairs_raw": raw_pair_list,
            "sentiment_emotion_pairs_normalized": normalized_pair_list,
            "normalized_pair_count": len(normalized_pair_list),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def main() -> None:
    report = inspect_dataset(RAW_DATASET_PATH, REPORT_OUTPUT_PATH)
    print("=== Initial Data Inspection Report ===")
    print(f"Raw shape   : {report['file_info']['raw_shape']}")
    print(f"Main shape  : {report['file_info']['main_shape']}")
    print(f"Missing     : {report['schema_and_missing']['missing_values']}")
    print(f"Duplicates  : {report['duplicates']}")
    print(f"Anomalies   : Sentiment={report['label_distributions']['sentiment_label_anomalies']}")
    print(f"6 Pairs (normalized): {report['label_distributions']['normalized_pair_count']} kombinasi")
    for pair in report["label_distributions"]["sentiment_emotion_pairs_normalized"]:
        print(f"  - {pair['sentiment']} + {pair['emotion']}: {pair['count']}")
    print(f"\nLaporan disimpan ke: {REPORT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()

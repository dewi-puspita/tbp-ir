"""Shared prompt registry and deterministic train-only few-shot loader for B0-B6."""

from __future__ import annotations

import csv
from pathlib import Path

PROMPT_VERSIONS = {
    "B0": "b0_direct_v1.0",
    "B1": "b1_structured_v1.0",
    "RAG": "rag_evidence_v1.0",
}

B0_SYSTEM_PROMPT = """Klasifikasikan sentimen dan emosi dari ulasan aplikasi berikut.
Pilih sentiment_label: Positive, Negative, atau Neutral.
Pilih emotion_label: Happy, Love, Anger, Fear, Sad, atau Neutral.
Berikan potongan teks asli sebagai evidence_spans dan rationale singkat.
Balas HANYA dalam format JSON:
{"sentiment_label": "...", "emotion_label": "...", "evidence_spans": [{"target_dimension": "Sentiment|Emotion", "evidence_text": "...", "evidence_type": "Explicit|Implicit"}], "rationale": "..."}"""

B1_SYSTEM_PROMPT = """Kamu adalah sistem klasifikasi Evidence-Aware Sentiment & Emotion untuk ulasan aplikasi Indonesia.

DEFINISI LABEL:
- Sentiment: Positive (penilaian baik/puas), Negative (keluhan/buruk), Neutral (informatif/tanpa penilaian jelas).
- Emotion: Happy (senang/puas), Love (suka/apresiasi kuat), Anger (marah/kesal/frustrasi), Fear (takut/khawatir/cemas), Sad (sedih/kecewa emosional), Neutral (tidak ada emosi jelas).

ATURAN KETAT:
1. evidence_text HARUS salinan persis (exact substring) dari teks ulasan, JANGAN diparafrasekan.
2. evidence_spans WAJIB berisi 2 item: satu untuk target_dimension "Sentiment" dan satu untuk target_dimension "Emotion".
3. PERHATIKAN SARKASME / IRONI: jika ulasan berisi kata pujian (mis. "keren", "mantap", "bagus", "hebat", "mengajarkan kesabaran") tetapi diikuti atau digabung dengan keluhan, bug, error, atau gangguan aplikasi (mis. "keluar sendiri", "force close", "lemot", "gagal", "nyesel"), maka sentiment_label HARUS "Negative" (bukan "Positive") dan emotion_label sesuai kekesalan/kekecewaan pengguna (mis. "Anger" atau "Sad").
4. Jika teks terlalu ambigu atau tidak punya bukti cukup, set "abstain": true dan isi "abstain_reason".
5. Berikan "confidence" antara 0.0 sampai 1.0.
6. Balas HANYA JSON valid sesuai skema:
{
  "sentiment_label": "Positive|Negative|Neutral|Abstain",
  "emotion_label": "Happy|Love|Anger|Fear|Sad|Neutral|Abstain",
  "confidence": 0.0,
  "abstain": false,
  "abstain_reason": "",
  "evidence_spans": [
    {"target_dimension": "Sentiment", "evidence_text": "...", "evidence_type": "Explicit|Implicit"},
    {"target_dimension": "Emotion", "evidence_text": "...", "evidence_type": "Explicit|Implicit"}
  ],
  "rationale": "..."
}"""


def load_train_few_shots(train_csv: Path, max_examples: int = 3) -> str:
    """Load deterministic few-shot examples strictly from train.csv."""
    if not train_csv.exists():
        return ""
    examples = []
    seen_sentiments: set[str] = set()
    with train_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sent = row.get("Sentiment", "")
            if sent in seen_sentiments:
                continue
            seen_sentiments.add(sent)
            examples.append(
                f'- Ulasan: "{row["content"][:180]}" -> Sentiment: {sent}, Emotion: {row["Emotion"]}'
            )
            if len(examples) >= max_examples:
                break
    return "\n".join(examples)


def build_messages(
    config_id: str,
    content: str,
    train_csv: Path | None = None,
    retrieved_context: str = "",
) -> list[dict[str, str]]:
    """Build [system, user] messages for B0-B6 consistently."""
    if config_id == "B0":
        return [
            {"role": "system", "content": B0_SYSTEM_PROMPT},
            {"role": "user", "content": f"Ulasan: {content}"},
        ]

    few_shot_block = ""
    if config_id == "B1" and train_csv is not None:
        shots = load_train_few_shots(train_csv, max_examples=3)
        if shots:
            few_shot_block = f"\nCONTOH (dari train split):\n{shots}\n"

    rag_block = f"\nKONTEKS RETRIEVAL (Label Policy & Contoh Train):\n{retrieved_context}\n" if retrieved_context else ""

    return [
        {"role": "system", "content": B1_SYSTEM_PROMPT + few_shot_block},
        {"role": "user", "content": f"{rag_block}Ulasan target:\n{content}"},
    ]

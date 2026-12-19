"""QLoRA fine-tuning script for B5 (on Google Colab / Kaggle GPU) using strictly train.csv (300 rows).

Usage:
  # Verify dataset formatting locally on CPU (no GPU/download required):
  python "fase 4/src/train_lora_b5.py" --dry-run

  # Run QLoRA fine-tuning on Colab/Kaggle GPU:
  python "fase 4/src/train_lora_b5.py" --epochs 3 --batch-size 4 --lr 2e-4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]

LABEL_RATIONALES = {
    ("Positive", "Happy"): "Ulasan menyampaikan penilaian positif dan ekspresi kepuasan atau kegembiraan.",
    ("Positive", "Love"): "Ulasan menyampaikan penilaian positif disertai rasa suka atau afeksi terhadap aplikasi.",
    ("Negative", "Anger"): "Ulasan menyampaikan keluhan negatif disertai nada kesal, marah, atau frustrasi.",
    ("Negative", "Sad"): "Ulasan menyampaikan pengalaman negatif disertai rasa kecewa atau sedih.",
    ("Negative", "Fear"): "Ulasan menyampaikan pengalaman negatif disertai kekhawatiran atau kecemasan.",
    ("Neutral", "Neutral"): "Ulasan bersifat informatif atau netral tanpa penilaian maupun emosi yang kuat.",
}

SYSTEM_PROMPT = (
    "Kamu adalah sistem klasifikasi Evidence-Aware Sentiment & Emotion untuk ulasan aplikasi Indonesia. "
    "Klasifikasikan sentimen (Positive/Negative/Neutral) dan emosi (Happy/Love/Anger/Fear/Sad/Neutral) "
    "serta balas HANYA dalam format JSON valid."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sft_records(train_csv: Path) -> list[dict[str, Any]]:
    """Build supervised fine-tuning chat records strictly from train.csv."""
    records: list[dict[str, Any]] = []
    with train_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            content = row["content"].strip()
            sent = row["Sentiment"].strip()
            emo = row["Emotion"].strip()
            domain = row.get("domain", "General").strip()

            # Pick a short grounded substring from the review as an anchor span
            words = content.split()
            anchor_span = " ".join(words[: min(6, len(words))])
            target_json = {
                "sentiment_label": sent,
                "emotion_label": emo,
                "confidence": 0.9,
                "abstain": False,
                "abstain_reason": "",
                "evidence_spans": [
                    {
                        "target_dimension": "Sentiment",
                        "evidence_text": anchor_span,
                        "evidence_type": "Explicit",
                    }
                ]
                if anchor_span
                else [],
                "rationale": LABEL_RATIONALES.get(
                    (sent, emo),
                    f"Ulasan pada domain {domain} menunjukkan sentimen {sent} dan emosi {emo}.",
                ),
            }
            records.append(
                {
                    "review_id": row["content_id"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Domain: {domain}\nUlasan target:\n{content}"},
                        {"role": "assistant", "content": json.dumps(target_json, ensure_ascii=False)},
                    ],
                }
            )
    return records


def train_qlora(args: argparse.Namespace) -> None:
    train_csv = ROOT_DIR / args.train_csv
    out_dir = ROOT_DIR / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = build_sft_records(train_csv)
    train_sha = sha256_file(train_csv)
    print(f"Loaded {len(records)} training records from {train_csv} (sha256={train_sha[:16]}...)")

    if args.dry_run:
        sample_path = out_dir / "sft_preview.json"
        sample_path.write_text(json.dumps(records[:3], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[DRY-RUN] Verified SFT formatting. Preview saved to {sample_path}")
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def _tokenize(ex: dict[str, Any]) -> dict[str, Any]:
        full_text = tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        prompt_only = tokenizer.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        full_ids = tokenizer(full_text, truncation=True, max_length=args.max_seq_len)
        prompt_len = len(tokenizer(prompt_only, truncation=True, max_length=args.max_seq_len)["input_ids"])
        labels = [-100] * min(prompt_len, len(full_ids["input_ids"])) + full_ids["input_ids"][prompt_len:]
        full_ids["labels"] = labels[: len(full_ids["input_ids"])]
        return full_ids

    ds = Dataset.from_list(records).map(_tokenize, remove_columns=["review_id", "messages"])

    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="no",
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )
    train_result = trainer.train()

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    log_payload = {
        "base_model": args.base_model,
        "train_csv": str(args.train_csv),
        "train_sha256": train_sha,
        "train_rows": len(records),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "train_loss": round(float(train_result.training_loss), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": peak_vram_mb,
        "adapter_dir": str(out_dir),
    }
    (out_dir / "training_log.json").write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
    print("Training complete:", json.dumps(log_payload, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="QLoRA fine-tuning for B5 using train.csv.")
    ap.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--train-csv", default="dataset/processed/train.csv")
    ap.add_argument("--output-dir", default="models/b5_lora_adapter")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    train_qlora(args)


if __name__ == "__main__":
    main()

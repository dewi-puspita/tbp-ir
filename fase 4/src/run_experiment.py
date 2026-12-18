"""Unified experiment runner for B0-B6 configurations and 3x repeatability runs.

Examples:
  # Dry-run / CPU verification using mock backend:
  python src/experiments/run_experiment.py --config B0 --split test --limit 5 --mock

  # Real GPU/Colab run for B1 across 3 repeatability seeds:
  python src/experiments/run_experiment.py --config B1 --split test --seeds 42 123 456
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_tools import run_b6_agentic  # noqa: E402
from llm_backend import BaseLLMBackend, CompactLLMBackend, MockLLMBackend, OllamaLLMBackend  # noqa: E402
from prompts import PROMPT_VERSIONS, build_messages  # noqa: E402
from retrieval_adapter import RetrievalAdapter  # noqa: E402
from schema import normalize_prediction  # noqa: E402


def load_split_items(cfg: dict[str, Any], split: str, limit: int = 0) -> list[dict[str, str]]:
    """Load evaluation items from validation.csv or test.csv (without exposing labels)."""
    csv_path = ROOT_DIR / cfg["splits"][split]
    items: list[dict[str, str]] = []
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            items.append(
                {
                    "review_id": row["content_id"],
                    "content": row["content"],
                    "domain": row.get("domain", ""),
                }
            )
    return items[:limit] if limit > 0 else items


def run_single_item(
    config_id: str,
    item: dict[str, str],
    backend: BaseLLMBackend,
    seed: int,
    train_csv: Path,
    retriever: RetrievalAdapter | None,
    policy_version: str,
) -> dict[str, Any]:
    """Execute one configuration (B0-B6) on a single review."""
    retrieved_context = ""
    retrieved_ids: list[str] = []

    if config_id == "B6":
        pred = run_b6_agentic(
            item=item,
            backend=backend,
            seed=seed,
            train_csv=train_csv,
            retriever=retriever,
            policy_version=policy_version,
        )
        pred.update({"config_id": config_id, "seed": seed})
        return pred

    if config_id == "B2" and retriever is not None:
        res = retriever.search(item["content"], mode="dense")
        hits = res.get("results", [])
        retrieved_context = RetrievalAdapter.format_context(hits)
        retrieved_ids = [h["chunk_id"] for h in hits]
    elif config_id in ("B3", "B4", "B5") and retriever is not None:
        # Anggota 2 & 3: customize B4 (sufficiency + retry) & B5 (LoRA) here
        domain_filter = item["domain"] if item["domain"] and item["domain"] != "General" else None
        res = retriever.search(item["content"], mode="hybrid_rerank", domain=domain_filter)
        hits = res.get("results", [])
        retrieved_context = RetrievalAdapter.format_context(hits)
        retrieved_ids = [h["chunk_id"] for h in hits]

    messages = build_messages(
        config_id=config_id,
        content=item["content"],
        train_csv=train_csv,
        retrieved_context=retrieved_context,
    )
    gen = backend.generate(messages, seed=seed)
    pred = normalize_prediction(
        raw_text=gen["raw_text"],
        review_id=item["review_id"],
        content=item["content"],
        policy_version=policy_version,
    )
    pred.update(
        {
            "config_id": config_id,
            "seed": seed,
            "latency_ms": gen["latency_ms"],
            "prompt_tokens": gen["prompt_tokens"],
            "completion_tokens": gen["completion_tokens"],
            "retrieved_chunk_ids": retrieved_ids,
        }
    )
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B0-B6 experiment configurations.")
    parser.add_argument("--config", required=True, choices=["B0", "B1", "B2", "B3", "B4", "B5", "B6"])
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Repeatability seeds.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of items (0 = all).")
    parser.add_argument("--adapter-path", default="", help="LoRA adapter path (used by HF B5/B6).")
    parser.add_argument("--backend", default="", choices=["", "ollama", "hf", "mock"], help="Override backend.")
    parser.add_argument("--model", default="", help="Override model name (e.g. llama3.2:3b or fine-tuned GGUF).")
    parser.add_argument("--mock", action="store_true", help="Use CPU mock backend instead of real LLM.")
    parser.add_argument("--cfg-file", type=Path, default=ROOT_DIR / "fase 4" / "configs" / "experiment_config.json")
    args = parser.parse_args()

    cfg = json.loads(args.cfg_file.read_text(encoding="utf-8"))
    seeds = args.seeds or cfg["repeatability_seeds"]
    items = load_split_items(cfg, args.split, limit=args.limit)
    train_csv = ROOT_DIR / cfg["splits"]["train"]

    backend_name = "mock" if args.mock else (args.backend or cfg.get("backend", "ollama"))
    gen_cfg = cfg["generation"]
    model_name = args.model or (cfg.get("hf_base_model", cfg["base_model"]) if backend_name == "hf" else cfg["base_model"])

    backend: BaseLLMBackend
    if backend_name == "mock":
        backend = MockLLMBackend()
        model_name = "mock"
    elif backend_name == "ollama":
        backend = OllamaLLMBackend(
            model_id=model_name,
            base_url=cfg.get("ollama_url", "http://localhost:11434"),
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_new_tokens=gen_cfg["max_new_tokens"],
        )
    else:
        backend = CompactLLMBackend(
            model_id=model_name,
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            max_new_tokens=gen_cfg["max_new_tokens"],
            adapter_path=args.adapter_path or None,
        )

    use_reranker = args.config in ("B3", "B4", "B5", "B6")
    retriever = RetrievalAdapter(cfg["retrieval"], use_reranker=use_reranker) if args.config in ("B2", "B3", "B4", "B5", "B6") else None

    out_dir = ROOT_DIR / cfg["output_dir"] / args.config
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        out_jsonl = out_dir / f"{args.split}_seed{seed}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for item in items:
                rec = run_single_item(
                    config_id=args.config,
                    item=item,
                    backend=backend,
                    seed=seed,
                    train_csv=train_csv,
                    retriever=retriever,
                    policy_version=cfg["policy_version"],
                )
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        manifest = {
            "config_id": args.config,
            "split": args.split,
            "seed": seed,
            "num_items": len(items),
            "backend": backend_name,
            "base_model": model_name,
            "adapter_path": args.adapter_path or None,
            "prompt_version": PROMPT_VERSIONS.get(args.config, PROMPT_VERSIONS["RAG"]),
            "policy_version": cfg["policy_version"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "output_file": str(out_jsonl.relative_to(ROOT_DIR)),
        }
        (out_dir / f"{args.split}_seed{seed}_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        print(f"[{args.config}] split={args.split} seed={seed} -> saved {len(items)} predictions to {out_jsonl}")


if __name__ == "__main__":
    main()

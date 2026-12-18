"""Unified compact LLM backend (Transformers + optional LoRA adapter) and CPU Mock backend."""

from __future__ import annotations

import json
import random
import time
import urllib.request
from typing import Any


class BaseLLMBackend:
    """Interface for B0-B6 text generation."""

    def generate(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        raise NotImplementedError


class MockLLMBackend(BaseLLMBackend):
    """Deterministic mock backend for testing the Fase 4 pipeline on CPU without GPU/weights."""

    def generate(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        rng = random.Random(seed + len(messages[-1]["content"]))
        user_text = messages[-1]["content"]
        target = user_text.split("Ulasan target:")[-1].strip() if "Ulasan target:" in user_text else user_text
        words = target.split()
        span = " ".join(words[: min(3, len(words))]) if words else ""
        sent = rng.choice(["Positive", "Negative", "Neutral"])
        emo = {"Positive": "Happy", "Negative": "Anger", "Neutral": "Neutral"}[sent]
        payload = {
            "sentiment_label": sent,
            "emotion_label": emo,
            "confidence": 0.75,
            "abstain": False,
            "abstain_reason": "",
            "evidence_spans": [{"target_dimension": "Sentiment", "evidence_text": span, "evidence_type": "Explicit"}] if span else [],
            "rationale": "Mock pipeline verification output.",
        }
        return {
            "raw_text": json.dumps(payload, ensure_ascii=False),
            "latency_ms": 1.0,
            "prompt_tokens": len(user_text.split()),
            "completion_tokens": 30,
        }


class OllamaLLMBackend(BaseLLMBackend):
    """Run compact open-weight models locally via Ollama REST API."""

    def __init__(
        self,
        model_id: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_new_tokens: int = 384,
    ):
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens

    def generate(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        payload = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.max_new_tokens,
                "seed": seed,
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "raw_text": data.get("message", {}).get("content", ""),
            "latency_ms": latency_ms,
            "prompt_tokens": int(data.get("prompt_eval_count", 0)),
            "completion_tokens": int(data.get("eval_count", 0)),
        }


class CompactLLMBackend(BaseLLMBackend):
    """Loads one compact open-weight HuggingFace model (0.5B-3B) + optional LoRA adapter."""

    def __init__(
        self,
        model_id: str,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_new_tokens: int = 384,
        adapter_path: str | None = None,
    ):
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
        )
        if adapter_path:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    def generate(self, messages: list[dict[str, str]], seed: int) -> dict[str, Any]:
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        t0 = time.perf_counter()
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        gen_ids = outputs[0][prompt_tokens:]
        completion_tokens = int(gen_ids.shape[-1])
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "raw_text": raw_text,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

"""Blind evidence-aware annotation using 3 independent LLM providers (Gemini, Groq, OpenRouter).

Reads the 100 blind test reviews from `anotasi/annotator_kezia.xlsx` (never reads
ground-truth labels from `dataset/processed/test.csv`), prompts each provider
strictly according to `anotasi/Panduan Anotasi.md`, computes character offsets
(`start_char`, `end_char`) automatically from exact substrings, caches raw JSONL
responses for resume support, and writes filled copies of the Excel template.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import openpyxl

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = ROOT_DIR / "anotasi" / "annotator_kezia.xlsx"
CACHE_DIR = ROOT_DIR / "output" / "annotation"

VALID_SENTIMENTS = ("Positive", "Negative", "Neutral")
VALID_EMOTIONS = ("Happy", "Love", "Anger", "Fear", "Sad", "Neutral")
VALID_DIMENSIONS = ("Sentiment", "Emotion")
VALID_EVIDENCE_TYPES = ("Explicit", "Implicit")
VALID_EVIDENCE_STATUS = ("Sufficient", "Insufficient")
VALID_CONFIDENCE = ("High", "Medium", "Low")

MODEL_CANDIDATES: dict[str, list[str]] = {
    "gemini": [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
    ],
    "groq": [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile",
    ],
    "openrouter": [
        "particle-ai/particle-1:free",
        "google/gemma-4-31b-it:free",
        "google/gemma-4-26b-a4b-it:free",
        "openrouter/free",
    ],
}

SYSTEM_PROMPT = """Kamu adalah annotator independen untuk tugas Evidence-Aware Sentiment & Emotion pada ulasan aplikasi mobile berbahasa Indonesia (termasuk bahasa informal/slang/campur bahasa).

ATURAN ANOTASI (WAJIB DIIKUTI):
1. Tentukan TEPAT SATU `sentiment_label` dari: ["Positive", "Negative", "Neutral"].
2. Tentukan TEPAT SATU `emotion_label` dari: ["Happy", "Love", "Anger", "Fear", "Sad", "Neutral"].
   - Happy: senang, gembira, puas.
   - Love: rasa suka, sayang, atau apresiasi yang kuat.
   - Anger: marah, kesal, frustrasi.
   - Fear: takut, khawatir, cemas.
   - Sad: sedih, merasa kehilangan/kecewa secara emosional.
   - Neutral: tidak terlihat emosi tertentu dengan jelas.
3. Ekstrak `evidence_spans`: daftar potongan teks ASLI (exact substring, JANGAN diparafrasekan atau diubah huruf/tanda bacanya) dari ulasan yang menjadi bukti untuk sentimen dan emosi.
   - Setiap item memiliki: `target_dimension` ("Sentiment" atau "Emotion"), `target_label` (harus sama dengan label yang kamu pilih pada dimensi tersebut), `evidence_text` (salinan persis dari teks ulasan), dan `evidence_type` ("Explicit" atau "Implicit").
   - Boleh lebih dari satu span per dimensi jika relevan.
4. Tulis `rationale` singkat (1-3 kalimat) yang menjelaskan alasan pemilihan label berdasarkan isi ulasan (hindari alasan generik seperti "karena positif").
5. Tentukan `evidence_status`: "Sufficient" atau "Insufficient". Catatan: Insufficient bukan berarti label otomatis Neutral.
6. Tentukan `annotator_confidence`: "High", "Medium", atau "Low". Jika Medium/Low, jelaskan keraguan di `uncertainty_note` (jika yakin, isi "").

BALAS HANYA DENGAN JSON VALID tanpa teks tambahan di luar JSON, mengikuti skema:
{
  "sentiment_label": "Positive|Negative|Neutral",
  "emotion_label": "Happy|Love|Anger|Fear|Sad|Neutral",
  "evidence_spans": [
    {
      "target_dimension": "Sentiment|Emotion",
      "target_label": "...",
      "evidence_text": "potongan persis dari teks ulasan",
      "evidence_type": "Explicit|Implicit"
    }
  ],
  "rationale": "...",
  "evidence_status": "Sufficient|Insufficient",
  "uncertainty_note": "...",
  "annotator_confidence": "High|Medium|Low"
}"""


def load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ without external dependencies."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def read_reviews_from_template(template_path: Path) -> list[dict[str, str]]:
    """Read blind (review_id, content) pairs from Annotation_Label sheet."""
    wb = openpyxl.load_workbook(template_path, read_only=True, data_only=True)
    ws = wb["Annotation_Label"]
    reviews: list[dict[str, str]] = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        reviews.append({"review_id": str(row[0]).strip(), "content": str(row[1] or "")})
    wb.close()
    return reviews


def _extract_json_object(raw_text: str | None) -> dict[str, Any]:
    """Parse JSON from model output, stripping markdown code fences if present."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Empty or None model response content")
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


def _normalize_choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    """Normalize categorical string to one of the allowed choices."""
    if isinstance(value, str):
        candidate = value.strip().lower()
        for option in allowed:
            if option.lower() == candidate:
                return option
    return default


def find_char_offsets(content: str, evidence_text: str) -> tuple[int | None, int | None]:
    """Return (start_char, end_char) 0-indexed end-exclusive offsets in content."""
    if not evidence_text:
        return None, None
    idx = content.find(evidence_text)
    if idx != -1:
        return idx, idx + len(evidence_text)
    idx_lower = content.lower().find(evidence_text.lower())
    if idx_lower != -1:
        return idx_lower, idx_lower + len(evidence_text)
    return None, None


def normalize_annotation(raw: dict[str, Any], review_id: str, content: str) -> dict[str, Any]:
    """Validate and normalize model JSON output and compute span character offsets."""
    sentiment = _normalize_choice(raw.get("sentiment_label"), VALID_SENTIMENTS, "Neutral")
    emotion = _normalize_choice(raw.get("emotion_label"), VALID_EMOTIONS, "Neutral")
    evidence_status = _normalize_choice(raw.get("evidence_status"), VALID_EVIDENCE_STATUS, "Sufficient")
    confidence = _normalize_choice(raw.get("annotator_confidence"), VALID_CONFIDENCE, "Medium")

    spans_out: list[dict[str, Any]] = []
    raw_spans = raw.get("evidence_spans") or []
    if isinstance(raw_spans, list):
        for sp in raw_spans:
            if not isinstance(sp, dict):
                continue
            dim = _normalize_choice(sp.get("target_dimension"), VALID_DIMENSIONS, "Sentiment")
            target_label = sentiment if dim == "Sentiment" else emotion
            ev_text = str(sp.get("evidence_text") or "").strip()
            if not ev_text:
                continue
            ev_type = _normalize_choice(sp.get("evidence_type"), VALID_EVIDENCE_TYPES, "Explicit")
            start_char, end_char = find_char_offsets(content, ev_text)
            if start_char is not None and end_char is not None:
                # Preserve exact substring casing from original content
                ev_text = content[start_char:end_char]
            spans_out.append(
                {
                    "review_id": review_id,
                    "target_dimension": dim,
                    "target_label": target_label,
                    "evidence_text": ev_text,
                    "start_char": start_char,
                    "end_char": end_char,
                    "evidence_type": ev_type,
                }
            )

    return {
        "review_id": review_id,
        "sentiment_label": sentiment,
        "emotion_label": emotion,
        "evidence_spans": spans_out,
        "rationale": str(raw.get("rationale") or "").strip(),
        "evidence_status": evidence_status,
        "uncertainty_note": str(raw.get("uncertainty_note") or "").strip(),
        "annotator_confidence": confidence,
    }


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 90) -> dict[str, Any]:
    """Send POST JSON request using stdlib urllib with clear error reporting."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_gemini(review_id: str, content: str, model: str, api_key: str) -> dict[str, Any]:
    """Call Google Gemini REST API with JSON response mode."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    user_msg = f"review_id: {review_id}\nulasan: {content}"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    resp = _http_post_json(url, payload, {"Content-Type": "application/json"})
    text = resp["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_object(text)


def call_openai_compatible(
    url: str,
    review_id: str,
    content: str,
    model: str,
    api_key: str,
    extra_headers: dict[str, str] | None = None,
    use_json_mode: bool = True,
) -> dict[str, Any]:
    """Call OpenAI-compatible chat completions endpoint (Groq / OpenRouter)."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "Project-IR-BlindAnnotator/1.0",
    }
    if extra_headers:
        headers.update(extra_headers)
    user_msg = f"review_id: {review_id}\nulasan: {content}"
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    resp = _http_post_json(url, payload, headers)
    text = resp["choices"][0]["message"]["content"]
    return _extract_json_object(text)


def _invoke_single_model(provider: str, review_id: str, content: str, model: str, api_key: str) -> dict[str, Any]:
    """Invoke one specific model on the given provider."""
    if provider == "gemini":
        return call_gemini(review_id, content, model, api_key)
    if provider == "groq":
        return call_openai_compatible(
            "https://api.groq.com/openai/v1/chat/completions",
            review_id,
            content,
            model,
            api_key,
        )
    if provider == "openrouter":
        try:
            return call_openai_compatible(
                "https://openrouter.ai/api/v1/chat/completions",
                review_id,
                content,
                model,
                api_key,
                extra_headers={"X-Title": "Project-IR-BlindAnnotator"},
            )
        except urllib.error.HTTPError as err:
            if err.code == 400:
                # Some free OpenRouter models reject response_format=json_object
                return call_openai_compatible(
                    "https://openrouter.ai/api/v1/chat/completions",
                    review_id,
                    content,
                    model,
                    api_key,
                    extra_headers={"X-Title": "Project-IR-BlindAnnotator"},
                    use_json_mode=False,
                )
            raise
    raise ValueError(f"Unsupported provider: {provider}")


def call_provider_with_fallback(
    provider: str,
    review_id: str,
    content: str,
    candidates: list[str],
    api_key: str,
    max_retries_per_model: int = 2,
) -> tuple[dict[str, Any], str]:
    """Try model candidates in order with short retries; return (parsed_json, model_used)."""
    last_err: Exception | None = None
    for model in candidates:
        for attempt in range(max_retries_per_model):
            try:
                return _invoke_single_model(provider, review_id, content, model, api_key), model
            except urllib.error.HTTPError as err:
                body = err.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"HTTP {err.code} ({model}): {body[:250]}")
                if err.code in (400, 404):
                    print(f"  [fallback] {provider} model '{model}' unavailable (HTTP {err.code}), trying next...")
                    break
                if err.code in (429, 500, 502, 503, 504) and attempt < max_retries_per_model - 1:
                    if err.code == 429:
                        retry_after = err.headers.get("Retry-After") if err.headers else None
                        wait_s = int(retry_after) if (retry_after and retry_after.isdigit()) else 15 * (attempt + 1)
                    else:
                        wait_s = 2 ** (attempt + 1)
                    print(f"  [retry {attempt + 1}/{max_retries_per_model}] {provider}/{model} {review_id} -> HTTP {err.code}, wait {wait_s}s")
                    time.sleep(wait_s)
                    continue
                print(f"  [fallback] {provider} model '{model}' failed (HTTP {err.code}), trying next...")
                break
            except (ValueError, TimeoutError, OSError, urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError) as err:
                last_err = err
                if attempt < max_retries_per_model - 1:
                    wait_s = 2 ** (attempt + 1)
                    print(f"  [retry {attempt + 1}/{max_retries_per_model}] {provider}/{model} {review_id} -> {err}, wait {wait_s}s")
                    time.sleep(wait_s)
                    continue
                print(f"  [fallback] {provider} model '{model}' failed ({err}), trying next...")
                break
    raise RuntimeError(f"All candidate models failed for {provider} on {review_id}: {last_err}")


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load previously completed annotations from JSONL cache."""
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        cached[item["review_id"]] = item
    return cached


def append_cache(cache_path: Path, item: dict[str, Any]) -> None:
    """Append one completed annotation record to JSONL cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_excel_from_annotations(
    template_path: Path,
    output_path: Path,
    annotator_label: str,
    records_by_id: dict[str, dict[str, Any]],
) -> None:
    """Copy the official Excel template and populate Annotation_Label, Evidence_Span, Annotation_Notes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_path, output_path)
    wb = openpyxl.load_workbook(output_path)

    if "Petunjuk" in wb.sheetnames:
        wb["Petunjuk"]["A1"] = f"LEMBAR ANOTASI EVIDENCE-AWARE — {annotator_label}"

    ws_label = wb["Annotation_Label"]
    for row_idx in range(2, ws_label.max_row + 1):
        rid = ws_label.cell(row=row_idx, column=1).value
        if rid and str(rid).strip() in records_by_id:
            rec = records_by_id[str(rid).strip()]
            ws_label.cell(row=row_idx, column=3, value=rec["sentiment_label"])
            ws_label.cell(row=row_idx, column=4, value=rec["emotion_label"])

    ws_span = wb["Evidence_Span"]
    # Clear existing rows below header before writing sequential spans
    for row_idx in range(2, ws_span.max_row + 1):
        for col_idx in range(1, 8):
            ws_span.cell(row=row_idx, column=col_idx, value=None)

    span_row = 2
    for row_idx in range(2, ws_label.max_row + 1):
        rid = ws_label.cell(row=row_idx, column=1).value
        if not rid:
            continue
        rec = records_by_id.get(str(rid).strip())
        if not rec:
            continue
        for sp in rec.get("evidence_spans", []):
            ws_span.cell(row=span_row, column=1, value=sp["review_id"])
            ws_span.cell(row=span_row, column=2, value=sp["target_dimension"])
            ws_span.cell(row=span_row, column=3, value=sp["target_label"])
            ws_span.cell(row=span_row, column=4, value=sp["evidence_text"])
            ws_span.cell(row=span_row, column=5, value=sp["start_char"])
            ws_span.cell(row=span_row, column=6, value=sp["end_char"])
            ws_span.cell(row=span_row, column=7, value=sp["evidence_type"])
            span_row += 1

    ws_notes = wb["Annotation_Notes"]
    for row_idx in range(2, ws_notes.max_row + 1):
        rid = ws_notes.cell(row=row_idx, column=1).value
        if rid and str(rid).strip() in records_by_id:
            rec = records_by_id[str(rid).strip()]
            ws_notes.cell(row=row_idx, column=2, value=rec["rationale"])
            ws_notes.cell(row=row_idx, column=3, value=rec["evidence_status"])
            ws_notes.cell(row=row_idx, column=4, value=rec["uncertainty_note"])
            ws_notes.cell(row=row_idx, column=5, value=rec["annotator_confidence"])

    wb.save(output_path)
    wb.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind LLM annotation for 100 test reviews.")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["gemini", "groq", "openrouter"],
        choices=["gemini", "groq", "openrouter"],
        help="LLM providers to run.",
    )
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="Source blind Excel template.")
    parser.add_argument("--limit", type=int, default=0, help="Only process first N reviews (0 = all).")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay in seconds between API calls.")
    parser.add_argument("--gemini-model", default="", help="Override Gemini model name.")
    parser.add_argument("--groq-model", default="", help="Override Groq model name.")
    parser.add_argument("--openrouter-model", default="", help="Override OpenRouter model name.")
    parser.add_argument("--dry-run", action="store_true", help="Validate template & pipeline without API calls.")
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    reviews = read_reviews_from_template(args.template)
    if args.limit > 0:
        reviews = reviews[: args.limit]
    print(f"Loaded {len(reviews)} blind reviews from {args.template}")

    preferred_models = {
        "gemini": args.gemini_model or os.environ.get("GEMINI_MODEL") or "",
        "groq": args.groq_model or os.environ.get("GROQ_MODEL") or "",
        "openrouter": args.openrouter_model or os.environ.get("OPENROUTER_MODEL") or "",
    }
    env_keys = {
        "gemini": "GEMINI_API_KEY",
        "groq": "GROQ_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }

    if args.dry_run:
        sample = reviews[0]
        mock_raw = {
            "sentiment_label": "Positive",
            "emotion_label": "Happy",
            "evidence_spans": [
                {
                    "target_dimension": "Sentiment",
                    "target_label": "Positive",
                    "evidence_text": sample["content"][: min(15, len(sample["content"]))],
                    "evidence_type": "Explicit",
                }
            ],
            "rationale": "Dry-run check.",
            "evidence_status": "Sufficient",
            "uncertainty_note": "",
            "annotator_confidence": "High",
        }
        norm = normalize_annotation(mock_raw, sample["review_id"], sample["content"])
        print("Dry-run normalized sample:", json.dumps(norm, ensure_ascii=False))
        return

    for provider in args.providers:
        api_key = os.environ.get(env_keys[provider], "").strip()
        if not api_key or api_key.startswith("your_"):
            raise SystemExit(f"Missing {env_keys[provider]} in environment or .env file.")

        candidates = list(MODEL_CANDIDATES[provider])
        pref = preferred_models[provider].strip()
        if pref:
            candidates = [pref] + [m for m in candidates if m != pref]

        cache_path = CACHE_DIR / f"raw_{provider}.jsonl"
        excel_out = ROOT_DIR / "anotasi" / f"llm_{provider}.xlsx"
        cached = load_cache(cache_path)
        active_candidates = list(candidates)
        last_model = active_candidates[0]
        print(f"\n=== Provider: {provider} (candidates: {active_candidates}) | cached: {len(cached)}/{len(reviews)} ===")

        for idx, rev in enumerate(reviews, start=1):
            rid = rev["review_id"]
            if rid in cached:
                continue
            raw_resp, used_model = call_provider_with_fallback(
                provider, rid, rev["content"], active_candidates, api_key
            )
            last_model = used_model
            # Promote the working model to the front so subsequent reviews don't retry dead ones
            if active_candidates[0] != used_model:
                active_candidates = [used_model] + [m for m in active_candidates if m != used_model]

            norm = normalize_annotation(raw_resp, rid, rev["content"])
            norm["provider"] = provider
            norm["model"] = used_model
            append_cache(cache_path, norm)
            cached[rid] = norm
            print(f"  [{idx}/{len(reviews)}] {rid} ({used_model}) -> {norm['sentiment_label']} / {norm['emotion_label']} (spans={len(norm['evidence_spans'])})")
            if args.delay > 0:
                time.sleep(args.delay)

        write_excel_from_annotations(
            args.template,
            excel_out,
            f"LLM ({provider.upper()}: {last_model})",
            cached,
        )
        print(f"Saved Excel: {excel_out}")


if __name__ == "__main__":
    main()

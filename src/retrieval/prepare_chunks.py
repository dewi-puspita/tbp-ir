import argparse, json, re
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def split_markdown_sections(text):
    lines = text.splitlines()
    sections, current_title, current_level, buf = [], "Document", 0, []
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if m:
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    sections.append({"title": current_title, "level": current_level, "text": body})
            current_title, current_level, buf = m.group(2).strip(), len(m.group(1)), []
        else:
            buf.append(line)
    body = "\n".join(buf).strip()
    if body:
        sections.append({"title": current_title, "level": current_level, "text": body})
    return sections

def token_windows(tokenizer, text, chunk_size, overlap):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return []
    stride = chunk_size - overlap
    if stride <= 0:
        raise ValueError("Overlap harus lebih kecil dari chunk size.")
    windows = []
    for start in range(0, len(ids), stride):
        piece = ids[start:start + chunk_size]
        if not piece:
            break
        windows.append((start, start + len(piece), tokenizer.decode(piece, skip_special_tokens=True)))
        if start + chunk_size >= len(ids):
            break
    return windows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--e5-model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--fixed-size", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--output", default="retrieval/embedding/chunks")
    args = ap.parse_args()

    corpus = read_jsonl(Path(args.corpus))
    tokenizer = AutoTokenizer.from_pretrained(args.e5_model)
    reviews = [x for x in corpus if x.get("document_type") == "labeled_review"]
    policy = next(x for x in corpus if x.get("document_type") == "label_policy")
    out = Path(args.output)

    # Reviews are short evidence units: one review remains one chunk in all strategies.
    review_chunks = []
    for r in reviews:
        review_chunks.append({
            "chunk_id": f'{r["document_id"]}_C000',
            "document_id": r["document_id"],
            "document_type": "labeled_review",
            "content": r["content"],
            "domain": r.get("domain"),
            "sentiment": r.get("sentiment"),
            "emotion": r.get("emotion"),
            "source": r.get("source"),
            "policy_version": r.get("policy_version"),
            "section_id": None,
            "section_title": None,
            "parent_id": None,
            "chunk_strategy": "review_atomic"
        })

    sections = split_markdown_sections(policy["content"])

    # Fixed-size: pure token-window across the entire policy document (ignoring headings) for valid A1 contrast.
    fixed = list(review_chunks)
    for j, (s, e, chunk) in enumerate(token_windows(tokenizer, policy["content"], args.fixed_size, args.overlap)):
        fixed.append({
            "chunk_id": f'POLICY_FIXED_C{j:03d}',
            "document_id": policy["document_id"], "document_type": "label_policy",
            "content": chunk, "domain": None, "sentiment": None, "emotion": None,
            "source": policy["source"], "policy_version": policy["policy_version"],
            "section_id": None, "section_title": None,
            "parent_id": None, "token_start": s, "token_end": e,
            "chunk_strategy": "fixed"
        })

    # Heading-aware: each Markdown section is one chunk unless too long; long sections are windowed.
    heading = list(review_chunks)
    for i, sec in enumerate(sections, 1):
        text = f'## {sec["title"]}\n{sec["text"]}'
        windows = token_windows(tokenizer, text, 350, 40)
        for j, (s, e, chunk) in enumerate(windows):
            heading.append({
                "chunk_id": f'POLICY_HEADING_S{i:03d}_C{j:03d}',
                "document_id": policy["document_id"], "document_type": "label_policy",
                "content": chunk, "domain": None, "sentiment": None, "emotion": None,
                "source": policy["source"], "policy_version": policy["policy_version"],
                "section_id": f"S{i:03d}", "section_title": sec["title"],
                "parent_id": None, "token_start": s, "token_end": e,
                "chunk_strategy": "heading_aware"
            })

    # Hierarchical: index child sections/chunks, retaining parent heading path in metadata.
    hierarchical = list(review_chunks)
    parent_stack = []
    for i, sec in enumerate(sections, 1):
        level = max(1, sec["level"])
        parent_stack = parent_stack[:level-1]
        parent_stack.append(sec["title"])
        parent_path = " > ".join(parent_stack[:-1]) if len(parent_stack) > 1 else "ROOT"
        text = f'{parent_path}\n{sec["title"]}\n{sec["text"]}'
        windows = token_windows(tokenizer, text, 300, 40)
        for j, (s, e, chunk) in enumerate(windows):
            hierarchical.append({
                "chunk_id": f'POLICY_HIER_S{i:03d}_C{j:03d}',
                "document_id": policy["document_id"], "document_type": "label_policy",
                "content": chunk, "domain": None, "sentiment": None, "emotion": None,
                "source": policy["source"], "policy_version": policy["policy_version"],
                "section_id": f"S{i:03d}", "section_title": sec["title"],
                "parent_id": f'POLICY_PARENT_S{i:03d}', "parent_title": parent_path,
                "token_start": s, "token_end": e,
                "chunk_strategy": "hierarchical"
            })

    write_jsonl(fixed, out / "fixed_chunks.jsonl")
    write_jsonl(heading, out / "heading_aware_chunks.jsonl")
    write_jsonl(hierarchical, out / "hierarchical_chunks.jsonl")
    print("Chunk counts:", {"fixed": len(fixed), "heading_aware": len(heading), "hierarchical": len(hierarchical)})
    print("Catatan: review tetap satu unit; variasi chunking terutama diterapkan pada Label Policy.")

if __name__ == "__main__":
    main()

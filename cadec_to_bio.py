"""
Convert the CADEC corpus (text/ + original/) into a BIO-tagged CoNLL file,
suitable as input for both a BiLSTM+CRF (word2vec) pipeline and, after
subword re-tokenization, a BioBERT fine-tuning pipeline.

Expected input layout (matches the CADEC release):
    <cadec_root>/text/<POST_ID>.txt       raw forum post
    <cadec_root>/original/<POST_ID>.ann   brat-style standoff annotations

We only use text/ + original/ here. meddra/ and sct/ contain normalized
concept links (MedDRA PT codes, SNOMED CT codes) for the ADR entities only
-- useful later for error analysis / discussion, not needed for the NER
baseline itself.

Usage:
    python cadec_to_bio.py --cadec_root data --out_dir out --seed 42
"""

import argparse
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# CADEC entity types actually used in original/: Drug, ADR, Disease, Symptom, Finding
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass
class Entity:
    label: str
    start: int
    end: int
    text: str


def parse_ann_file(ann_path: Path) -> list[Entity]:
    """Parse a brat-style .ann file. Only T-lines (text-bound entities) matter
    for NER; R-lines (relations) and #-lines (notes) are skipped. CADEC
    occasionally has discontiguous spans written as 'start1 end1;start2 end2'
    -- each piece is kept as a separate contiguous mention of the same label,
    which is the standard simplification used in prior CADEC NER work."""
    entities = []
    if not ann_path.exists():
        return entities
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("T"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        label_and_spans = parts[1].split(" ", 1)
        label, span_str = label_and_spans[0], label_and_spans[1]
        mention_text = parts[2]
        for piece in span_str.split(";"):
            start_s, end_s = piece.split()
            entities.append(Entity(label, int(start_s), int(end_s), mention_text))
    return entities


def tokenize_with_offsets(text: str):
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def make_bio_tags(text: str, entities: list[Entity]):
    tokens = tokenize_with_offsets(text)
    tags = ["O"] * len(tokens)
    # longer entities first so nested/overlapping annotations don't get clobbered by a shorter one
    for ent in sorted(entities, key=lambda e: e.end - e.start, reverse=True):
        first = True
        for i, (_, tstart, tend) in enumerate(tokens):
            if tstart >= ent.start and tend <= ent.end and tags[i] == "O":
                tags[i] = f"B-{ent.label}" if first else f"I-{ent.label}"
                first = False
    return [t for t, _, _ in tokens], tags


def load_dataset(cadec_root: Path):
    text_dir, ann_dir = cadec_root / "text", cadec_root / "original"
    records = {}
    for txt_path in sorted(text_dir.glob("*.txt")):
        post_id = txt_path.stem
        text = txt_path.read_text(encoding="utf-8")
        entities = parse_ann_file(ann_dir / f"{post_id}.ann")
        tokens, tags = make_bio_tags(text, entities)
        records[post_id] = (tokens, tags)
    return records


def write_conll(records: dict, post_ids: list, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for pid in post_ids:
            tokens, tags = records[pid]
            for tok, tag in zip(tokens, tags):
                f.write(f"{tok}\t{tag}\n")
            f.write("\n")  # blank line = sentence/post boundary


def print_stats(records: dict):
    label_counts = Counter()
    n_tokens = 0
    for tokens, tags in records.values():
        n_tokens += len(tokens)
        for t in tags:
            if t.startswith("B-"):
                label_counts[t[2:]] += 1
    print(f"Posts: {len(records)} | Tokens: {n_tokens}")
    print("Entity mentions by type:")
    for label, count in label_counts.most_common():
        print(f"  {label:10s} {count}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadec_root", type=Path, default=Path("data"))
    ap.add_argument("--out_dir", type=Path, default=Path("out"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_frac", type=float, default=0.7)
    ap.add_argument("--dev_frac", type=float, default=0.15)
    args = ap.parse_args()

    records = load_dataset(args.cadec_root)
    print_stats(records)

    post_ids = list(records.keys())
    random.Random(args.seed).shuffle(post_ids)
    n = len(post_ids)
    n_train = int(n * args.train_frac)
    n_dev = int(n * args.dev_frac)
    splits = {
        "train": post_ids[:n_train],
        "dev": post_ids[n_train:n_train + n_dev],
        "test": post_ids[n_train + n_dev:],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, ids in splits.items():
        out_path = args.out_dir / f"{split_name}.conll"
        write_conll(records, ids, out_path)
        print(f"{split_name}: {len(ids)} posts -> {out_path}")


if __name__ == "__main__":
    main()
"""
Dictionary (lexicon) baseline for CADEC NER.

The "dictionary" here is built from the TRAINING set's own gold entities --
no external drug/ADR lexicon download needed, which keeps this at zero
extra data engineering. It is deliberately a memorization baseline: it can
only ever tag an entity it saw an identical surface form of during
training. That's the point -- it's the floor every smarter method
(BiLSTM/BioBERT/LLM) has to beat, and the size of the gap tells you how
much generalization (typos, paraphrases, unseen drug names) is actually
worth in this task.

Usage:
    python dictionary_baseline.py --conll_dir out --split dev
    python dictionary_baseline.py --conll_dir out --split test
Writes out/<split>.pred.conll (same token order, predicted tag column).
"""

import argparse
from pathlib import Path


def read_conll_posts(path: Path):
    """Yield one list of (token, tag) per post (blank line = post boundary)."""
    post = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "":
            if post:
                yield post
                post = []
            continue
        tok, tag = line.split("\t")
        post.append((tok, tag))
    if post:
        yield post


def build_lexicon(train_path: Path, max_ngram: int = 6):
    """label -> set of lowercased token-tuples seen as a full entity span."""
    lexicon = {}
    for post in read_conll_posts(train_path):
        i = 0
        while i < len(post):
            tok, tag = post[i]
            if tag.startswith("B-"):
                label = tag[2:]
                span_toks = [tok.lower()]
                j = i + 1
                while j < len(post) and post[j][1] == f"I-{label}":
                    span_toks.append(post[j][0].lower())
                    j += 1
                lexicon.setdefault(label, set()).add(tuple(span_toks))
                i = j
            else:
                i += 1
    max_len = max((len(s) for spans in lexicon.values() for s in spans), default=1)
    return lexicon, min(max_len, max_ngram)


def tag_post(tokens, lexicon, max_ngram):
    tags = ["O"] * len(tokens)
    lowered = [t.lower() for t in tokens]
    i = 0
    while i < len(tokens):
        matched = False
        for n in range(max_ngram, 0, -1):  # longest match first
            if i + n > len(tokens):
                continue
            ngram = tuple(lowered[i : i + n])
            for label, spans in lexicon.items():
                if ngram in spans:
                    tags[i] = f"B-{label}"
                    for k in range(1, n):
                        tags[i + k] = f"I-{label}"
                    i += n
                    matched = True
                    break
            if matched:
                break
        if not matched:
            i += 1
    return tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conll_dir", type=Path, default=Path("out"))
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--max_ngram", type=int, default=6)
    args = ap.parse_args()

    lexicon, max_ngram = build_lexicon(args.conll_dir / "train.conll", args.max_ngram)
    total_entries = sum(len(v) for v in lexicon.values())
    print(f"Lexicon built: {total_entries} entity strings across {len(lexicon)} labels (max n-gram={max_ngram})")

    in_path = args.conll_dir / f"{args.split}.conll"
    out_path = args.conll_dir / f"{args.split}.pred.conll"
    with out_path.open("w", encoding="utf-8") as f:
        for post in read_conll_posts(in_path):
            tokens = [tok for tok, _ in post]
            pred_tags = tag_post(tokens, lexicon, max_ngram)
            for tok, tag in zip(tokens, pred_tags):
                f.write(f"{tok}\t{tag}\n")
            f.write("\n")
    print(f"Predictions written -> {out_path}")


if __name__ == "__main__":
    main()
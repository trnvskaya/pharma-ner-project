"""
Span-level NER evaluation, shared by all four methods (dictionary,
BiLSTM, BioBERT, LLM few-shot) so Results numbers are directly comparable.

Uses seqeval (standard for CoNLL-style NER: exact boundary + type match,
same convention used across the NER literature) -- pip install seqeval.

Usage:
    python evaluate_conll.py --gold out/dev.conll --pred out/dev.pred.conll
"""

import argparse
from pathlib import Path

from seqeval.metrics import classification_report, f1_score, precision_score, recall_score


def read_tags(path: Path):
    """One list of tags per post (blank line = post boundary)."""
    posts, post = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "":
            if post:
                posts.append(post)
                post = []
            continue
        _, tag = line.split("\t")
        post.append(tag)
    if post:
        posts.append(post)
    return posts


def filter_labels(posts, keep_labels):
    """Collapse any tag whose label isn't in keep_labels down to 'O', in both
    gold and pred, so precision/recall/F1 are computed on just those types."""
    if not keep_labels:
        return posts
    keep = set(keep_labels)
    filtered = []
    for post in posts:
        new_post = []
        for tag in post:
            if tag == "O" or tag[2:] in keep:
                new_post.append(tag)
            else:
                new_post.append("O")
        filtered.append(new_post)
    return filtered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--labels", type=str, default=None,
                     help="comma-separated labels to score, e.g. 'Drug,ADR' (default: all)")
    args = ap.parse_args()

    gold_posts = read_tags(args.gold)
    pred_posts = read_tags(args.pred)
    if len(gold_posts) != len(pred_posts):
        raise ValueError(
            f"Post count mismatch: gold has {len(gold_posts)}, pred has {len(pred_posts)} "
            "-- did you run the model on the matching split?"
        )
    for i, (g, p) in enumerate(zip(gold_posts, pred_posts)):
        if len(g) != len(p):
            raise ValueError(f"Token count mismatch in post {i}: gold={len(g)}, pred={len(p)}")

    keep_labels = args.labels.split(",") if args.labels else None
    if keep_labels:
        gold_posts = filter_labels(gold_posts, keep_labels)
        pred_posts = filter_labels(pred_posts, keep_labels)
        print(f"(scoring restricted to: {', '.join(keep_labels)})\n")

    print(f"Micro  P/R/F1: {precision_score(gold_posts, pred_posts, zero_division=0):.3f} / "
          f"{recall_score(gold_posts, pred_posts, zero_division=0):.3f} / "
          f"{f1_score(gold_posts, pred_posts, zero_division=0):.3f}\n")
    print(classification_report(gold_posts, pred_posts, digits=3, zero_division=0))


if __name__ == "__main__":
    main()
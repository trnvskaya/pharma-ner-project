"""
Inference for the LoRA-finetuned LLM: generate the JSON entity list for every
post of a split, align it back to tokens, and write a normal .conll prediction
file (same format as every other model in the project).

Usage (needs `pip install mlx-lm`, Apple Silicon):
    python sft_predict.py --model mlx-community/Qwen2.5-7B-Instruct-4bit \
        --adapter out/lora_adapter --split dev
    python sft_predict.py --model ... --adapter out/lora_adapter --split test

Writes out/<split>.llm_lora.pred.conll and prints how many generations could
not be parsed as JSON (those posts are predicted as all-O, never skipped, so
token counts always match the gold file).
"""

import argparse
import json
from pathlib import Path

from ner_sft_utils import (
    SYSTEM_PROMPT, align_entities_to_tokens, parse_llm_json, read_conll_posts, user_message,
)


def predict_split(posts, generate_fn):
    """posts: list of (words, gold_tags). generate_fn(words) -> raw model text.
    Returns (list of predicted tag lists, number of unparseable generations)."""
    all_tags, n_bad = [], 0
    for words, _ in posts:
        raw = generate_fn(words)
        entities, ok = parse_llm_json(raw)
        if not ok:
            n_bad += 1
        all_tags.append(align_entities_to_tokens(words, entities))
    return all_tags, n_bad


def write_conll(posts, all_tags, out_path: Path):
    with out_path.open("w", encoding="utf-8") as f:
        for (words, _), tags in zip(posts, all_tags):
            for w, t in zip(words, tags):
                f.write(f"{w}\t{t}\n")
            f.write("\n")


def make_mlx_generate_fn(model_name: str, adapter_path: str, max_tokens: int):
    from mlx_lm import generate, load  # imported lazily so the helpers above stay testable anywhere

    model, tokenizer = load(model_name, adapter_path=adapter_path)

    def generate_fn(words):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(words)},
        ]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)

    return generate_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="same base model id that was used for training")
    ap.add_argument("--adapter", default="out/lora_adapter")
    ap.add_argument("--conll_dir", type=Path, default=Path("out"))
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="only first N posts (quick smoke test)")
    args = ap.parse_args()

    posts = list(read_conll_posts(args.conll_dir / f"{args.split}.conll"))
    if args.limit:
        posts = posts[: args.limit]
    print(f"{len(posts)} posts from {args.split}.conll")

    base_fn = make_mlx_generate_fn(args.model, args.adapter, args.max_tokens)
    bad_log = []

    def generate_fn(words):
        raw = base_fn(words)
        if not parse_llm_json(raw)[1]:
            bad_log.append((" ".join(words), raw))
        return raw

    try:
        from tqdm import tqdm
        posts_iter = tqdm(posts, desc="generating")
    except ImportError:
        posts_iter = posts

    all_tags, n_bad = [], 0
    for words, tags in posts_iter:
        t, b = predict_split([(words, tags)], generate_fn)
        all_tags.extend(t)
        n_bad += b

    out_path = args.conll_dir / f"{args.split}.llm_lora.pred.conll"
    write_conll(posts, all_tags, out_path)
    print(f"Unparseable generations: {n_bad}/{len(posts)}")
    if bad_log:
        bad_path = args.conll_dir / f"{args.split}.llm_bad_generations.txt"
        with bad_path.open("w", encoding="utf-8") as f:
            for text, raw in bad_log:
                f.write(f"=== POST ({len(text.split())} words) ===\n{text}\n--- RAW OUTPUT ---\n{raw}\n\n")
        print(f"Raw unparseable outputs saved -> {bad_path}")
    print(f"Predictions written -> {out_path}")
    if args.limit:
        print("NOTE: --limit was used, so this file has fewer posts than the gold file; "
              "evaluate_conll.py will refuse it. Re-run without --limit for real numbers.")


if __name__ == "__main__":
    main()
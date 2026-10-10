"""
Build the chat-format JSONL files that `mlx_lm.lora` trains on, from the same
out/train.conll and out/dev.conll used by every other model in the project
(so the comparison stays apples-to-apples).

    train.jsonl  <- out/train.conll   (875 posts)
    valid.jsonl  <- out/dev.conll     (187 posts, used only for loss monitoring)

The test split is deliberately NOT written: it is only touched at inference
time by sft_predict.py, so there is no way for it to leak into training.

Usage:
    python prepare_sft_data.py --conll_dir out --out_dir out/sft_data
"""

import argparse
import json
from pathlib import Path

from ner_sft_utils import SYSTEM_PROMPT, extract_entities, read_conll_posts, user_message


def build_split(conll_path: Path, out_path: Path):
    n, n_ents = 0, 0
    with out_path.open("w", encoding="utf-8") as f:
        for words, tags in read_conll_posts(conll_path):
            ents = extract_entities(words, tags)
            record = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message(words)},
                    {"role": "assistant", "content": json.dumps(ents, ensure_ascii=False)},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
            n_ents += len(ents)
    print(f"{out_path}: {n} posts, {n_ents} entities")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conll_dir", type=Path, default=Path("out"))
    ap.add_argument("--out_dir", type=Path, default=Path("out/sft_data"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_split(args.conll_dir / "train.conll", args.out_dir / "train.jsonl")
    build_split(args.conll_dir / "dev.conll", args.out_dir / "valid.jsonl")


if __name__ == "__main__":
    main()
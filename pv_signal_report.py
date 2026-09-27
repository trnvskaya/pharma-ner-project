"""
Pharmacovigilance-style signal detection (PRR) on top of extracted
Drug/ADR entities -- no drug-label reference data needed, everything is
computed from co-occurrence patterns within your own corpus.

Can run on:
  1) GOLD entities straight from original/*.ann
  2) MODEL PREDICTIONS from a CoNLL file (e.g. out/dev.ensemble_weighted.pred.conll)

Usage:
    # On model predictions:
    python pv_signal_report.py --pred out/dev.ensemble_weighted.pred.conll --min_count 3

    # On gold annotations:
    python pv_signal_report.py --cadec_root data --min_count 3

    # Also dump the full table to CSV for plotting:
    python pv_signal_report.py --pred out/test.ensemble_weighted.pred.conll --min_count 2 --out_csv out/prr_table.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def normalize(text: str) -> str:
    return text.strip().lower()


def extract_entities_from_tokens(words, tags):
    """Reconstructs multi-token BIO entities into coherent text strings."""
    entities = []
    current_tokens = []
    current_label = None

    for word, tag in zip(words, tags):
        if tag.startswith("B-"):
            if current_label and current_tokens:
                entities.append((current_label, " ".join(current_tokens)))
            current_label = tag[2:]
            current_tokens = [word]
        elif tag.startswith("I-"):
            label = tag[2:]
            if label == current_label:
                current_tokens.append(word)
            else:
                if current_label and current_tokens:
                    entities.append((current_label, " ".join(current_tokens)))
                current_label = label
                current_tokens = [word]
        else:
            if current_label and current_tokens:
                entities.append((current_label, " ".join(current_tokens)))
            current_label = None
            current_tokens = []

    if current_label and current_tokens:
        entities.append((current_label, " ".join(current_tokens)))

    return entities


def load_entities_from_conll(pred_path: Path):
    records = {}
    current_words = []
    current_tags = []
    post_idx = 1

    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_words:
                    post_id = f"post_{post_idx}"
                    records[post_id] = extract_entities_from_tokens(current_words, current_tags)
                    post_idx += 1
                    current_words = []
                    current_tags = []
                continue
            parts = line.split("\t")
            if len(parts) == 2:
                word, tag = parts
                current_words.append(word)
                current_tags.append(tag)

        if current_words:
            post_id = f"post_{post_idx}"
            records[post_id] = extract_entities_from_tokens(current_words, current_tags)

    return records


def load_entities_from_ann(cadec_root: Path):
    from cadec_to_bio import parse_ann_file

    text_dir, ann_dir = cadec_root / "text", cadec_root / "original"
    records = {}
    for txt_path in sorted(text_dir.glob("*.txt")):
        post_id = txt_path.stem
        entities = parse_ann_file(ann_dir / f"{post_id}.ann")
        records[post_id] = [(e.label, e.text) for e in entities]
    return records


def build_post_sets(records):
    post_sets = {}
    for post_id, entities in records.items():
        drugs = {normalize(t) for lbl, t in entities if lbl == "Drug"}
        adrs = {normalize(t) for lbl, t in entities if lbl == "ADR"}
        post_sets[post_id] = (drugs, adrs)
    return post_sets


def compute_prr_table(post_sets, min_count=3):
    all_drug_posts = defaultdict(set)
    all_adr_posts = defaultdict(set)
    all_posts = set(post_sets.keys())

    for post_id, (drugs, adrs) in post_sets.items():
        for d in drugs:
            all_drug_posts[d].add(post_id)
        for r in adrs:
            all_adr_posts[r].add(post_id)

    pairs = defaultdict(set)
    for post_id, (drugs, adrs) in post_sets.items():
        for d in drugs:
            for r in adrs:
                pairs[(d, r)].add(post_id)

    n_total = len(all_posts)
    rows = []
    for (drug, adr), co_posts in pairs.items():
        a = len(co_posts)
        if a < min_count:
            continue
        b = len(all_drug_posts[drug]) - a
        c = len(all_adr_posts[adr]) - a
        d = n_total - a - b - c
        if b <= 0 or c <= 0 or d <= 0:
            continue
        prr = (a / (a + b)) / (c / (c + d))
        chi2 = (n_total * (abs(a * d - b * c) - n_total / 2) ** 2) / (
            (a + b) * (c + d) * (a + c) * (b + d)
        )
        is_signal = prr >= 2 and chi2 >= 4 and a >= min_count
        rows.append(
            {
                "drug": drug,
                "adr": adr,
                "co_reports": a,
                "prr": round(prr, 2),
                "chi2": round(chi2, 2),
                "signal": is_signal,
            }
        )
    rows.sort(key=lambda r: (-r["signal"], -r["prr"]))
    return rows


def print_table(rows, top_n=20):
    print(f"{'drug':20s}{'adr':20s}{'a':>5s}{'PRR':>8s}{'chi2':>8s}  signal")
    for r in rows[:top_n]:
        flag = "  <-- SIGNAL" if r["signal"] else ""
        print(f"{r['drug'][:19]:20s}{r['adr'][:19]:20s}{r['co_reports']:5d}{r['prr']:8.2f}{r['chi2']:8.2f}{flag}")


def write_csv(rows, out_path: Path):
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["drug", "adr", "co_reports", "prr", "chi2", "signal"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Full PRR table written -> {out_path} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=None, help="Path to predicted CoNLL file")
    ap.add_argument("--cadec_root", type=Path, default=Path("data"), help="Path to gold CADEC root")
    ap.add_argument("--min_count", type=int, default=3)
    ap.add_argument("--top_n", type=int, default=20)
    ap.add_argument("--out_csv", type=Path, default=None, help="Optionally dump the full table to CSV (for plotting)")
    args = ap.parse_args()

    if args.pred:
        print(f"Running PRR signal detection on PREDICTIONS: {args.pred}")
        records = load_entities_from_conll(args.pred)
    else:
        print(f"Running PRR signal detection on GOLD annotations from: {args.cadec_root}")
        records = load_entities_from_ann(args.cadec_root)

    post_sets = build_post_sets(records)
    rows = compute_prr_table(post_sets, min_count=args.min_count)
    print_table(rows, top_n=args.top_n)

    if args.out_csv:
        write_csv(rows, args.out_csv)


if __name__ == "__main__":
    main()
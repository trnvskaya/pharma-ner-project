"""
Pharmacovigilance-style signal detection (PRR) on top of extracted
Drug/ADR entities -- no drug-label reference data needed, everything is
computed from co-occurrence patterns within your own corpus (same idea
used by regulators screening spontaneous-report databases like FAERS).

For each (drug, adr) pair that co-occurs in at least `min_count` posts,
we build the 2x2 contingency table:

                adr present   adr absent
    drug present     a             b
    drug absent      c             d

and compute:
    PRR   = (a / (a+b)) / (c / (c+d))
    chi2  = Yates-corrected chi-square for that table

Signal rule (common MHRA-style screening threshold):
    PRR >= 2  AND  chi2 >= 4  AND  co-occurrence count >= min_count

This can run on GOLD entities (to sanity-check the method, as done here)
or on a trained model's PREDICTED entities -- same input shape either way:
    records: dict[post_id -> list of (label, text)]

Usage:
    python pv_signal_report.py --cadec_root data --min_count 3
"""

import argparse
from collections import defaultdict
from pathlib import Path


def normalize(text: str) -> str:
    return text.strip().lower()


def load_entities_from_ann(cadec_root: Path):
    """Gold entities straight from original/*.ann, reusing the same parser
    as cadec_to_bio.py. Swap this loader for one reading model predictions
    once you have a trained NER model -- everything downstream is unchanged."""
    from cadec_to_bio import parse_ann_file

    text_dir, ann_dir = cadec_root / "text", cadec_root / "original"
    records = {}
    for txt_path in sorted(text_dir.glob("*.txt")):
        post_id = txt_path.stem
        entities = parse_ann_file(ann_dir / f"{post_id}.ann")
        records[post_id] = [(e.label, e.text) for e in entities]
    return records


def build_post_sets(records):
    """post_id -> (set of normalized drug mentions, set of normalized adr mentions)"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadec_root", type=Path, default=Path("data"))
    ap.add_argument("--min_count", type=int, default=3)
    ap.add_argument("--top_n", type=int, default=20)
    args = ap.parse_args()

    records = load_entities_from_ann(args.cadec_root)
    post_sets = build_post_sets(records)
    rows = compute_prr_table(post_sets, min_count=args.min_count)
    print_table(rows, top_n=args.top_n)


if __name__ == "__main__":
    main()
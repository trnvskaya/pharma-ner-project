import argparse
from pathlib import Path
from collections import defaultdict
from dataset import read_conll

DATA_DIR = Path("out")

def load_tags(filepath):
    all_tags = []
    for _, tags in read_conll(filepath):
        all_tags.append(tags)
    return all_tags

# Class-level F1 weights measured empirically on dev
MODEL_WEIGHTS = {
    "pubmedbert": {
        "ADR": 0.710,
        "Drug": 0.931,
        "Disease": 0.211,
        "Finding": 0.282,
        "Symptom": 0.651,
        "O": 0.950,
    },
    "biobert_v2": {
        "ADR": 0.670,
        "Drug": 0.922,
        "Disease": 0.187,
        "Finding": 0.296,
        "Symptom": 0.321,
        "O": 0.930,
    },
    "bilstm": {
        "ADR": 0.606,
        "Drug": 0.879,
        "Disease": 0.242,
        "Finding": 0.000,
        "Symptom": 0.380,
        "O": 0.910,
    }
}

def get_tag_weight(model_name, tag):
    if tag == "O":
        # Slight discount on O to prevent false-negative smothering
        return MODEL_WEIGHTS[model_name]["O"] * 0.85
    base_class = tag.split("-")[1]
    w = MODEL_WEIGHTS[model_name].get(base_class, 0.3)
    # Give B- tags a tiny bonus to encourage clean span starts
    return w * 1.05 if tag.startswith("B-") else w

def weighted_vote(pm_tag, b2_tag, lstm_tag):
    scores = defaultdict(float)
    scores[pm_tag] += get_tag_weight("pubmedbert", pm_tag)
    scores[b2_tag] += get_tag_weight("biobert_v2", b2_tag)
    scores[lstm_tag] += get_tag_weight("bilstm", lstm_tag)
    
    # Return tag with highest accumulated weighted score
    return max(scores.items(), key=lambda x: x[1])[0]

def sanitize_bio_sequence(tags):
    sanitized = []
    prev_tag = "O"
    for tag in tags:
        if tag.startswith("I-"):
            entity_type = tag[2:]
            if not (prev_tag == f"B-{entity_type}" or prev_tag == f"I-{entity_type}"):
                tag = f"B-{entity_type}"
        sanitized.append(tag)
        prev_tag = tag
    return sanitized

def run_ensemble(split: str = "test"):
    gold_data = list(read_conll(DATA_DIR / f"{split}.conll"))
    
    pm_tags = load_tags(DATA_DIR / f"{split}.pubmedbert.pred.conll")
    b2_tags = load_tags(DATA_DIR / f"{split}.biobert_v2.pred.conll")
    lstm_tags = load_tags(DATA_DIR / f"{split}.bilstm.pred.conll")
    
    out_path = DATA_DIR / f"{split}.ensemble_weighted.pred.conll"
    
    with open(out_path, "w", encoding="utf-8") as f:
        for i, (words, _) in enumerate(gold_data):
            p_pm = pm_tags[i]
            p_b2 = b2_tags[i]
            p_lstm = lstm_tags[i]
            
            voted_tags = []
            for w_idx in range(len(words)):
                tag = weighted_vote(p_pm[w_idx], p_b2[w_idx], p_lstm[w_idx])
                voted_tags.append(tag)
            
            clean_tags = sanitize_bio_sequence(voted_tags)
            
            for word, tag in zip(words, clean_tags):
                f.write(f"{word}\t{tag}\n")
            f.write("\n")
            
    print(f"Weighted Ensemble written -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"])
    args = parser.parse_args()
    run_ensemble(args.split)
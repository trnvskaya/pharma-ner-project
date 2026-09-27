import argparse
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from dataset import read_conll, build_vocabs, UNK_TOKEN
from model import BiLSTM_CRF

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DATA_DIR = Path("out")

# --- 1. SPAN EXTRACTION & EVALUATION LOGIC ---
def extract_spans(tags):
    spans = []
    current_entity = None
    start = -1
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if current_entity:
                spans.append((current_entity, start, i - 1))
            current_entity = tag[2:]
            start = i
        elif tag.startswith("I-"):
            ent = tag[2:]
            if current_entity != ent:
                if current_entity:
                    spans.append((current_entity, start, i - 1))
                current_entity = ent
                start = i
        else:
            if current_entity:
                spans.append((current_entity, start, i - 1))
                current_entity = None
                start = -1
    if current_entity:
        spans.append((current_entity, start, len(tags) - 1))
    return spans

def compute_metrics(gold_file: Path, pred_file: Path):
    gold_data = list(read_conll(gold_file))
    pred_data = list(read_conll(pred_file))

    strict_tp, strict_fp, strict_fn = 0, 0, 0
    rel_tp, rel_fp, rel_fn = 0, 0, 0

    for (_, g_tags), (_, p_tags) in zip(gold_data, pred_data):
        g_spans = extract_spans(g_tags)
        p_spans = extract_spans(p_tags)

        # Strict matching
        g_strict_set = set(g_spans)
        p_strict_set = set(p_spans)
        tp_s = len(g_strict_set & p_strict_set)
        strict_tp += tp_s
        strict_fp += len(p_strict_set) - tp_s
        strict_fn += len(g_strict_set) - tp_s

        # Relaxed matching (span overlap with identical entity type)
        matched_g = set()
        matched_p = set()
        for p_idx, (p_type, p_start, p_end) in enumerate(p_spans):
            for g_idx, (g_type, g_start, g_end) in enumerate(g_spans):
                if p_type == g_type and max(p_start, g_start) <= min(p_end, g_end):
                    matched_p.add(p_idx)
                    matched_g.add(g_idx)

        rel_tp += len(matched_p)
        rel_fp += len(p_spans) - len(matched_p)
        rel_fn += len(g_spans) - len(matched_g)

    def calc(tp, fp, fn):
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    _, _, strict_f1 = calc(strict_tp, strict_fp, strict_fn)
    _, _, rel_f1 = calc(rel_tp, rel_fp, rel_fn)
    return strict_f1, rel_f1

# --- 2. ENSEMBLE WEIGHTS & UTILITIES ---
MODEL_WEIGHTS = {
    "pubmedbert": {"ADR": 0.710, "Drug": 0.931, "Disease": 0.211, "Finding": 0.282, "Symptom": 0.651, "O": 0.950},
    "biobert_v2": {"ADR": 0.670, "Drug": 0.922, "Disease": 0.187, "Finding": 0.296, "Symptom": 0.321, "O": 0.930},
    "bilstm":     {"ADR": 0.606, "Drug": 0.879, "Disease": 0.242, "Finding": 0.000, "Symptom": 0.380, "O": 0.910}
}

def get_tag_weight(model_name: str, tag: str) -> float:
    if tag == "O":
        return MODEL_WEIGHTS[model_name]["O"] * 0.85
    base_class = tag.split("-")[1]
    w = MODEL_WEIGHTS[model_name].get(base_class, 0.3)
    return w * 1.05 if tag.startswith("B-") else w

def weighted_vote(pm_tag: str, b2_tag: str, lstm_tag: str) -> str:
    scores = defaultdict(float)
    scores[pm_tag] += get_tag_weight("pubmedbert", pm_tag)
    scores[b2_tag] += get_tag_weight("biobert_v2", b2_tag)
    scores[lstm_tag] += get_tag_weight("bilstm", lstm_tag)
    return max(scores.items(), key=lambda x: x[1])[0]

def sanitize_bio_sequence(tags: list) -> list:
    sanitized = []
    prev_tag = "O"
    for tag in tags:
        if tag.startswith("I-"):
            entity = tag[2:]
            if not (prev_tag == f"B-{entity}" or prev_tag == f"I-{entity}"):
                tag = f"B-{entity}"
        sanitized.append(tag)
        prev_tag = tag
    return sanitized

# --- 3. MODEL INFERENCE ---
def predict_transformer(checkpoint_dir: Path, samples: list, out_path: Path):
    print(f"-> Running Transformer inference from {checkpoint_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint_dir).to(DEVICE)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    all_preds = []

    with open(out_path, "w", encoding="utf-8") as f_out:
        with torch.no_grad():
            for words, _ in samples:
                encoding = tokenizer(
                    words,
                    is_split_into_words=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )
                input_ids = encoding["input_ids"].to(DEVICE)
                attention_mask = encoding["attention_mask"].to(DEVICE)

                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds = torch.argmax(logits, dim=-1).squeeze(0).tolist()

                word_ids = encoding.word_ids(batch_index=0)
                word_pred_map = {}
                for idx, wid in enumerate(word_ids):
                    if wid is not None and wid not in word_pred_map:
                        word_pred_map[wid] = preds[idx]

                sent_tags = []
                for wid, word in enumerate(words):
                    tag_id = word_pred_map.get(wid, 2)
                    tag = id2label.get(tag_id, "O")
                    if tag == "<PAD>":
                        tag = "O"
                    sent_tags.append(tag)
                    f_out.write(f"{word}\t{tag}\n")
                f_out.write("\n")
                all_preds.append(sent_tags)

    return all_preds

def predict_bilstm(samples: list, train_conll: Path, model_path: Path, out_path: Path):
    print(f"-> Running BiLSTM-CRF inference from {model_path}...")
    word_vocab, tag_vocab, char_vocab = build_vocabs(train_conll)

    model = BiLSTM_CRF(
        vocab_size=len(word_vocab),
        num_tags=len(tag_vocab),
        embedding_dim=100,
        hidden_dim=256,
        char_vocab_size=len(char_vocab),
        pretrained_embeddings=None,
        dropout=0.5
    ).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    all_preds = []
    with open(out_path, "w", encoding="utf-8") as f_out:
        with torch.no_grad():
            for words, _ in samples:
                word_indices = [word_vocab.w2i.get(w.lower(), word_vocab.w2i[UNK_TOKEN]) for w in words]
                char_indices = [[char_vocab.w2i.get(ch, char_vocab.w2i[UNK_TOKEN]) for ch in w] for w in words]

                max_word_len = max(max((len(c) for c in char_indices), default=3), 3)
                char_tensor = torch.zeros((1, len(words), max_word_len), dtype=torch.long)
                for w_idx, w_chars in enumerate(char_indices):
                    char_tensor[0, w_idx, :len(w_chars)] = torch.tensor(w_chars, dtype=torch.long)

                word_tensor = torch.tensor([word_indices], dtype=torch.long).to(DEVICE)
                char_tensor = char_tensor.to(DEVICE)
                mask = (word_tensor != word_vocab.w2i["<PAD>"]).byte()

                best_paths = model(word_tensor, char_inputs=char_tensor, mask=mask)
                pred_indices = best_paths[0]

                sent_tags = []
                for w, pred_idx in zip(words, pred_indices):
                    tag = tag_vocab.i2w[pred_idx]
                    sent_tags.append(tag)
                    f_out.write(f"{w}\t{tag}\n")
                f_out.write("\n")
                all_preds.append(sent_tags)

    return all_preds

# --- 4. MAIN ENTRY POINT ---
def main():
    parser = argparse.ArgumentParser(description="One-click full test inference and evaluation.")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"])
    args = parser.parse_args()

    split = args.split
    gold_path = DATA_DIR / f"{split}.conll"
    train_path = DATA_DIR / "train.conll"

    samples = list(read_conll(gold_path))
    print(f"\nProcessing {len(samples)} sequences from {gold_path} on {DEVICE}...\n")

    p_pub = DATA_DIR / f"{split}.pubmedbert.pred.conll"
    p_bio = DATA_DIR / f"{split}.biobert_v2.pred.conll"
    p_lstm = DATA_DIR / f"{split}.bilstm.pred.conll"
    p_ens = DATA_DIR / f"{split}.ensemble_weighted.pred.conll"

    # 1. PubMedBERT
    pm_tags = predict_transformer(DATA_DIR / "pubmedbert_ner/checkpoint-440", samples, p_pub)

    # 2. BioBERT v2
    bio_tags = predict_transformer(DATA_DIR / "biobert_ner_v2/checkpoint-440", samples, p_bio)

    # 3. BiLSTM
    lstm_tags = predict_bilstm(samples, train_path, DATA_DIR / "best_bilstm.pt", p_lstm)

    # 4. Ensemble
    print(f"-> Building weighted ensemble -> {p_ens}...")
    with open(p_ens, "w", encoding="utf-8") as f_out:
        for i, (words, _) in enumerate(samples):
            voted = [
                weighted_vote(pm_tags[i][w], bio_tags[i][w], lstm_tags[i][w])
                for w in range(len(words))
            ]
            clean = sanitize_bio_sequence(voted)
            for word, tag in zip(words, clean):
                f_out.write(f"{word}\t{tag}\n")
            f_out.write("\n")

    # 5. Output Summary Table
    models = [
        ("BiLSTM-CRF", p_lstm),
        ("BioBERT v2", p_bio),
        ("PubMedBERT", p_pub),
        ("Weighted Ensemble", p_ens)
    ]

    print("\n" + "="*50)
    print(f"{'MODEL':<20} | {'STRICT F1':<12} | {'RELAXED F1':<12}")
    print("="*50)

    for name, path in models:
        s_f1, r_f1 = compute_metrics(gold_path, path)
        print(f"{name:<20} | {s_f1:<12.4f} | {r_f1:<12.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
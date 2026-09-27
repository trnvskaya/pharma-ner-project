import argparse
from pathlib import Path
from dataset import read_conll

def extract_spans(tags):
    """
    Extracts spans as a list of dicts:
    [{'label': 'ADR', 'start': 2, 'end': 4}, ...]
    """
    spans = []
    current_label = None
    start_idx = None
    
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if current_label:
                spans.append({"label": current_label, "start": start_idx, "end": i})
            current_label = tag[2:]
            start_idx = i
        elif tag.startswith("I-"):
            label = tag[2:]
            if label != current_label:
                if current_label:
                    spans.append({"label": current_label, "start": start_idx, "end": i})
                current_label = label
                start_idx = i
        else:
            if current_label:
                spans.append({"label": current_label, "start": start_idx, "end": i})
            current_label = None
            start_idx = None
            
    if current_label:
        spans.append({"label": current_label, "start": start_idx, "end": len(tags)})
        
    return spans

def compute_metrics(gold_spans_list, pred_spans_list, mode="strict"):
    tp = 0
    fp = 0
    fn = 0
    
    for gold_spans, pred_spans in zip(gold_spans_list, pred_spans_list):
        matched_gold = set()
        matched_pred = set()
        
        for p_idx, p in enumerate(pred_spans):
            for g_idx, g in enumerate(gold_spans):
                if p["label"] != g["label"]:
                    continue
                
                if mode == "strict":
                    is_match = (p["start"] == g["start"] and p["end"] == g["end"])
                else: # relaxed: any token overlap
                    is_match = max(p["start"], g["start"]) < min(p["end"], g["end"])
                    
                if is_match and g_idx not in matched_gold and p_idx not in matched_pred:
                    matched_gold.add(g_idx)
                    matched_pred.add(p_idx)
                    tp += 1
                    break
                    
        fp += len(pred_spans) - len(matched_pred)
        fn += len(gold_spans) - len(matched_gold)
        
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path("out/dev.conll"))
    parser.add_argument("--pred", type=Path, default=Path("out/dev.ensemble_weighted.pred.conll"))
    args = parser.parse_args()
    
    gold_data = list(read_conll(args.gold))
    pred_data = list(read_conll(args.pred))
    
    gold_spans = [extract_spans(tags) for _, tags in gold_data]
    pred_spans = [extract_spans(tags) for _, tags in pred_data]
    
    p_strict, r_strict, f1_strict = compute_metrics(gold_spans, pred_spans, mode="strict")
    p_relax, r_relax, f1_relax = compute_metrics(gold_spans, pred_spans, mode="relaxed")
    
    print("=" * 45)
    print(f"Evaluation File: {args.pred.name}")
    print("=" * 45)
    print(f"STRICT (Exact Boundary Match):")
    print(f"  Precision: {p_strict:.4f} | Recall: {r_strict:.4f} | F1: {f1_strict:.4f}")
    print("-" * 45)
    print(f"RELAXED (Token-Overlap / Partial Match):")
    print(f"  Precision: {p_relax:.4f} | Recall: {r_relax:.4f} | F1: {f1_relax:.4f}")
    print("=" * 45)

if __name__ == "__main__":
    main()
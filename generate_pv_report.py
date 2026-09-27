import argparse
import csv
import json
from pathlib import Path
from dataset import read_conll

DATA_DIR = Path("out")

def extract_entities(words, tags):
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

def build_pv_dossier(pred_file: Path, split_name: str):
    out_json = DATA_DIR / f"pv_triage_feed_{split_name}.json"
    out_csv = DATA_DIR / f"pv_regulatory_cases_{split_name}.csv"

    records = []
    case_id = 1000

    for words, tags in read_conll(pred_file):
        case_id += 1
        raw_text = " ".join(words)
        extracted = extract_entities(words, tags)

        drugs = list(dict.fromkeys([e[1] for e in extracted if e[0] == "Drug"]))
        adrs = list(dict.fromkeys([e[1] for e in extracted if e[0] == "ADR"]))
        symptoms = list(dict.fromkeys([e[1] for e in extracted if e[0] == "Symptom"]))
        findings = list(dict.fromkeys([e[1] for e in extracted if e[0] == "Finding"]))
        diseases = list(dict.fromkeys([e[1] for e in extracted if e[0] == "Disease"]))

        is_actionable_candidate = len(drugs) > 0 and (len(adrs) > 0 or len(symptoms) > 0)

        record = {
            "case_id": f"PV-CADEC-{case_id}",
            "is_icsr_candidate": is_actionable_candidate,
            "suspect_drugs": drugs,
            "reported_adrs": adrs,
            "associated_symptoms": symptoms,
            "clinical_findings": findings,
            "underlying_conditions": diseases,
            "raw_narrative": raw_text
        }
        records.append(record)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    actionable_cases = [r for r in records if r["is_icsr_candidate"]]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Case ID", "Suspect Drug(s)", "Reported ADRs", "Unattributed Symptoms", "Narrative Snippet"])
        for c in actionable_cases:
            writer.writerow([
                c["case_id"],
                "; ".join(c["suspect_drugs"]),
                "; ".join(c["reported_adrs"]),
                "; ".join(c["associated_symptoms"]),
                (c["raw_narrative"][:100] + "...") if len(c["raw_narrative"]) > 100 else c["raw_narrative"]
            ])

    print(f"Processed {len(records)} posts from {pred_file.name}.")
    print(f"Found {len(actionable_cases)} actionable ICSR candidates (Drug + Reaction).")
    print(f"Exported JSON feed -> {out_json}")
    print(f"Exported Triage CSV -> {out_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, default=DATA_DIR / "test.ensemble_weighted.pred.conll")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()
    build_pv_dossier(args.pred, args.split)
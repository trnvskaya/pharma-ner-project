import json
import re
from pathlib import Path
from tqdm import tqdm
import ollama
from dataset import read_conll

DATA_DIR = Path("out")
MODEL_NAME = "llama3.1:8b"

SYSTEM_PROMPT = """You are an expert clinical pharmacovigilance annotator analyzing informal patient forum posts.
Extract all clinical and medical entities into a valid JSON list of objects.
Each object must have:
- "text": the exact substring from the text
- "label": exactly one of ["Drug", "ADR", "Disease", "Finding", "Symptom"]

Definitions:
- Drug: medications, branded drugs, biological products, active ingredients (e.g., Lipitor, prednisone, aspirin).
- ADR (Adverse Drug Reaction): harmful, unintended reactions caused by a drug (e.g., severe muscle pain, nausea, brain fog).
- Disease: pre-existing medical conditions, chronic illnesses, diagnoses (e.g., arthritis, hypertension, high cholesterol).
- Finding: clinical test results, biological observations, or measurements (e.g., high liver enzymes, elevated CPK).
- Symptom: patient complaints or physiological manifestations not explicitly attributed as an adverse drug effect.

Return ONLY the raw JSON list, no conversational filler, markdown formatting, or explanations."""

FEW_SHOT_EXAMPLES = [
    {
        "text": "I was prescribed Lipitor for high cholesterol and within two weeks developed extreme muscle soreness in both legs.",
        "entities": [
            {"text": "Lipitor", "label": "Drug"},
            {"text": "high cholesterol", "label": "Disease"},
            {"text": "extreme muscle soreness", "label": "ADR"}
        ]
    },
    {
        "text": "Doctor tested my blood and noted elevated liver enzymes so I had to stop the statins.",
        "entities": [
            {"text": "elevated liver enzymes", "label": "Finding"},
            {"text": "statins", "label": "Drug"}
        ]
    },
    {
        "text": "Suffering from severe fatigue and dry mouth after starting 20mg voltaren.",
        "entities": [
            {"text": "severe fatigue", "label": "ADR"},
            {"text": "dry mouth", "label": "ADR"},
            {"text": "voltaren", "label": "Drug"}
        ]
    }
]

def build_messages(post_text: str):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f"Text: {ex['text']}"})
        messages.append({"role": "assistant", "content": json.dumps(ex["entities"])})
    messages.append({"role": "user", "content": f"Text: {post_text}"})
    return messages

def parse_llm_json(response_text: str):
    clean_text = re.sub(r"^```(?:json)?\s*", "", response_text.strip(), flags=re.MULTILINE)
    clean_text = re.sub(r"```$", "", clean_text.strip(), flags=re.MULTILINE)
    match = re.search(r"\[.*\]", clean_text, re.DOTALL)
    if match:
        clean_text = match.group(0)
    try:
        data = json.loads(clean_text)
        if isinstance(data, list):
            valid = []
            for item in data:
                if isinstance(item, dict) and "text" in item and "label" in item:
                    label = str(item["label"]).strip()
                    if label in ["Drug", "ADR", "Disease", "Finding", "Symptom"]:
                        valid.append({"text": str(item["text"]).strip().lower(), "label": label})
            return valid
    except Exception:
        pass
    return []

def align_entities_to_tokens(words, entities):
    tags = ["O"] * len(words)
    lower_words = [w.lower() for w in words]
    
    # Sort by character length descending so longer spans take precedence
    entities_sorted = sorted(entities, key=lambda x: len(x["text"]), reverse=True)
    
    for ent in entities_sorted:
        ent_text = ent["text"]
        ent_tokens = ent_text.split()
        if not ent_tokens:
            continue
        
        k = len(ent_tokens)
        for i in range(len(words) - k + 1):
            window = lower_words[i : i + k]
            # Match token window or substring containment
            if window == ent_tokens or " ".join(window) == ent_text:
                if all(tags[i + j] == "O" for j in range(k)):
                    tags[i] = f"B-{ent['label']}"
                    for j in range(1, k):
                        tags[i + j] = f"I-{ent['label']}"
    return tags

def main():
    dev_posts = list(read_conll(DATA_DIR / "dev.conll"))
    out_pred_path = DATA_DIR / "dev.llama3.pred.conll"
    
    print(f"Loaded {len(dev_posts)} evaluation posts from {DATA_DIR / 'dev.conll'}")
    print(f"Beginning zero/few-shot extraction with {MODEL_NAME}...")

    with open(out_pred_path, "w", encoding="utf-8") as f:
        for words, _ in tqdm(dev_posts, desc="Evaluating posts"):
            post_text = " ".join(words)
            messages = build_messages(post_text)
            
            try:
                response = ollama.chat(
                    model=MODEL_NAME,
                    messages=messages,
                    options={"temperature": 0.0}
                )
                raw_content = response["message"]["content"]
                extracted_entities = parse_llm_json(raw_content)
            except Exception as e:
                extracted_entities = []
            
            pred_tags = align_entities_to_tokens(words, extracted_entities)
            
            for word, tag in zip(words, pred_tags):
                f.write(f"{word}\t{tag}\n")
            f.write("\n")

    print(f"\nPredictions written to {out_pred_path}")

if __name__ == "__main__":
    main()
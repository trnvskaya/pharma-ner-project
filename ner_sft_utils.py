"""
Shared helpers for the LoRA-finetuned-LLM NER pipeline (generative NER).

The model reads a post (tokens joined by single spaces -- exactly the token
sequence from the .conll files) and must output a JSON list of entities IN
ORDER OF APPEARANCE:
    [{"text": "severe muscle pain", "label": "ADR"}, ...]
Predictions are mapped back to token-level BIO tags with a left-to-right
cursor, so repeated mentions ("pain ... pain") are matched sequentially
instead of all at once, and the output is a normal .conll file that plugs
into evaluate_conll.py / evaluate_relaxed.py / the ensemble unchanged.
"""

import json
import re
from pathlib import Path

LABELS = ["Drug", "ADR", "Disease", "Finding", "Symptom"]

SYSTEM_PROMPT = (
    "You are an expert clinical pharmacovigilance annotator. Extract all entities from an informal "
    "patient forum post as a JSON list, in order of appearance. Each item has \"text\" (copied exactly "
    "from the post, tokens separated by single spaces) and \"label\" (one of: Drug, ADR, Disease, "
    "Finding, Symptom). Output only the JSON list; output [] if there are no entities."
)


def read_conll_posts(path: Path):
    """Yield (words, tags) per post; blank line = post boundary."""
    words, tags = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() == "":
            if words:
                yield words, tags
                words, tags = [], []
            continue
        w, t = line.split("\t")
        words.append(w)
        tags.append(t)
    if words:
        yield words, tags


def extract_entities(words, tags):
    """BIO tags -> ordered list of {"text", "label"} (text = tokens joined by a space)."""
    entities, cur_tokens, cur_label = [], [], None

    def flush():
        if cur_label and cur_tokens:
            entities.append({"text": " ".join(cur_tokens), "label": cur_label})

    for w, t in zip(words, tags):
        if t.startswith("B-"):
            flush()
            cur_label, cur_tokens = t[2:], [w]
        elif t.startswith("I-"):
            lab = t[2:]
            if lab == cur_label and cur_tokens:
                cur_tokens.append(w)
            else:
                flush()
                cur_label, cur_tokens = lab, [w]
        else:
            flush()
            cur_label, cur_tokens = None, []
    flush()
    return entities


def user_message(words):
    return f"Text: {' '.join(words)}"


_OBJ_RE = re.compile(r'\{\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"label"\s*:\s*"([^"]*)"\s*\}')


def _clean_entities(data):
    out = []
    for item in data:
        if isinstance(item, dict) and "text" in item and "label" in item:
            label = str(item["label"]).strip()
            text = str(item["text"]).strip()
            if label in LABELS and text:
                out.append({"text": text, "label": label})
    return out


def parse_llm_json(response_text: str):
    """Return (entities, ok). ok=False means the output was not a complete valid JSON list
    (e.g. generation got stuck in a repetition loop and was cut off by max_tokens). In that
    case every COMPLETE {"text","label"} object found before the break is still returned,
    so the entities generated before the failure are not thrown away."""
    clean = re.sub(r"^```(?:json)?\s*", "", response_text.strip())
    clean = re.sub(r"\s*```$", "", clean)
    start, end = clean.find("["), clean.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(clean[start:end + 1])
            if isinstance(data, list):
                return _clean_entities(data), True
        except Exception:
            pass
    # salvage complete objects from truncated / malformed output
    salvaged = []
    for m in _OBJ_RE.finditer(clean):
        try:
            text = json.loads('"' + m.group(1) + '"')
        except Exception:
            continue
        salvaged.append({"text": text, "label": m.group(2)})
    return _clean_entities(salvaged), False


def _find(lower_words, lower_toks, tags, start):
    k = len(lower_toks)
    for i in range(start, len(lower_words) - k + 1):
        if lower_words[i:i + k] == lower_toks and all(t == "O" for t in tags[i:i + k]):
            return i
    return None


def align_entities_to_tokens(words, entities):
    """Left-to-right cursor alignment of ordered entity strings onto the token sequence."""
    tags = ["O"] * len(words)
    lower_words = [w.lower() for w in words]
    cursor = 0
    for ent in entities:
        toks = [t.lower() for t in ent["text"].split()]
        if not toks:
            continue
        pos = _find(lower_words, toks, tags, cursor)
        if pos is None:  # model listed it out of order -> fall back to a search from the start
            pos = _find(lower_words, toks, tags, 0)
        if pos is None:  # text not found in the post (hallucinated / altered) -> drop
            continue
        tags[pos] = f"B-{ent['label']}"
        for j in range(1, len(toks)):
            tags[pos + j] = f"I-{ent['label']}"
        cursor = pos + len(toks)
    return tags
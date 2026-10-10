import json, tempfile
from pathlib import Path

from ner_sft_utils import (extract_entities, align_entities_to_tokens, parse_llm_json,
                           read_conll_posts, user_message)
from sft_predict import predict_split, write_conll
from prepare_sft_data import build_split

# 1. round-trip on tricky synthetic posts
cases = {
    "repeated": (["pain", "in", "back", ",", "pain", "in", "leg", "."],
                 ["B-ADR", "I-ADR", "I-ADR", "O", "B-ADR", "I-ADR", "I-ADR", "O"]),
    "adjacent": (["nausea", "vomiting", "Lipitor", "Lipitor"],
                 ["B-ADR", "B-ADR", "B-Drug", "B-Drug"]),
    "mixed": (["I", "took", "Paracetamol", "and", "had", "severe", "nausea", "."],
              ["O", "O", "B-Drug", "O", "O", "B-Symptom", "I-Symptom", "O"]),
    "empty": (["hello", "world"], ["O", "O"]),
    "drug_in_adr": (["Lipitor", "gave", "me", "Lipitor", "rash"],
                    ["B-Drug", "O", "O", "B-Drug", "B-ADR"]),
}
for name, (w, t) in cases.items():
    ents = extract_entities(w, t)
    back = align_entities_to_tokens(w, ents)
    assert back == t, (name, ents, back, t)
    assert len(back) == len(w)
print("round-trip OK")

# 2. parsing
good = '[{"text": "nausea", "label": "ADR"}]'
assert parse_llm_json(good) == ([{"text": "nausea", "label": "ADR"}], True)
fenced = "```json\n" + good + "\n```"
assert parse_llm_json(fenced)[1]
assert parse_llm_json("Sure! " + good + " done")[1]
assert parse_llm_json("[]") == ([], True)
e, ok = parse_llm_json('[{"text": "x", "label": "BOGUS"}]')
assert e == [], e
e, ok = parse_llm_json("not json at all")
assert e == [] and not ok
e, ok = parse_llm_json('[{"text": "nausea", "label": "ADR"')  # truncated
print("truncated ->", e, ok)
print("parse OK")

# 3. hallucinated entity must be dropped, length preserved
w = ["I", "felt", "dizzy"]
tags = align_entities_to_tokens(w, [{"text": "headache", "label": "ADR"}, {"text": "dizzy", "label": "ADR"}])
assert tags == ["O", "O", "B-ADR"], tags
print("hallucination OK")

# 4. end to end with oracle generator
tmp = Path(tempfile.mkdtemp())
conll = tmp / "dev.conll"
with conll.open("w") as f:
    for w, t in cases.values():
        for a, b in zip(w, t):
            f.write(f"{a}\t{b}\n")
        f.write("\n")
posts = list(read_conll_posts(conll))
assert len(posts) == len(cases)
lookup = {tuple(w): t for w, t in posts}
gen = lambda words: json.dumps(extract_entities(list(words), lookup[tuple(words)]))
pred, bad = predict_split(posts, gen)
assert bad == 0 and pred == [t for _, t in posts]
out = tmp / "dev.llm_lora.pred.conll"
write_conll(posts, pred, out)
assert [t for _, t in read_conll_posts(out)] == [t for _, t in posts]
# garbage generator -> all-O, counted
pred, bad = predict_split(posts, lambda w: "garbage")
assert bad == len(posts) and all(set(p) == {"O"} for p in pred)
# 5. SFT data file
build_split(conll, tmp / "train.jsonl")
rec = json.loads((tmp / "train.jsonl").read_text().splitlines()[0])
assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]
json.loads(rec["messages"][2]["content"])
print("end-to-end OK")

# 6. salvage of a repetition-loop truncated generation
w = "After taking lipitor my resting pulse jumped and lipitor again".split()
loop = ('[{"text": "lipitor", "label": "Drug"}, {"text": "resting pulse", "label": "ADR"}'
        + ', {"text": "lipitor", "label": "Drug"}' * 30 + ', {"text":')
e, ok = parse_llm_json(loop)
assert not ok and e[0]["text"] == "lipitor" and e[1]["text"] == "resting pulse", e
tags = align_entities_to_tokens(w, e)
assert tags == ["O", "O", "B-Drug", "O", "B-ADR", "I-ADR", "O", "O", "B-Drug", "O"], tags
assert parse_llm_json("garbage")[0] == []
print("salvage OK")
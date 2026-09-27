import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModel,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from torchcrf import CRF   # pytorch-crf -- the SAME package your BiLSTM already
                           # uses successfully. Do NOT `pip install torchcrf`
                           # again if it's missing: that name collides on PyPI
                           # with a different, incompatible package ("TorchCRF").
                           # If needed, install with `pip install pytorch-crf`.
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score
from dataset import read_conll, build_vocabs

MODEL_NAME = "dmis-lab/biobert-v1.1"
DATA_DIR = Path("out")


class BertCRFForTokenClassification(nn.Module):
    """BioBERT encoder + linear tag head + CRF layer.

    Training: loss is the CRF negative log-likelihood (not plain per-token
    cross-entropy) -- this makes the model learn valid BIO transitions
    (e.g. an I-Drug is only cheap right after a B-Drug/I-Drug) as part of
    the objective, instead of purely independent per-token decisions.

    Compatible with the existing Trainer/compute_metrics setup with ZERO
    changes there: forward() still returns a full-size "logits" tensor
    (same shape/semantics as AutoModelForTokenClassification), used for the
    per-epoch eval metric during training (argmax is a fine, cheap proxy
    for picking the best checkpoint).

    For the FINAL predictions that go into your results table, use
    .crf_decode(...) instead of argmax(logits) -- that runs the CRF's
    Viterbi decoding, giving the globally best-scoring valid tag sequence
    rather than each position's independently-best tag.
    """

    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)
        self.num_labels = num_labels

    def _emissions(self, input_ids, attention_mask):
        sequence_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)[0]
        sequence_output = self.dropout(sequence_output)
        return self.classifier(sequence_output)  # [B, L, num_labels]

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        emissions = self._emissions(input_ids, attention_mask)
        loss = None
        if labels is not None:
            # Drop position 0 ([CLS]) so the CRF's required "mask[:, 0] all
            # True" lines up with the first REAL token, not the special one.
            crf_emissions = emissions[:, 1:, :]
            crf_labels = labels[:, 1:].clone()
            mask = crf_labels != -100
            crf_labels = crf_labels.masked_fill(~mask, 0)  # dummy valid id where masked; ignored via mask
            loss = -self.crf(crf_emissions, crf_labels, mask=mask, reduction="mean")
        return {"loss": loss, "logits": emissions}

    @torch.no_grad()
    def crf_decode(self, input_ids, attention_mask):
        """Viterbi-decoded tag ids, one list per example. Each list's index 0
        corresponds to the FIRST REAL token (position 1 in the full sequence,
        since [CLS] at position 0 is dropped) -- callers must shift by -1
        when mapping back to word_ids() from the full tokenized sequence."""
        self.eval()
        emissions = self._emissions(input_ids, attention_mask)
        crf_emissions = emissions[:, 1:, :]
        mask = attention_mask[:, 1:].bool()
        return self.crf.decode(crf_emissions, mask=mask)


def prepare_huggingface_dataset(conll_path, tag_vocab):
    words_list, tags_list = [], []
    for words, tags in read_conll(conll_path):
        words_list.append(words)
        tags_list.append([tag_vocab.w2i.get(t, 0) for t in tags])
    return Dataset.from_dict({"tokens": words_list, "ner_tags": tags_list})

def tokenize_and_align_labels(examples, tokenizer, b_to_i):
    tokenized_inputs = tokenizer(
        examples["tokens"], truncation=True, is_split_into_words=True, max_length=512
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                # Propagate I- tags to subwords instead of masking with -100
                label_ids.append(b_to_i[label[word_idx]])
            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs

def compute_metrics(p, i2w):
    """Per-epoch eval during training only -- cheap argmax proxy, used just
    to pick the best checkpoint. The FINAL reported numbers use crf_decode
    in the writing block below, not this function."""
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [i2w[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [i2w[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    return {
        "precision": precision_score(true_labels, true_predictions, zero_division=0),
        "recall": recall_score(true_labels, true_predictions, zero_division=0),
        "f1": f1_score(true_labels, true_predictions, zero_division=0),
    }

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training Hardware Initialized: {device}")

    _, tag_vocab, _ = build_vocabs(DATA_DIR / "train.conll")
    i2w = tag_vocab.i2w

    b_to_i = {}
    for tag, idx in tag_vocab.w2i.items():
        if tag.startswith("B-"):
            i_tag = "I-" + tag[2:]
            b_to_i[idx] = tag_vocab.w2i.get(i_tag, idx)
        else:
            b_to_i[idx] = idx

    print("Downloading BioBERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = prepare_huggingface_dataset(DATA_DIR / "train.conll", tag_vocab)
    dev_ds = prepare_huggingface_dataset(DATA_DIR / "dev.conll", tag_vocab)

    train_tokenized = train_ds.map(
        lambda x: tokenize_and_align_labels(x, tokenizer, b_to_i),
        batched=True
    )
    dev_tokenized = dev_ds.map(
        lambda x: tokenize_and_align_labels(x, tokenizer, b_to_i),
        batched=True
    )

    print("Downloading BioBERT pre-trained weights...")
    model = BertCRFForTokenClassification(MODEL_NAME, num_labels=len(tag_vocab))

    training_args = TrainingArguments(
        output_dir="out/biobert_ner_v2_crf",
        eval_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=8,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        label_names=["labels"],  # needed for Trainer to recognize labels with a custom (non-HF) model
    )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=dev_tokenized,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=lambda p: compute_metrics(p, i2w)
    )

    print("Starting BioBERT+CRF fine-tuning...")
    trainer.train()

    pred_path = DATA_DIR / "dev.biobert_v2_crf.pred.conll"
    print(f"\nWriting CRF-decoded predictions to {pred_path}...")
    model.eval()
    model_device = next(model.parameters()).device

    with open(pred_path, "w", encoding="utf-8") as f:
        for words, _ in read_conll(DATA_DIR / "dev.conll"):
            enc = tokenizer(
                words, is_split_into_words=True, truncation=True,
                max_length=512, return_tensors="pt"
            )
            input_ids = enc["input_ids"].to(model_device)
            attention_mask = enc["attention_mask"].to(model_device)
            word_ids = enc.word_ids(0)

            decoded = model.crf_decode(input_ids, attention_mask)[0]

            seen = set()
            pred_list = []
            for pos, wid in enumerate(word_ids):
                if wid is None or wid in seen:
                    continue
                seen.add(wid)
                # decoded[] dropped position 0 ([CLS]), so full-sequence
                # position `pos` corresponds to decoded[pos - 1]
                pred_list.append(i2w[decoded[pos - 1]])

            if len(pred_list) < len(words):
                pred_list.extend(["O"] * (len(words) - len(pred_list)))

            for word, pred_tag in zip(words, pred_list):
                f.write(f"{word}\t{pred_tag}\n")
            f.write("\n")

    print(f"Done -> {pred_path}")

if __name__ == "__main__":
    main()
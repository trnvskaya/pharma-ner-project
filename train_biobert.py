import torch
import numpy as np
from pathlib import Path
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorForTokenClassification
)
from datasets import Dataset
from seqeval.metrics import f1_score, precision_score, recall_score
from dataset import read_conll, build_vocabs

# Configuration
MODEL_NAME = "dmis-lab/biobert-v1.1"
DATA_DIR = Path("out")

def prepare_huggingface_dataset(conll_path, tag_vocab):
    """Converts CoNLL formatting into the Hugging Face Dataset object."""
    words_list = []
    tags_list = []
    for words, tags in read_conll(conll_path):
        words_list.append(words)
        tags_list.append([tag_vocab.w2i.get(t, 0) for t in tags])
    
    return Dataset.from_dict({"tokens": words_list, "ner_tags": tags_list})

def tokenize_and_align_labels(examples, tokenizer):
    """Aligns BIO tags with WordPiece subwords, applying -100 to continuations."""
    tokenized_inputs = tokenizer(
        examples["tokens"], truncation=True, is_split_into_words=True, max_length=256
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                # Special tokens like [CLS] and [SEP] get -100
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                # Only label the first subword of a given word
                label_ids.append(label[word_idx])
            else:
                # Subsequent subwords get -100 to bypass the loss function
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs

def compute_metrics(p, i2w):
    """Decodes integer predictions back to BIO tags for Evaluation."""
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

    print("Downloading BioBERT tokenizer and aligning subwords...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    train_ds = prepare_huggingface_dataset(DATA_DIR / "train.conll", tag_vocab)
    dev_ds = prepare_huggingface_dataset(DATA_DIR / "dev.conll", tag_vocab)

    train_tokenized = train_ds.map(lambda x: tokenize_and_align_labels(x, tokenizer), batched=True)
    dev_tokenized = dev_ds.map(lambda x: tokenize_and_align_labels(x, tokenizer), batched=True)

    print("Downloading BioBERT pre-trained weights...")
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=len(tag_vocab),
        id2label=i2w,
        label2id=tag_vocab.w2i
    )

    training_args = TrainingArguments(
        output_dir="out/biobert_ner",
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1"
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

    print("Starting fine-tuning...")
    trainer.train() 

    pred_path = DATA_DIR / "dev.biobert.pred.conll"
    print(f"\nWriting predictions to {pred_path}...")
    predictions, labels, _ = trainer.predict(dev_tokenized)
    predictions = np.argmax(predictions, axis=2)

    with open(pred_path, "w", encoding="utf-8") as f:
        for i, (words, _) in enumerate(read_conll(DATA_DIR / "dev.conll")):
            # Reconstruct sentence by filtering out the -100 subword continuations
            pred_list = [i2w[p] for (p, l) in zip(predictions[i], labels[i]) if l != -100]
            
            # --- FIX: Pad any truncated tokens with "O" ---
            if len(pred_list) < len(words):
                pred_list.extend(["O"] * (len(words) - len(pred_list)))
            # ----------------------------------------------
            
            for word, pred_tag in zip(words, pred_list):
                f.write(f"{word}\t{pred_tag}\n")
            f.write("\n")

if __name__ == "__main__":
    main()
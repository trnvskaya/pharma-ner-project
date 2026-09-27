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

# PubMedBERT pre-trained from scratch on biomedical text
MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
DATA_DIR = Path("out")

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
                label_ids.append(b_to_i[label[word_idx]])
            previous_word_idx = word_idx
            
        labels.append(label_ids)
        
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

def compute_metrics(p, i2w):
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

    print("Downloading PubMedBERT tokenizer...")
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

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=len(tag_vocab),
        id2label=i2w,
        label2id=tag_vocab.w2i
    )

    training_args = TrainingArguments(
        output_dir="out/pubmedbert_ner",
        eval_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=8,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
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

    print("Starting PubMedBERT fine-tuning...")
    trainer.train()

    pred_path = DATA_DIR / "dev.pubmedbert.pred.conll"
    print(f"\nWriting fixed predictions to {pred_path}...")
    predictions, labels, _ = trainer.predict(dev_tokenized)
    pred_ids = np.argmax(predictions, axis=2)

    with open(pred_path, "w", encoding="utf-8") as f:
        for i, (words, _) in enumerate(read_conll(DATA_DIR / "dev.conll")):
            enc = tokenizer(
                words, truncation=True, is_split_into_words=True, max_length=512
            )
            word_ids = enc.word_ids()
            sentence_preds = pred_ids[i]
            
            word_level_tags = []
            previous_word_idx = None
            for token_idx, word_idx in enumerate(word_ids):
                if word_idx is None:
                    continue
                if word_idx != previous_word_idx:
                    word_level_tags.append(i2w[sentence_preds[token_idx]])
                previous_word_idx = word_idx
                
            if len(word_level_tags) < len(words):
                word_level_tags.extend(["O"] * (len(words) - len(word_level_tags)))
            elif len(word_level_tags) > len(words):
                word_level_tags = word_level_tags[:len(words)]
                
            for word, pred_tag in zip(words, word_level_tags):
                f.write(f"{word}\t{pred_tag}\n")
            f.write("\n")

    print(f"Predictions successfully written -> {pred_path}")

if __name__ == "__main__":
    main()
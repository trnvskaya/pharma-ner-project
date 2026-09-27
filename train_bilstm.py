import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from pathlib import Path
from seqeval.metrics import f1_score

from dataset import build_vocabs, CADECDataset, collate_fn, read_conll, UNK_TOKEN
from model import BiLSTM_CRF


def compute_oversample_weights(dataset: CADECDataset, tag_vocab, boost_labels=("Disease", "Symptom"), boost_factor=5.0):
    """One weight per training post: boost_factor if it contains at least one
    entity of a rare/low-support label, else 1.0. Fed into a
    WeightedRandomSampler so those posts get drawn (with replacement) more
    often per epoch -- more gradient signal on the few examples that exist,
    without touching the data on disk or the dev/test splits."""
    boost_tag_ids = {
        tag_vocab.w2i[t] for t in tag_vocab.w2i
        if t.startswith("B-") and t[2:] in boost_labels
    }
    weights = []
    for _, tag_indices, _ in dataset.data:
        has_rare = any(t.item() in boost_tag_ids for t in tag_indices)
        weights.append(boost_factor if has_rare else 1.0)
    return weights


def evaluate(model, dev_path, word_vocab, tag_vocab, char_vocab, device):
    model.eval()
    gold_tags, pred_tags = [], []
    
    for words_str, tags_str in read_conll(dev_path):
        word_indices = [word_vocab.w2i.get(w.lower(), word_vocab.w2i[UNK_TOKEN]) for w in words_str]
        char_indices = [[char_vocab.w2i.get(ch, char_vocab.w2i[UNK_TOKEN]) for ch in w] for w in words_str]
        
        max_word_len = max(max(len(c) for c in char_indices), 3)
        char_tensor = torch.zeros((1, len(words_str), max_word_len), dtype=torch.long)
        for w_idx, w_chars in enumerate(char_indices):
            char_tensor[0, w_idx, :len(w_chars)] = torch.tensor(w_chars, dtype=torch.long)
            
        word_tensor = torch.tensor([word_indices], dtype=torch.long).to(device)
        char_tensor = char_tensor.to(device)
        mask = (word_tensor != word_vocab.w2i["<PAD>"]).byte()
        
        with torch.no_grad():
            best_paths = model(word_tensor, char_inputs=char_tensor, mask=mask)
            pred_indices = best_paths[0]
            
        gold_tags.append(tags_str)
        pred_tags.append([tag_vocab.i2w[idx] for idx in pred_indices])
        
    return f1_score(gold_tags, pred_tags)

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}")

    EMBED_DIM = 100
    HIDDEN_DIM = 256
    BATCH_SIZE = 32
    EPOCHS = 16
    LR = 1.5e-3
    RARE_BOOST_FACTOR = 5.0  # try 3-8 if you want to tune it

    data_dir = Path("out")
    train_path = data_dir / "train.conll"
    dev_path = data_dir / "dev.conll"
    pred_path = data_dir / "dev.bilstm.pred.conll"
    best_model_path = data_dir / "best_bilstm.pt"

    word_vocab, tag_vocab, char_vocab = build_vocabs(train_path)
    train_dataset = CADECDataset(train_path, word_vocab, tag_vocab, char_vocab)

    weights = compute_oversample_weights(train_dataset, tag_vocab, boost_factor=RARE_BOOST_FACTOR)
    n_boosted = sum(1 for w in weights if w > 1.0)
    print(f"Oversampling: {n_boosted}/{len(weights)} train posts contain Disease/Symptom, "
          f"boosted {RARE_BOOST_FACTOR}x")
    sampler = WeightedRandomSampler(weights, num_samples=len(train_dataset), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate_fn)

    # Initialize model without pretrained embeddings
    model = BiLSTM_CRF(
        vocab_size=len(word_vocab),
        num_tags=len(tag_vocab),
        embedding_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        char_vocab_size=len(char_vocab),
        pretrained_embeddings=None, 
        dropout=0.5
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    best_dev_f1 = 0.0

    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for words, tags, lengths, chars in train_loader:
            words, tags, chars = words.to(device), tags.to(device), chars.to(device)
            mask = (words != word_vocab.w2i["<PAD>"]).byte()
            
            optimizer.zero_grad()
            loss = model(words, char_inputs=chars, tags=tags, mask=mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        dev_f1 = evaluate(model, dev_path, word_vocab, tag_vocab, char_vocab, device)
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | Dev F1: {dev_f1:.4f}")
        
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            torch.save(model.state_dict(), best_model_path)

    print(f"\nBest Dev F1 achieved: {best_dev_f1:.4f}. Writing best predictions...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    with pred_path.open("w", encoding="utf-8") as f:
        for words_str, _ in read_conll(dev_path):
            word_indices = [word_vocab.w2i.get(w.lower(), word_vocab.w2i[UNK_TOKEN]) for w in words_str]
            char_indices = [[char_vocab.w2i.get(ch, char_vocab.w2i[UNK_TOKEN]) for ch in w] for w in words_str]
            
            max_word_len = max(max(len(c) for c in char_indices), 3)
            char_tensor = torch.zeros((1, len(words_str), max_word_len), dtype=torch.long)
            for w_idx, w_chars in enumerate(char_indices):
                char_tensor[0, w_idx, :len(w_chars)] = torch.tensor(w_chars, dtype=torch.long)
                
            word_tensor = torch.tensor([word_indices], dtype=torch.long).to(device)
            char_tensor = char_tensor.to(device)
            mask = (word_tensor != word_vocab.w2i["<PAD>"]).byte()
            
            with torch.no_grad():
                best_paths = model(word_tensor, char_inputs=char_tensor, mask=mask)
                pred_indices = best_paths[0]
            
            for w, pred_idx in zip(words_str, pred_indices):
                pred_tag = tag_vocab.i2w[pred_idx]
                f.write(f"{w}\t{pred_tag}\n")
            f.write("\n")

    print(f"Predictions successfully written -> {pred_path}")

if __name__ == "__main__":
    main()
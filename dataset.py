import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

def read_conll(path: Path):
    words, tags = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() == "":
            if words:
                yield words, tags
                words, tags = [], []
            continue
        word, tag = line.split("\t")
        words.append(word)
        tags.append(tag)
    if words:
        yield words, tags

class Vocab:
    def __init__(self, is_tags=False):
        self.w2i = {}
        if not is_tags:
            self.w2i[PAD_TOKEN] = 0
            self.w2i[UNK_TOKEN] = 1
        else:
            self.w2i[PAD_TOKEN] = 0
        self.i2w = {v: k for k, v in self.w2i.items()}

    def add(self, word):
        if word not in self.w2i:
            idx = len(self.w2i)
            self.w2i[word] = idx
            self.i2w[idx] = word

    def __len__(self):
        return len(self.w2i)

def build_vocabs(train_path: Path):
    word_vocab = Vocab(is_tags=False)
    tag_vocab = Vocab(is_tags=True)
    char_vocab = Vocab(is_tags=False)
    
    for words, tags in read_conll(train_path):
        for w, t in zip(words, tags):
            word_vocab.add(w.lower())
            tag_vocab.add(t)
            for ch in w:
                char_vocab.add(ch)
            
    return word_vocab, tag_vocab, char_vocab

class CADECDataset(Dataset):
    def __init__(self, path: Path, word_vocab: Vocab, tag_vocab: Vocab, char_vocab: Vocab):
        self.data = []
        for words, tags in read_conll(path):
            word_indices = [word_vocab.w2i.get(w.lower(), word_vocab.w2i[UNK_TOKEN]) for w in words]
            tag_indices = [tag_vocab.w2i.get(t, tag_vocab.w2i.get("O", 0)) for t in tags]
            
            # Character indices: list of lists
            char_indices = [
                [char_vocab.w2i.get(ch, char_vocab.w2i[UNK_TOKEN]) for ch in w]
                for w in words
            ]
            self.data.append((
                torch.tensor(word_indices, dtype=torch.long),
                torch.tensor(tag_indices, dtype=torch.long),
                char_indices
            ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def collate_fn(batch):
    words, tags, char_indices_batch = zip(*batch)
    
    words_padded = pad_sequence(words, batch_first=True, padding_value=0)
    tags_padded = pad_sequence(tags, batch_first=True, padding_value=0)
    lengths = torch.tensor([len(w) for w in words], dtype=torch.long)
    
    # Pad character tensor: [batch_size, max_seq_len, max_word_len]
    max_seq_len = words_padded.shape[1]
    max_word_len = max(max(len(c) for c in sent) for sent in char_indices_batch)
    max_word_len = max(max_word_len, 3) # Minimum for kernel size 3
    
    chars_padded = torch.zeros((len(batch), max_seq_len, max_word_len), dtype=torch.long)
    for b_idx, sent in enumerate(char_indices_batch):
        for w_idx, w_chars in enumerate(sent):
            chars_padded[b_idx, w_idx, :len(w_chars)] = torch.tensor(w_chars, dtype=torch.long)
            
    return words_padded, tags_padded, lengths, chars_padded



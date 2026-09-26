import torch
import torch.nn as nn
from torchcrf import CRF

class BiLSTM_CRF(nn.Module):
    def __init__(
        self,
        vocab_size,
        num_tags,
        embedding_dim=100,
        hidden_dim=256,
        char_vocab_size=100,
        char_dim=25,
        char_out_channels=25,
        pretrained_embeddings=None,
        dropout=0.5
    ):
        super().__init__()
        
        # 1. Word Embeddings
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            # Allow fine-tuning of embeddings
            self.embedding.weight.requires_grad = True

        # 2. Character CNN for sub-word features
        self.char_embedding = nn.Embedding(char_vocab_size, char_dim, padding_idx=0)
        self.char_cnn = nn.Conv1d(
            in_channels=char_dim,
            out_channels=char_out_channels,
            kernel_size=3,
            padding=1
        )
        
        # 3. BiLSTM
        lstm_input_dim = embedding_dim + char_out_channels
        self.lstm = nn.LSTM(
            lstm_input_dim,
            hidden_dim // 2,
            num_layers=2,           # Increased depth to 2 layers
            bidirectional=True,
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        self.dropout = nn.Dropout(dropout)
        self.hidden2tag = nn.Linear(hidden_dim, num_tags)
        self.crf = CRF(num_tags, batch_first=True)

    def _get_char_features(self, char_inputs):
        # char_inputs shape: [batch_size, seq_len, max_word_len]
        batch_size, seq_len, max_word_len = char_inputs.shape
        flat_chars = char_inputs.view(-1, max_word_len)
        char_embeds = self.char_embedding(flat_chars).transpose(1, 2) # [N, char_dim, max_word_len]
        char_cnn_out = self.char_cnn(char_embeds)
        char_feats, _ = torch.max(char_cnn_out, dim=2) # Max-pool across characters
        return char_feats.view(batch_size, seq_len, -1)

    def forward(self, words, char_inputs=None, tags=None, mask=None):
        word_embeds = self.embedding(words)
        
        if char_inputs is not None:
            char_feats = self._get_char_features(char_inputs)
            combined_embeds = torch.cat([word_embeds, char_feats], dim=-1)
        else:
            combined_embeds = word_embeds
            
        combined_embeds = self.dropout(combined_embeds)
        lstm_out, _ = self.lstm(combined_embeds)
        lstm_out = self.dropout(lstm_out)
        
        emissions = self.hidden2tag(lstm_out)
        
        if tags is not None:
            return -self.crf(emissions, tags, mask=mask, reduction='mean')
        else:
            return self.crf.decode(emissions, mask=mask)
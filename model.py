import torch
import torch.nn as nn
import torch.nn.functional as F


class SentimentBiLSTM(nn.Module):
    """BiLSTM with GloVe embeddings for binary sentiment classification."""

    def __init__(self, vocab_size, embedding_dim=50, hidden_dim=64,
                 num_layers=1, dropout=0.4, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.bilstm = nn.LSTM(
            embedding_dim, hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0 if num_layers == 1 else dropout
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.bilstm(embedded)
        pooled = lstm_out.mean(dim=1)
        pooled = self.layer_norm(pooled)
        out = F.relu(self.fc1(self.dropout(pooled)))
        out = torch.sigmoid(self.fc2(out))
        return out.squeeze(-1)

    def load_glove_embeddings(self, embedding_matrix):
        with torch.no_grad():
            self.embedding.weight.copy_(torch.tensor(embedding_matrix, dtype=torch.float32))
            self.embedding.weight.requires_grad = False

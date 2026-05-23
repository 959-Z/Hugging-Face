import re
import json
import torch
import numpy as np
from torch.utils.data import Dataset


def clean_text(text):
    """Remove HTML tags, keep only letters, lowercase, normalize whitespace."""
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def build_vocab(glove_path):
    """Build word_to_idx and embedding_matrix from tiny GloVe JSON file."""
    with open(glove_path, 'r', encoding='utf-8') as f:
        glove = json.load(f)

    word_to_idx = {'<PAD>': 0, '<UNK>': 1}
    embedding_matrix = []

    embedding_matrix.append(np.zeros(50, dtype=np.float32))
    embedding_matrix.append(np.random.randn(50).astype(np.float32) * 0.01)

    for word, vec in glove.items():
        word_to_idx[word] = len(word_to_idx)
        embedding_matrix.append(np.array(vec, dtype=np.float32))

    return word_to_idx, np.array(embedding_matrix, dtype=np.float32)


class IMDBDataset(Dataset):
    def __init__(self, texts, labels, word_to_idx, max_len=256):
        self.texts = texts
        self.labels = labels
        self.word_to_idx = word_to_idx
        self.max_len = max_len
        self.unk_idx = word_to_idx['<UNK>']

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = clean_text(self.texts[idx])
        tokens = text.split()
        indices = [self.word_to_idx.get(token, self.unk_idx) for token in tokens]

        if len(indices) > self.max_len:
            indices = indices[:self.max_len]

        return {
            'indices': torch.tensor(indices, dtype=torch.long),
            'label': torch.tensor(self.labels[idx], dtype=torch.float32),
        }


def collate_fn(batch):
    seqs = [item['indices'] for item in batch]
    labels = torch.tensor([item['label'] for item in batch])
    padded = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0)
    return padded, labels

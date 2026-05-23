import os
import json
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from model import SentimentBiLSTM
from data_utils import build_vocab, IMDBDataset, collate_fn


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            preds = (outputs > 0.5).float()
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return total_loss / len(loader), correct / total


def main():
    # Paths
    data_path = os.path.join('datasets', 'imdb_balanced_10k.csv')
    glove_path = os.path.join('datasets', 'tiny_glove.json')

    print('Loading data...')
    df = pd.read_csv(data_path)
    texts = df['text'].tolist()
    labels = df['label'].tolist()
    print(f'Loaded {len(texts)} samples')

    print('Building vocabulary from GloVe embeddings...')
    word_to_idx, embedding_matrix = build_vocab(glove_path)
    print(f'Vocabulary size: {len(word_to_idx)}')

    # Train/val split (80/20), stratified
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    train_dataset = IMDBDataset(train_texts, train_labels, word_to_idx, max_len=256)
    val_dataset = IMDBDataset(val_texts, val_labels, word_to_idx, max_len=256)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)

    print(f'Train batches: {len(train_loader)}, Val batches: {len(val_loader)}')

    # Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = SentimentBiLSTM(
        vocab_size=len(word_to_idx),
        embedding_dim=50,
        hidden_dim=64,
        num_layers=1,
        dropout=0.4
    )
    model.load_glove_embeddings(embedding_matrix)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total params: {total_params:,}, Trainable params: {trainable_params:,}')

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_val_acc = 0
    patience = 3
    patience_counter = 0

    for epoch in range(10):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f'Epoch {epoch+1:2d} | '
              f'Train Loss: {train_loss:.4f} | '
              f'Val Loss: {val_loss:.4f} | '
              f'Val Acc: {val_acc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'model.pt')
            patience_counter = 0
            print(f'  -> Best model saved (acc={best_val_acc:.4f})')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    print(f'\nTraining complete. Best val accuracy: {best_val_acc:.4f}')

    # Save artifacts for Hugging Face upload
    config = {
        'model_type': 'SentimentBiLSTM',
        'vocab_size': len(word_to_idx),
        'embedding_dim': 50,
        'hidden_dim': 64,
        'num_layers': 1,
        'dropout': 0.4,
        'max_len': 256,
        'best_val_acc': best_val_acc,
    }
    with open('config.json', 'w') as f:
        json.dump(config, f, indent=2)

    with open('word_to_idx.json', 'w') as f:
        json.dump(word_to_idx, f)

    print('Artifacts saved: model.pt, config.json, word_to_idx.json')


if __name__ == '__main__':
    main()

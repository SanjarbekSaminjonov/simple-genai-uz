import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from model import SimpleLanguageModel, TextProcessor


class TextDataset(Dataset):
    """Matn dataset klassi"""

    def __init__(self, sequences, sequence_length):
        self.sequences = sequences
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.sequences) - self.sequence_length

    def __getitem__(self, idx):
        # Input va target qismlarni olish
        input_seq = self.sequences[idx : idx + self.sequence_length]
        target_seq = self.sequences[idx + 1 : idx + self.sequence_length + 1]

        return torch.tensor(input_seq, dtype=torch.long), torch.tensor(
            target_seq, dtype=torch.long
        )


def load_dataset(filepath):
    """Dataset faylini yuklash"""
    with open(filepath, "r", encoding="utf-8") as f:
        texts = f.readlines()

    # Bo'sh satrlarni olib tashlash
    texts = [text.strip() for text in texts if text.strip()]
    return texts


def prepare_data(texts, text_processor, sequence_length=10):
    """Ma'lumotlarni tayyorlash"""
    # Barcha matnlarni bitta ketma-ketlikka birlashtirish
    all_sequences = []

    for text in texts:
        sequence = text_processor.text_to_sequence(text)
        # START va END tokenlarini qo'shish
        sequence = (
            [text_processor.word_to_idx["<START>"]]
            + sequence
            + [text_processor.word_to_idx["<END>"]]
        )
        all_sequences.extend(sequence)

    return all_sequences


def train_model(model, dataloader, criterion, optimizer, device, num_epochs=50):
    """Modelni o'rgatish"""
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0

        for batch_idx, (input_seq, target_seq) in enumerate(dataloader):
            input_seq, target_seq = input_seq.to(device), target_seq.to(device)

            # Gradientlarni nolga tenglashtirish
            optimizer.zero_grad()

            # Forward pass
            output, _ = model(input_seq)

            # Loss hisoblash
            loss = criterion(output.view(-1, model.vocab_size), target_seq.view(-1))

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Optimizer step
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

    print("O'rgatish yakunlandi!")


def main():
    # Sozlamalar
    SEQUENCE_LENGTH = 10
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 50
    EMBEDDING_DIM = 128
    HIDDEN_DIM = 256
    NUM_LAYERS = 2

    # Device tanlash
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Ishlatilayotgan device: {device}")

    # Ma'lumotlarni yuklash
    print("Ma'lumotlar yuklanmoqda...")
    texts = load_dataset("dataset.txt")
    print(f"Jami {len(texts)} ta matn yuklandi")

    # Text processor yaratish va lug'at qurish
    print("Lug'at qurilmoqda...")
    text_processor = TextProcessor()
    text_processor.build_vocab(texts)
    print(f"Lug'at o'lchami: {text_processor.vocab_size}")

    # Lug'atni saqlash
    text_processor.save_vocab("vocab.pkl")
    print("Lug'at saqlandi: vocab.pkl")

    # Ma'lumotlarni tayyorlash
    print("Ma'lumotlar tayyorlanmoqda...")
    sequences = prepare_data(texts, text_processor, SEQUENCE_LENGTH)
    print(f"Jami {len(sequences)} ta token")

    # Dataset va DataLoader yaratish
    dataset = TextDataset(sequences, SEQUENCE_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"Dataset o'lchami: {len(dataset)}")

    # Model yaratish
    print("Model yaratilmoqda...")
    model = SimpleLanguageModel(
        vocab_size=text_processor.vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
    ).to(device)

    # Model parametrlari soni
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parametrlari soni: {total_params:,}")

    # Loss function va optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Modelni o'rgatish
    print("O'rgatish boshlanmoqda...")
    train_model(model, dataloader, criterion, optimizer, device, NUM_EPOCHS)

    # Modelni saqlash
    torch.save(model.state_dict(), "model.pth")
    print("Model saqlandi: model.pth")

    # Model sozlamalarini saqlash
    model_config = {
        "vocab_size": text_processor.vocab_size,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "sequence_length": SEQUENCE_LENGTH,
    }

    import pickle

    with open("model_config.pkl", "wb") as f:
        pickle.dump(model_config, f)
    print("Model sozlamalari saqlandi: model_config.pkl")


if __name__ == "__main__":
    main()

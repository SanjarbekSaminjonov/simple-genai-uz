import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter
import pickle
import os


class SimpleLanguageModel(nn.Module):
    """Oddiy til modeli - n-gram asosida ishlaydi"""

    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2):
        super(SimpleLanguageModel, self).__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding qatlamlar
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # LSTM qatlami
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2
        )

        # Chiqish qatlami
        self.output_layer = nn.Linear(hidden_dim, vocab_size)

        # Dropout
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, hidden=None):
        # Embedding
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)

        # LSTM
        lstm_out, hidden = self.lstm(embedded, hidden)

        # Output
        output = self.output_layer(lstm_out)

        return output, hidden

    def init_hidden(self, batch_size, device):
        """LSTM uchun boshlang'ich hidden state"""
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h0, c0)


class TextProcessor:
    """Matn ma'lumotlarini qayta ishlash uchun klass"""

    def __init__(self):
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_size = 0

    def build_vocab(self, texts):
        """Lug'at yaratish"""
        all_words = []
        for text in texts:
            words = text.lower().strip().split()
            all_words.extend(words)

        # Eng ko'p ishlatiladigan so'zlarni olish
        word_counts = Counter(all_words)

        # Maxsus tokenlar qo'shish
        self.word_to_idx = {"<PAD>": 0, "<UNK>": 1, "<START>": 2, "<END>": 3}
        self.idx_to_word = {0: "<PAD>", 1: "<UNK>", 2: "<START>", 3: "<END>"}

        # So'zlarni lug'atga qo'shish
        for word, count in word_counts.most_common():
            if word not in self.word_to_idx:
                idx = len(self.word_to_idx)
                self.word_to_idx[word] = idx
                self.idx_to_word[idx] = word

        self.vocab_size = len(self.word_to_idx)

    def text_to_sequence(self, text):
        """Matnni raqamlar ketma-ketligiga aylantirish"""
        words = text.lower().strip().split()
        sequence = [
            self.word_to_idx.get(word, self.word_to_idx["<UNK>"]) for word in words
        ]
        return sequence

    def sequence_to_text(self, sequence):
        """Raqamlar ketma-ketligini matnga aylantirish"""
        words = [self.idx_to_word.get(idx, "<UNK>") for idx in sequence]
        return " ".join(words)

    def save_vocab(self, filepath):
        """Lug'atni saqlash"""
        vocab_data = {
            "word_to_idx": self.word_to_idx,
            "idx_to_word": self.idx_to_word,
            "vocab_size": self.vocab_size,
        }
        with open(filepath, "wb") as f:
            pickle.dump(vocab_data, f)

    def load_vocab(self, filepath):
        """Lug'atni yuklash"""
        with open(filepath, "rb") as f:
            vocab_data = pickle.load(f)

        self.word_to_idx = vocab_data["word_to_idx"]
        self.idx_to_word = vocab_data["idx_to_word"]
        self.vocab_size = vocab_data["vocab_size"]

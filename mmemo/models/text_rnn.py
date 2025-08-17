# mmemo/models/text_rnn.py
from __future__ import annotations
import torch
import torch.nn as nn

class TextBiLSTM(nn.Module):
    """Word-level embedding + BiLSTM encoder.
    Inputs:
      - tokens: (B, L) int64
      - lengths: (B,) actual lengths
    Output: (B, out_dim)
    """
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int = 1, bidirectional: bool = True, dropout: float = 0.1, out_dim: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.out = nn.Linear(hidden_dim * (2 if bidirectional else 1), out_dim)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embed(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.lstm(packed)
        # Use last hidden state
        if self.lstm.bidirectional:
            h_cat = torch.cat([h[-2], h[-1]], dim=-1)
        else:
            h_cat = h[-1]
        return self.out(h_cat)

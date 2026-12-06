"""Modelos: CNN 1D (principal) e LSTM (baseline, como no artigo do KERAAL).

Os dois recebem (batch, canais, tempo) e devolvem:
  - inc_logit: (batch,)   -> execução incorreta?
  - bp_logits: (batch, 3) -> [braço esquerdo, braço direito, coluna] com erro?
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Heads(nn.Module):
    def __init__(self, d_in: int, drop: float):
        super().__init__()
        self.body = nn.Sequential(nn.Dropout(drop), nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(drop))
        self.inc = nn.Linear(64, 1)
        self.bp = nn.Linear(64, 3)

    def forward(self, h):
        z = self.body(h)
        return self.inc(z).squeeze(-1), self.bp(z)


def _block(cin, cout, k):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU())


class CNN1D(nn.Module):
    """Convoluções ao longo do tempo sobre a sequência de características do corpo."""

    def __init__(self, in_ch: int, width: int = 48, drop: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            _block(in_ch, width, 5), _block(width, width, 5), nn.MaxPool1d(2),
            _block(width, 2 * width, 5), nn.MaxPool1d(2),
            _block(2 * width, 2 * width, 3),
        )
        self.heads = _Heads(4 * width, drop)

    def forward(self, x):
        h = self.net(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        return self.heads(h)


class LSTMNet(nn.Module):
    """Baseline recorrente (o artigo do KERAAL usa LSTM)."""

    def __init__(self, in_ch: int, hidden: int = 64, layers: int = 2, drop: float = 0.3):
        super().__init__()
        self.rnn = nn.LSTM(in_ch, hidden, num_layers=layers, batch_first=True, dropout=drop if layers > 1 else 0.0)
        self.heads = _Heads(hidden, drop)

    def forward(self, x):
        out, _ = self.rnn(x.transpose(1, 2))
        return self.heads(out[:, -1])


def build_model(name: str, in_ch: int) -> nn.Module:
    name = name.lower()
    if name == "cnn1d":
        return CNN1D(in_ch)
    if name == "lstm":
        return LSTMNet(in_ch)
    raise ValueError(f"Modelo desconhecido: {name} (use cnn1d ou lstm)")

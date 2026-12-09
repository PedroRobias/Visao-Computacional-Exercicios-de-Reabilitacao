"""Modelos do REHAB26: reaproveitam CNN 1D e LSTM do `keraal`, trocando a cabeça de erro (3 partes
do corpo -> n tipos de erro) e acrescentando um MLP para a "foto" (um único quadro)."""
from __future__ import annotations

import torch.nn as nn

from keraal.models import CNN1D, LSTMNet, _Heads


def _swap_error_head(model: nn.Module, n_err: int) -> nn.Module:
    model.heads.bp = nn.Linear(model.heads.bp.in_features, max(1, n_err))
    return model


class FrameMLP(nn.Module):
    """Entrada (batch, canais, 1) ou (batch, canais): características do quadro de pico."""

    def __init__(self, in_ch: int, n_err: int, width: int = 128, drop: float = 0.3):
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(in_ch, width), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(width, width), nn.ReLU())
        self.heads = _Heads(width, drop)
        self.heads.bp = nn.Linear(64, max(1, n_err))

    def forward(self, x):
        if x.dim() == 3:
            x = x.amax(-1) if x.shape[-1] > 1 else x[..., 0]
        return self.heads(self.pre(x))


def build_model(name: str, in_ch: int, n_err: int) -> nn.Module:
    name = name.lower()
    if name == "cnn1d":
        return _swap_error_head(CNN1D(in_ch), n_err)
    if name == "lstm":
        return _swap_error_head(LSTMNet(in_ch), n_err)
    if name == "mlp":
        return FrameMLP(in_ch, n_err)
    raise ValueError(f"Modelo desconhecido: {name} (use cnn1d, lstm ou mlp; logreg é tratado à parte)")

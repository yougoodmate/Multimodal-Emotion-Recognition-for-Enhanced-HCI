# mmemo/models/fusion.py
from __future__ import annotations
import torch
import torch.nn as nn

class GatedFusion(nn.Module):
    """Gated attention fusion: per-modality gates + concat + MLP head."""
    def __init__(self, d_v: int, d_a: int, d_t: int, hidden: int = 256, n_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.g_v = nn.Sequential(nn.Linear(d_v, d_v), nn.ReLU(), nn.Linear(d_v, 1), nn.Sigmoid())
        self.g_a = nn.Sequential(nn.Linear(d_a, d_a), nn.ReLU(), nn.Linear(d_a, 1), nn.Sigmoid())
        self.g_t = nn.Sequential(nn.Linear(d_t, d_t), nn.ReLU(), nn.Linear(d_t, 1), nn.Sigmoid())

        self.head = nn.Sequential(
            nn.Linear(d_v + d_a + d_t, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes)
        )

    def forward(self, fv: torch.Tensor, fa: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
        wv = self.g_v(fv)
        wa = self.g_a(fa)
        wt = self.g_t(ft)
        fused = torch.cat([fv * wv, fa * wa, ft * wt], dim=-1)
        return self.head(fused)

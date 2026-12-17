"""Prediction heads."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from .normalize import RMSNorm


class RegressionHead(nn.Module):
    """Residual pre-head followed by a numeric bucket projection."""

    def __init__(self, d_model: int, out_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.hidden = nn.Linear(d_model, d_model * 2, bias=False)
        self.output = nn.Linear(d_model * 2, d_model, bias=False)
        nn.init.zeros_(self.output.weight)
        self.output_projection = nn.Linear(d_model, out_dim)

    def forward(self, src: Tensor) -> Tensor:
        residual = self.output(F.gelu(self.hidden(self.norm(src))))
        return self.output_projection(src + residual)

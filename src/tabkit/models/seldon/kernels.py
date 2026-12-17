# Copyright (c) 2026 Neuralk-AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from neuralk-oss 0.3.0.

"""Seldon's output precision and split-half rotary layout for shared RMSNorm."""

import torch
from torch import Tensor

from ...nn.rmsnorm import AutocastRMSNorm as RMSNorm
from ...nn.rmsnorm import autocast_rms_norm
from ...nn.rotary import rotary_tables

__all__ = ["RMSNorm", "head_norm"]


def head_norm(
    x: Tensor, eps: float, inv_freq: Tensor | None = None, *, backend="torch"
) -> Tensor:
    rope = None
    if inv_freq is not None:
        rope = rotary_tables(x, inv_freq, position_dtype=torch.float32)
    return autocast_rms_norm(x, None, eps, backend=backend, rope=rope)

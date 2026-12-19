# This file is derived from TabICL v2:
# https://github.com/soda-inria/tabicl
#
# Original copyright:
# Copyright (c) 2025, Soda team @ Inria
#
# TabAbax modifications:
# Copyright (c) 2026 TabAbax
#
# The TabICL-derived portions remain under the BSD 3-Clause License.
# See NOTICE and LICENSES/BSD-3-Clause.txt.

from __future__ import annotations

from torch import nn

from ....nn.multihead import TabMultiheadAttention
from ..._tabicl_shared.layers.blocks import (
    MultiheadAttentionBlock as TabICLAttentionBlock,
)
from ..._tabicl_shared.layers.encoders import Encoder as TabICLEncoder


class MultiheadAttentionBlock(TabICLAttentionBlock):
    """Pair packed attention with unmodified PyTorch normalization."""

    attention_cls = TabMultiheadAttention
    norm_cls = nn.LayerNorm


class Encoder(TabICLEncoder):
    block_cls = MultiheadAttentionBlock
    contiguous_rope = True

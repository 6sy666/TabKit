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

import torch.nn.functional as F
from torch import Tensor, nn

from ....nn.kv_cache import KVCacheEntry
from ....nn.rotary import RotaryEmbedding
from ....nn.ssmax import create_ssmax_layer
from ..._tabicl_shared.layers.blocks import (
    MultiheadAttentionBlock as TabICLAttentionBlock,
)
from ..._tabicl_shared.layers.encoders import Encoder as TabICLEncoder
from .attention import multi_head_attention_forward


class MultiheadAttention(nn.MultiheadAttention):
    """TabAbax attention over support rows or saved K/V projections."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        ssmax: bool | str = False,
    ):
        super().__init__(embed_dim, num_heads, dropout, batch_first=True)
        if isinstance(ssmax, bool):
            ssmax = "qassmax-mlp-elementwise" if ssmax else "none"
        self.ssmax_layer = create_ssmax_layer(
            ssmax_type=ssmax, num_heads=num_heads, embed_dim=embed_dim
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        cached_kv: KVCacheEntry | None = None,
        key_padding_mask: Tensor | None = None,
        attn_mask: Tensor | int | None = None,
        rope: RotaryEmbedding | None = None,
        need_kv: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        # An empty cache entry only carries calibration state on TabICL.
        if cached_kv is not None and not cached_kv.is_valid():
            cached_kv = None
        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="src_mask",
            target_type=query.dtype,
        )

        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query.dtype,
            check_other=False,
        )

        return multi_head_attention_forward(
            query,
            self.num_heads,
            self.in_proj_weight,
            self.in_proj_bias,
            self.dropout,
            self.out_proj.weight,
            self.out_proj.bias,
            key=key,
            value=value,
            cached_kv=cached_kv,
            training=self.training,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            rope=rope,
            ssmax_layer=self.ssmax_layer,
            need_kv=need_kv,
        )


class MultiheadAttentionBlock(TabICLAttentionBlock):
    """Use TabAbax's attention kernel and unmodified PyTorch normalization."""

    attention_cls = MultiheadAttention
    norm_cls = nn.LayerNorm


class Encoder(TabICLEncoder):
    block_cls = MultiheadAttentionBlock
    contiguous_rope = True

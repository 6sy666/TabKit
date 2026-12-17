# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

from collections.abc import Callable

import torch.nn.functional as F
from torch import Tensor, nn

from ....nn.attention import DEFAULT_FP8_MIN_CONTEXT
from ....nn.kv_cache import KVCacheEntry
from ....nn.layernorm import LayerNorm
from ....nn.rotary import RotaryEmbedding
from ....nn.transformer import encoder_feed_forward
from .attention import multi_head_attention_forward
from .ssmax import create_ssmax_layer


class MultiheadAttention(nn.MultiheadAttention):
    """Enhanced multi-head attention with RoPE, scalable softmax, and KV caching."""

    site = "tabicl_v2.icl.rows"
    kv_cache_dtype = "native"
    fp8_min_context = DEFAULT_FP8_MIN_CONTEXT
    sdm_numerics = False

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
        self.backend = "native"
        self.query_chunk_size = 256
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
        """Compute multi-head attention."""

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
            readout=self,
            backend=self.backend,
            kv_cache_dtype=self.kv_cache_dtype,
            fp8_min_context=self.fp8_min_context,
            site=self.site,
            sdm_numerics=self.sdm_numerics,
            query_chunk_size=self.query_chunk_size,
            need_kv=need_kv,
        )


class MultiheadAttentionBlock(nn.TransformerEncoderLayer):
    """Attention block supporting RoPE, scalable softmax, and KV caching."""

    attention_cls = MultiheadAttention
    norm_cls = LayerNorm

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str | Callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        ssmax: bool | str = False,
        zero_init: bool = True,
    ):
        super().__init__(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation=activation,
            norm_first=norm_first,
            batch_first=True,
        )
        self.norm1 = self.norm_cls(d_model, bias=not bias_free_ln)
        self.norm2 = self.norm_cls(d_model, bias=not bias_free_ln)

        del self.self_attn
        self.attn = self.attention_cls(d_model, nhead, dropout, ssmax)
        if zero_init:
            self.init_weights()

    def init_weights(self):
        """Initialize projection layers to zero for stable training."""
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        nn.init.zeros_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(
        self,
        q: Tensor,
        k: Tensor | None = None,
        v: Tensor | None = None,
        cached_kv: KVCacheEntry | None = None,
        key_padding_mask: Tensor | None = None,
        attn_mask: Tensor | None = None,
        train_size: int | None = None,
        rope: RotaryEmbedding | None = None,
        need_kv: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        if train_size is not None and (k is not None or v is not None):
            raise ValueError("Provide either train_size or explicit key/value tensors")

        query = self.norm1(q) if self.norm_first else q
        replay = cached_kv is not None and cached_kv.is_valid()
        if replay:
            key = value = None
        elif train_size is not None:
            key = value = query[..., :train_size, :]
        else:
            k = q if k is None else k
            v = q if v is None else v
            if self.norm_first:
                key = query if k is q else self.norm1(k)
                value = key if v is k else self.norm1(v)
            else:
                key, value = k, v

        result = self.attn(
            query,
            key,
            value,
            cached_kv=cached_kv,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            rope=rope,
            need_kv=need_kv and not replay,
        )
        attn = result[0] if isinstance(result, tuple) else result
        x = q + self.dropout1(attn)
        if self.norm_first:
            x = x + encoder_feed_forward(self, self.norm2(x))
        else:
            x = self.norm1(x)
            x = self.norm2(x + encoder_feed_forward(self, x))
        if isinstance(result, tuple):
            return x, result[1], result[2]
        return x

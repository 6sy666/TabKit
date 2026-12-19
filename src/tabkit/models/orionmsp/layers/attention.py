# Adapted from Lexsi-Labs/TabTune 0.1.18 (MIT). See ../LICENSE and ../NOTICE.
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ....nn.attention import sdpa_with_flattened_batch
from ....nn.multihead import attention_mask, merge_heads, split_heads


class MultiheadAttention(nn.MultiheadAttention):
    """Orion-MSP projects the support and query outputs in separate calls."""

    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__(embed_dim, num_heads, dropout, batch_first=True)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None, rope=None):
        q, k, v = F._in_projection_packed(query, key, value, self.in_proj_weight, self.in_proj_bias)
        q, k, v = (split_heads(x, self.num_heads) for x in (q, k, v))
        dropout = self.dropout if self.training else 0.0
        if isinstance(attn_mask, int):
            if key_padding_mask is not None or rope is not None:
                raise ValueError("Integer attn_mask requires unpadded inputs without RoPE")
            # Both segments see only the labeled prefix. Keep the two SDPA calls
            # separate to preserve the release's projection and dropout order.
            k, v = k[..., :attn_mask, :], v[..., :attn_mask, :]
            output = torch.empty_like(query, memory_format=torch.contiguous_format)
            for rows in (slice(0, attn_mask), slice(attn_mask, query.size(-2))):
                if rows.start == rows.stop:
                    continue
                heads = sdpa_with_flattened_batch(
                    q[..., rows, :],
                    k,
                    v,
                    dropout_p=dropout,
                    backend="sdpa",
                    site="orionmsp.attention",
                )
                output[..., rows, :] = self.out_proj(merge_heads(heads))
            return output

        if rope is not None:
            q = rope.rotate_queries_or_keys(q)
            k = rope.rotate_queries_or_keys(k)
        mask = attention_mask(query, self.num_heads, k.size(-2), attn_mask, key_padding_mask)
        heads = sdpa_with_flattened_batch(
            q, k, v, mask, dropout, backend="sdpa", site="orionmsp.attention"
        )
        return self.out_proj(merge_heads(heads))

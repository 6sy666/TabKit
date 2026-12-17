# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....nn.attention import DEFAULT_FP8_MIN_CONTEXT, sdpa_with_flattened_batch
from ....nn.kv_cache import KVCacheEntry, ReplayedQueryScale, prepare_context_kv
from ....nn.rotary import RotaryEmbedding


def linear_over_tokens(x, weight, bias):
    """Fold strided tokens into one matrix and round the product before adding bias."""
    projected = F.linear(x.reshape(-1, x.size(-1)), weight)
    if bias is not None:
        projected.add_(bias.to(projected.dtype))
    return projected.view(*x.shape[:-1], weight.size(0))


def multi_head_attention_forward(
    query: Tensor,
    num_heads: int,
    in_proj_weight: Tensor,
    in_proj_bias: Tensor,
    dropout_p: float,
    out_proj_weight: Tensor,
    out_proj_bias: Tensor,
    key: Optional[Tensor] = None,
    value: Optional[Tensor] = None,
    cached_kv: Optional[KVCacheEntry] = None,
    training: bool = True,
    key_padding_mask: Optional[Tensor] = None,
    attn_mask: Optional[Tensor] = None,
    rope: Optional[RotaryEmbedding] = None,
    ssmax_layer: Optional[nn.Module] = None,
    backend: str = "native",
    site: str = "tabicl_v2.icl.rows",
    query_chunk_size: int = 256,
    need_kv: bool = False,
    sdm_numerics: bool = False,
    kv_cache_dtype: str = "native",
    fp8_min_context: int = DEFAULT_FP8_MIN_CONTEXT,
    readout=None,
) -> Union[Tensor, Tuple[Tensor, Tensor, Tensor]]:
    """Multi-head attention with support for rotary position embeddings."""

    # Extract shape information, supporting arbitrary batch dimensions
    *batch_shape, tgt_len, embed_dim = query.shape
    head_dim = embed_dim // num_heads
    assert head_dim * num_heads == embed_dim, (
        f"embed_dim {embed_dim} not divisible by num_heads {num_heads}"
    )

    replaying = cached_kv is not None and cached_kv.is_valid()
    if not replaying:
        # Standard: project Q, K, V jointly
        if key is None or value is None:
            raise ValueError("key and value must be provided when cached_kv is None")
        src_len = key.shape[-2]
        assert key.shape == value.shape, (
            f"key shape {key.shape} does not match value shape {value.shape}"
        )
        fold_kv = (
            not sdm_numerics
            and key.is_cuda
            and not key.is_contiguous()
            and not in_proj_weight.requires_grad
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")
        )
        project_query = (
            linear_over_tokens if fold_kv and not query.is_contiguous() else F.linear
        )
        if sdm_numerics and query is key is value:
            q, k, v = F.linear(query, in_proj_weight, in_proj_bias).chunk(3, dim=-1)
        elif key is value and query is not key and (sdm_numerics or fold_kv):
            sizes = (embed_dim, 2 * embed_dim)
            query_weight, kv_weight = in_proj_weight.split(sizes)
            query_bias, kv_bias = (
                (None, None) if in_proj_bias is None else in_proj_bias.split(sizes)
            )
            q = project_query(query, query_weight, query_bias)
            if fold_kv:
                # Reproduce the SDK's single GEMM for a strided context with frozen weights.
                kv = linear_over_tokens(key, kv_weight, kv_bias)
                k, v = (
                    kv.unflatten(-1, (2, embed_dim))
                    .movedim(-2, 0)
                    .contiguous()
                    .unbind()
                )
            else:
                k, v = F.linear(key, kv_weight, kv_bias).chunk(2, dim=-1)
        elif fold_kv and key is not value and not value.is_contiguous():
            wq, wk, wv = in_proj_weight.chunk(3)
            bq, bk, bv = (
                in_proj_bias.chunk(3) if in_proj_bias is not None else (None,) * 3
            )
            q = project_query(query, wq, bq)
            k = linear_over_tokens(key, wk, bk)
            v = linear_over_tokens(value, wv, bv)
        else:
            q, k, v = F._in_projection_packed(
                query, key, value, in_proj_weight, in_proj_bias
            )
        q = q.view(*batch_shape, tgt_len, num_heads, head_dim).transpose(-3, -2)
        k = k.view(*batch_shape, src_len, num_heads, head_dim).transpose(-3, -2)
        v = v.view(*batch_shape, src_len, num_heads, head_dim).transpose(-3, -2)
        if rope is not None:
            q = rope.rotate_queries_or_keys(q)
            k = rope.rotate_queries_or_keys(k)
        if need_kv:
            (k, v), _ = prepare_context_kv((k, v), kv_cache_dtype, row_dim=-2, site=site)
    else:
        # Use cached K/V, project Q only
        k, v = cached_kv.key, cached_kv.value
        src_len = k.shape[-2]
        q_proj_weight = in_proj_weight[:embed_dim]
        q_proj_bias = in_proj_bias[:embed_dim] if in_proj_bias is not None else None
        q = F.linear(query, q_proj_weight, q_proj_bias)
        q = q.view(*batch_shape, tgt_len, num_heads, head_dim).transpose(-3, -2)
        if rope is not None:
            q = rope.rotate_queries_or_keys(q)

    # Disable dropout during evaluation
    if not training:
        dropout_p = 0.0

    # Process attention mask
    correct_2d_shape = (tgt_len, src_len)
    correct_nd_shape = (*batch_shape, num_heads, tgt_len, src_len)
    if attn_mask is not None:
        if attn_mask.dim() == 2:
            if attn_mask.shape != correct_2d_shape:
                raise ValueError(
                    f"2D attn_mask should have shape {correct_2d_shape}, but got {attn_mask.shape}"
                )
            attn_mask = attn_mask.expand(*batch_shape, num_heads, tgt_len, src_len)
        elif attn_mask.dim() == len(correct_nd_shape):
            if attn_mask.shape != correct_nd_shape:
                raise ValueError(
                    f"{len(correct_nd_shape)}D attn_mask should have shape {correct_nd_shape}, "
                    f"but got {attn_mask.shape}"
                )
        else:
            raise ValueError(
                f"attn_mask must be 2D or {len(correct_nd_shape)}D, got {attn_mask.dim()}D"
            )

    # Process key padding mask
    if key_padding_mask is not None:
        if key_padding_mask.shape != (*batch_shape, src_len):
            raise ValueError(
                f"key_padding_mask should have shape {(*batch_shape, src_len)}, but got {key_padding_mask.shape}"
            )
        key_padding_mask = key_padding_mask.view(*batch_shape, 1, 1, src_len).expand(
            *batch_shape, num_heads, tgt_len, src_len
        )

        if attn_mask is None:
            attn_mask = key_padding_mask
        else:
            attn_mask = attn_mask + key_padding_mask

    attn_output = sdpa_with_flattened_batch(
        q,
        k,
        v,
        attn_mask,
        dropout_p,
        ssmax_layer=ssmax_layer, readout=readout,
        backend=backend,
        site=site,
        query_chunk_size=query_chunk_size,
        fp8_min_context=fp8_min_context,
        scale_cache=cached_kv,
        calibration_rows=0 if replaying or isinstance(cached_kv, ReplayedQueryScale) else src_len,
    )  # (..., nh, tgt_len, hs)

    # Reshape and project output
    attn_output = (
        attn_output.transpose(-3, -2)
        .contiguous()
        .view(*batch_shape, tgt_len, embed_dim)
    )
    attn_output = F.linear(
        attn_output, out_proj_weight, out_proj_bias
    )  # (batch_shape, tgt_len, E)

    if need_kv and not replaying:
        return attn_output, k, v

    return attn_output

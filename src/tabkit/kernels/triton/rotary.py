# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interleaved and split-half RoPE, standalone or inside query/key normalization."""

import torch
import triton
import triton.language as tl


@triton.jit
def rotate_half(value, cos, sin, position, rows: tl.constexpr, width: tl.constexpr,
                dtype: tl.constexpr, round_products: tl.constexpr, interleaved: tl.constexpr = False):
    col = tl.arange(0, width)[None, :]
    half = width // 2
    partner = col ^ (1 if interleaved else half)
    other = tl.gather(value, tl.broadcast_to(partner, (rows, width)), axis=1)
    return rotate_pair(value, other, cos, sin, position, col, width, dtype, round_products, interleaved)


@triton.jit
def rotate_pair(value, other, cos, sin, position, col, width: tl.constexpr,
                dtype: tl.constexpr, round_products: tl.constexpr, interleaved: tl.constexpr = False):
    half = width // 2
    first = col % 2 == 0 if interleaved else col < half
    angle = position[:, None] * half + (col // 2 if interleaved else col % half)
    a = value * tl.load(cos + angle).to(tl.float32)
    b = other * tl.load(sin + angle).to(tl.float32)
    if round_products:
        a = a.to(dtype).to(tl.float32)
        b = b.to(dtype).to(tl.float32)
    return tl.where(first, a - b, a + b).to(dtype).to(tl.float32)


@triton.jit(do_not_specialize=["rows", "positions", "step", "outer", "inner", "batch_stride", "token_stride"])
def _rotary(x, cos, sin, out, rows, positions, step, outer, inner, batch_stride, token_stride,
            width: tl.constexpr, block: tl.constexpr, interleaved: tl.constexpr,
            round_products: tl.constexpr, transpose: tl.constexpr):
    # Read projection rows in physical order. Some attention implementations
    # want the original strides, others require the output in logical order.
    row = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    col = tl.arange(0, width)[None, :]
    mask = row[:, None] < rows
    if batch_stride is not None:
        offset = (
            row // (outer * inner) * batch_stride
            + row // inner % outer * token_stride
            + row % inner * width
        )
    else:
        offset = row * width
    value = tl.load(x + offset[:, None] + col, mask, 0.).to(tl.float32)
    result = rotate_half(value, cos, sin, row // step % positions, block, width,
                         x.dtype.element_ty, round_products, interleaved)
    dst = row
    if transpose:
        dst = row // (outer * inner) * (outer * inner) + row % inner * outer + row // inner % outer
    tl.store(out + dst[:, None] * width + col, result, mask)


def rotary(x, cos, sin, *, interleaved, sequence_dim, transposed, preserve_layout, strided=False):
    width = x.size(-1)
    rows = x.numel() // width
    step = x.size(-3) if strided else x.stride(sequence_dim) // width
    if x.size(sequence_dim) == 1:
        step = 1
    layout = torch.preserve_format if preserve_layout else torch.contiguous_format
    out = torch.empty_like(x, memory_format=layout)
    block = 1024 // width
    with torch.cuda.device(x.device):
        _rotary[(triton.cdiv(rows, block),)](
            x, cos, sin, out, rows, x.size(sequence_dim), step,
            x.size(-2), x.size(-3) if transposed else 1,
            x.stride(0) if strided else None, x.stride(-2) if strided else None,
            width, block, interleaved, cos.dtype == x.dtype,
            transposed and not preserve_layout, enable_fp_fusion=False, num_warps=4,
        )
    return out

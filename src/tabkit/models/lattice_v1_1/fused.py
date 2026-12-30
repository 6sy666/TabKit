"""Inference-only two-layer AttnRes for Lattice 1.1.

Share the 1.0 reduction and weighted sum. Keep the 1.1 dot-then-scale
score and native softmax, including when building the context cache.
"""

import torch
import triton
import triton.language as tl

from ..lattice.kernels._fast_attnres import (
    SCORE_ROWS, _add_rn, _mul_rn, _tree512, fused_mix, write_slot,
)


@triton.jit
def _score(
    bank, rstd, w, out, slots, count, rows, D: tl.constexpr, R: tl.constexpr, N: tl.constexpr, src=None,
):
    """Scale after the dot product and optionally refresh the last slot."""
    k = tl.program_id(1)
    if src is not None:
        k = count - 1
    bt = tl.program_id(0) * R + tl.arange(0, R)
    valid = bt < rows
    lane = tl.arange(0, 128)
    bip = bank + (bt * slots * D + k * D)[:, None] + lane[None, :]
    if src is None:
        r = tl.load(rstd + bt * slots + k, mask=valid, other=0.0)
    else:
        squares = tl.zeros((R, 128), tl.float32)
    m = valid[:, None]
    acc = tl.zeros((R, 128), tl.float32)
    for i in tl.static_range(0, N):
        if src is None:
            v = tl.load(bip + 128 * i, mask=m, other=0.0)
        else:
            v = tl.load(src + bt[:, None] * D + lane[None, :] + 128 * i, m, 0.).to(tl.float32)
            tl.store(bip + 128 * i, v, m)
            squares = _add_rn(squares, _mul_rn(v, v))
        acc = _add_rn(acc, _mul_rn(v, tl.load(w + lane + 128 * i)[None, :]))

    if src is not None:
        mean = _tree512(squares, R) * (1.0 / D)
        r = tl.rsqrt(_add_rn(mean, tl.full((R,), 1.0e-6, tl.float32)))
        tl.store(rstd + bt * slots + k, r, valid)
    scores = _mul_rn(_tree512(acc, R), r)
    tl.store(out + bt * count + k, scores, valid)


class Mixer:
    # State belongs to one ICL forward. Completed blocks are immutable.
    def __init__(self, x):
        B, T, D = x.shape
        self.slab = torch.empty((B, T, 7, D), device=x.device, dtype=torch.float32)
        self.rms = torch.empty((B, T, 7), device=x.device, dtype=torch.float32)
        self.prefix = ()
        self.tail = None

    def __call__(self, mod, completed, partial):
        if not partial.numel():
            return mod(completed, partial)
        B, T, S, D = self.slab.shape
        if partial.shape != (B, T, D) or len(completed) >= S:
            return mod(completed, partial)
        n = B * T
        grid = triton.cdiv(n, SCORE_ROWS)
        k = len(completed) + 1
        # At a block boundary the previous tail becomes the next immutable
        # slot. Only the input embedding needs an explicit initial write.
        if completed is not self.prefix:
            if len(completed) != len(self.prefix) + 1 or any(
                a is not b for a, b in zip(completed, self.prefix)
            ):
                return mod(completed, partial)
            if completed[-1] is not self.tail:
                write_slot[(n,)](
                    completed[-1].contiguous(), self.slab, self.rms, S, 1e-6,
                    k - 2, D, N=D // 128, INV=1.0 / D,
                )
            self.prefix = completed
        logits = torch.empty((B, T, k), device=partial.device, dtype=torch.float32)
        args = (self.slab, self.rms, mod.score_weight(), logits, S, k, n, D, SCORE_ROWS, D // 128)
        _score[(grid, k - 1)](*args)
        _score[(grid, 1)](*args, src=partial.contiguous())
        self.tail = partial

        return fused_mix(self.slab, logits.softmax(-1), k, S * D, partial.dtype)

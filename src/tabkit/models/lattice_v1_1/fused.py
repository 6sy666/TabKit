"""Inference-only two-layer AttnRes for Lattice 1.1.

Share the 1.0 reduction and weighted sum. Keep the 1.1 dot-then-scale
score and native softmax, including when building the context cache.
"""

import torch
import triton

from ..lattice.kernels._fast_attnres import SCORE_ROWS, fused_mix, score512, write_slot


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
        score512[(grid, k - 1)](*args, SCALE_AFTER_DOT=True)
        score512[(grid, 1)](*args, SCALE_AFTER_DOT=True, src=partial.contiguous())
        self.tail = partial

        return fused_mix(self.slab, logits.softmax(-1), k, S * D, partial.dtype)

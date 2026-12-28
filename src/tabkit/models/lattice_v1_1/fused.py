"""Inference-only two-layer AttnRes for Lattice 1.1.

Share the 1.0 reduction and weighted sum. Keep the 1.1 dot-then-scale
score and native softmax, including when building the context cache.
"""

import torch
import triton
import triton.language as tl

from ..lattice.kernels._fast_attnres import _add_rn, _mul_rn, _tree512, fused_mix


@triton.jit
def score(
    bank,
    rms,
    src,
    weight,
    out,
    rows,
    count,
    slots,
    D: tl.constexpr,
    R: tl.constexpr,
    WRITE: tl.constexpr,
):
    # Reuse the prefix. Compute and store the changing tail's inverse RMS
    # together with its score, with the same reduction as torch.sum/mean.
    k = tl.program_id(1)
    if WRITE:
        k = count - 1
    row = tl.program_id(0) * R + tl.arange(0, R)
    ok = row < rows
    cols = tl.arange(0, 128)
    pos = (row * slots + k)[:, None] * D + cols[None, :]
    a = tl.zeros((R, 128), tl.float32)
    b = tl.zeros((R, 128), tl.float32)
    for j in tl.static_range(D // 128):
        if WRITE:
            v = tl.load(
                src + row[:, None] * D + cols[None, :] + j * 128, ok[:, None], 0.0
            ).to(tl.float32)
            tl.store(bank + pos + j * 128, v, ok[:, None])
            b = _add_rn(b, _mul_rn(v, v))
        else:
            v = tl.load(bank + pos + j * 128, ok[:, None], 0.0)
        w = tl.load(weight + cols + j * 128)
        a = _add_rn(a, _mul_rn(v, w[None, :]))
    if WRITE:
        r = tl.rsqrt(
            _add_rn(_tree512(b, R) * (1.0 / D), tl.full((R,), 1.0e-6, tl.float32))
        )
        tl.store(rms + row * slots + k, r, ok)
    else:
        r = tl.load(rms + row * slots + k, ok, 0.0)
    tl.store(out + row * count + k, _mul_rn(_tree512(a, R), r), ok)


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
        grid = triton.cdiv(n, 4)
        w = mod.key_gain.float() * mod.score.weight[0].float()
        k = len(completed) + 1
        logits = torch.empty((B, T, k), device=partial.device, dtype=torch.float32)
        if completed is not self.prefix:
            # At each block boundary the last attention input becomes a
            # completed source. Only the initial source needs an extra write.
            if len(completed) == len(self.prefix):
                # The final query layer slices every completed block by [0:].
                # Accept new tensor views only if they alias exactly the same data.
                if any(not a.is_set_to(b) for a, b in zip(completed, self.prefix)):
                    return mod(completed, partial)
            elif len(completed) != len(self.prefix) + 1 or any(
                a is not b for a, b in zip(completed, self.prefix)
            ):
                return mod(completed, partial)
            elif completed[-1] is not self.tail:
                score[(grid, 1)](
                    self.slab,
                    self.rms,
                    completed[-1].contiguous(),
                    w,
                    logits,
                    n,
                    k - 1,
                    S,
                    D,
                    4,
                    True,
                )
            self.prefix = completed
        score[(grid, k - 1)](
            self.slab, self.rms, partial, w, logits, n, k, S, D, 4, False
        )
        score[(grid, 1)](
            self.slab, self.rms, partial.contiguous(), w, logits, n, k, S, D, 4, True
        )
        self.tail = partial

        return fused_mix(self.slab, logits.softmax(-1), k, S * D, partial.dtype)

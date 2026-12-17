"""Connect the shared RMSNorm kernels to Lattice head layouts and RoPE tables."""

import torch

from ....nn.rmsnorm import try_head_rms_norm
from ....nn.rotary import RotaryEmbedding
from ..layers.norms import QKRMSNorm


def fused_norm(self, x):
    if x.ndim and x.size(-1) == self.head_dim:
        out = try_head_rms_norm(x, self.weight, self.eps)
        if out is not None:
            return out
    return QKRMSNorm.forward(self, x)


def can_fuse_rope(rope):
    return (
        isinstance(rope, RotaryEmbedding)
        and not rope.interleaved
        and not rope.sdm_numerics
        and not rope.freqs.requires_grad
        and rope.freqs.numel() == 8
    )


def make_rope_norm(rope, tables):
    def eager(self, x):
        return QKRMSNorm.forward(self, rope.rotate_queries_or_keys(x))

    if not can_fuse_rope(rope):
        return eager

    def forward(self, x):
        if (not x.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling()
                or x.ndim < 2 or x.dtype != torch.float16 or x.size(-1) != 16 or self.head_dim != 16):
            return eager(self, x)
        amp = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        if amp not in (None, x.dtype) or (
            rope.freqs.dtype != x.dtype and (amp is None or rope.freqs.dtype != torch.float32)
        ):
            return eager(self, x)
        key = (x.device, x.dtype, x.size(-2), amp)
        if key not in tables:
            cos, sin = rope.tables(x)
            tables[key] = cos.contiguous(), sin.contiguous()
        out = try_head_rms_norm(x, self.weight, self.eps, rope=tables[key])
        return out if out is not None else eager(self, x)

    return forward

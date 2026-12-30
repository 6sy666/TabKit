# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See ../models/inpriora/NOTICE.
"""SwiGLU dispatch for split and packed projections, with an eager autograd path."""

from functools import cache, lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..kernels.triton import can_fuse
from ._backends import FUSION_BACKENDS, has_forward_hooks, observe

_MAX_PACKED_WIDTH = 8192


@cache
def _kernel():
    try:
        from ..kernels.triton.swiglu import swiglu
    except ImportError:
        return None
    return swiglu


def _eligible(x, *, projection_input=False):
    return (
        can_fuse(x)
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (projection_input or x.is_contiguous())
        and _kernel() is not None
    )


class PackedGateUp:
    """Keep one inference copy of two linear projections at the active GEMM precision."""

    def __init__(self):
        self._pack = lru_cache(maxsize=1)(self._pack_weights)

    def __reduce__(self):
        # Checkpoints and deep copies only need the original linear layers.
        return type(self), ()

    def clear(self):
        self._pack.cache_clear()

    @staticmethod
    @torch.no_grad()
    def _pack_weights(gate, up, gate_bias, up_bias, versions, placement, dtype):
        return torch.cat((gate, up)).to(dtype), torch.cat((gate_bias, up_bias)).to(dtype)

    def weights(self, gate: nn.Linear, up: nn.Linear, dtype: torch.dtype | None):
        # Keep custom projections and observable calls on the split path.
        if (
            type(gate) is not nn.Linear or type(up) is not nn.Linear
            or gate.weight.shape != up.weight.shape or 2 * gate.out_features > _MAX_PACKED_WIDTH
            or has_forward_hooks(gate) or has_forward_hooks(up)
        ):
            return None
        params = (gate.weight, up.weight, gate.bias, up.bias)
        if any(p is None or p.is_inference() or p.dtype == torch.float64 for p in params):
            return None
        # Include in-place edits and precision changes in the cache key.
        versions = tuple(p._version for p in params)
        placement = (gate.weight.device, gate.weight.dtype)
        return self._pack(*params, versions, placement, dtype or gate.weight.dtype)

    def project(self, x: Tensor, gate: nn.Linear, up: nn.Linear) -> Tensor | None:
        # Only the projection output must be contiguous for the Triton kernel.
        if not x.numel() or not _eligible(x, projection_input=True):
            return None
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        params = self.weights(gate, up, dtype)
        return F.linear(x, *params) if params is not None else None


def _check_fallback(backend):
    if backend == "triton":
        raise RuntimeError("Triton SwiGLU requires supported contiguous CUDA projections in inference mode")
    if backend not in FUSION_BACKENDS:
        raise ValueError(f"Unknown SwiGLU backend {backend!r}")


def try_silu_mul(gate, value, *, bf16_workspace=False):
    """Try a split projection. Only pass a private, disposable FP16 value as BF16 workspace."""
    if (
        not _eligible(gate)
        or value.device != gate.device
        or value.dtype != gate.dtype
        or value.shape != gate.shape
        or not value.is_contiguous()
    ):
        return None
    if bf16_workspace:
        if value.dtype != torch.float16:
            return None
        # Multiply in FP32 before casting to BF16 to avoid overflowing FP16.
        out = value.view(torch.bfloat16)
    else:
        out = torch.empty_like(gate)
    # Cache construction can leave the last layer with no query rows.
    if not out.numel():
        return out
    observe("swiglu", "triton")
    return _kernel()(gate, value, out, round_silu=not bf16_workspace)


def silu_mul(gate: Tensor, value: Tensor, *, backend="torch") -> Tensor:
    """Apply SiLU to the gate, then multiply by the separate value projection."""
    if backend != "torch":
        if backend in ("auto", "triton"):
            result = try_silu_mul(gate, value)
            if result is not None:
                return result
        _check_fallback(backend)
    observe("swiglu", "torch")
    return F.silu(gate) * value


def triton_swiglu(packed: Tensor, *, gate_first: bool, round_silu=False) -> Tensor | None:
    """Try packed projections. The fast FP32 product rounds once on store."""
    if (
        not _eligible(packed) or not packed.ndim or packed.size(-1) % 2
        or packed.size(-1) > _MAX_PACKED_WIDTH
        or (not round_silu and packed.dtype == torch.float32)
    ):
        return None
    width = packed.size(-1) // 2
    out = packed.new_empty((*packed.shape[:-1], width))
    if not out.numel():
        return out
    observe("swiglu", "triton")
    return _kernel()(
        packed, packed, out, packed_width=width, gate_first=gate_first,
        round_silu=round_silu,
    )


def packed_swiglu(packed: Tensor, *, gate_first: bool, backend="torch", round_silu=False) -> Tensor:
    """Apply SwiGLU in either layout. Set round_silu for ATen-style Triton rounding."""
    if not packed.ndim or packed.size(-1) % 2:
        raise ValueError("Packed SwiGLU requires two equal-width projections")
    if backend != "torch":
        if backend in ("auto", "triton"):
            result = triton_swiglu(packed, gate_first=gate_first, round_silu=round_silu)
            if result is not None:
                return result
        _check_fallback(backend)
    first, second = packed.chunk(2, dim=-1)
    return silu_mul(first, second) if gate_first else silu_mul(second, first)

"""Last-axis RMSNorm backends for native tabular models."""

from contextlib import contextmanager
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.triton import can_fuse
from ._backends import configure_operators, observe, record_operator_backends
from .rotary import apply_rotary


# ATen uses a different per-head reduction when the fused operator is present.
HAS_FUSED_RMS_NORM = torch.version.cuda is not None and hasattr(torch.ops.aten, "_fused_rms_norm")

_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@contextmanager
def record_rmsnorm_backends():
    with record_operator_backends() as observed:
        yield observed["rmsnorm"]


def _torch_norm(x, weight, eps, *, output_dtype, rope):
    if rope is not None:
        x = apply_rotary(x, rope)
    if output_dtype is None:
        return F.rms_norm(x, (x.size(-1),), weight, eps)
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
        if weight is not None:
            weight = weight.float()
    return F.rms_norm(x, (x.size(-1),), weight, eps).to(output_dtype)


@lru_cache(maxsize=1)
def _triton_kernels():
    try:
        from ..kernels.triton import rmsnorm
    except ImportError:
        return None
    return rmsnorm


def try_head_rms_norm(x, weight, eps, *, rope=None):
    """Fuse optional split-half RoPE and RMSNorm on strided [..., S, D] FP16 heads."""
    if (
        not can_fuse(x) or x.dtype != torch.float16 or not 1 <= x.ndim <= 5
        or x.size(-1) not in ((16, 32, 64, 128) if HAS_FUSED_RMS_NORM else (16,))
        or weight is None or weight.device != x.device or weight.shape != (x.size(-1),)
        or not weight.is_contiguous() or weight.dtype not in _DTYPES
        # The strided kernel uses 32-bit offsets.
        or not 0 < x.numel() < 2**31
        or x.untyped_storage().nbytes() // x.element_size() >= 2**31
    ):
        return None
    if rope is not None and (
        x.ndim < 2 or len(rope) != 2 or any(
            t.device != x.device or t.dtype not in (x.dtype, torch.float32)
            or not t.is_contiguous() or t.shape != (x.size(-2), x.size(-1) // 2)
            for t in rope
        ) or rope[0].dtype != rope[1].dtype
    ):
        return None
    kernels = _triton_kernels()
    if kernels is None:
        return None
    if eps is None:
        eps = torch.finfo(torch.float32).eps
    observe("rmsnorm", "triton")
    if rope is not None:
        observe("rotary", "triton")
    return kernels.head_norm(x, weight, eps, rope=rope, vectorized=HAS_FUSED_RMS_NORM)


@lru_cache(maxsize=32)
def _autocast_output_dtype(device, dtype, weight_dtype, amp_dtype):
    # PyTorch 2.12 added rms_norm to the CUDA autocast fp32 list. Match the
    # installed torch policy once per dtype combination without synchronizing the GPU.
    probe = torch.ones(4, device=device, dtype=dtype)
    weight = None if weight_dtype is None else probe.to(weight_dtype)
    with torch.autocast("cuda", dtype=amp_dtype):
        return F.rms_norm(probe, (4,), weight, 1e-6).dtype


def _can_use_triton(x, weight, rope):
    if not can_fuse(x) or not x.ndim:
        return False
    width = x.size(-1)
    return (
        x.dtype in _DTYPES
        and 4 <= width <= 4096
        and width & (width - 1) == 0
        and (
            weight is None
            or (
                weight.device == x.device
                and weight.dtype in _DTYPES
                and weight.shape == (width,)
            )
        )
        and (
            rope is None
            or (
                x.ndim >= 3
                and len(rope) == 2
                and all(
                    t.device == x.device
                    and t.dtype == x.dtype
                    and t.shape == (x.size(-3), width // 2)
                    for t in rope
                )
            )
        )
        and _triton_kernels() is not None
    )


_CUSTOM = {}


def register_rmsnorm_backend(name, function):
    """Register fn(x, weight, eps, *, output_dtype, rope) for last-axis normalization."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in rmsnorm_backends()
        or not callable(function)
    ):
        raise ValueError(f"Invalid or already registered RMSNorm backend: {name!r}")
    _CUSTOM[name] = function


def rmsnorm_backends():
    return ("torch", "triton", "auto", *sorted(_CUSTOM))


def rms_norm(
    x, weight=None, eps=None, *, backend="torch", output_dtype=None, rope=None
):
    """Normalize the last axis. None as output dtype requests PyTorch's native behavior."""
    if backend in ("auto", "triton"):
        if _can_use_triton(x, weight, rope):
            backend = "triton"
        elif backend == "auto":
            backend = "torch"
        else:
            raise RuntimeError(
                f"Triton RMSNorm cannot run on {x.device} with shape {tuple(x.shape)}, "
                f"{x.dtype}, grad_enabled={torch.is_grad_enabled()}. "
                "It requires Triton and eager NVIDIA GPU inference (compute capability 8.0+) with FP16/BF16/FP32 "
                "and a power-of-two last dimension from 4 to 4096."
            )
    if backend == "torch":
        fn = _torch_norm
    elif backend == "triton":
        fn = _triton_kernels().rmsnorm_cast
        if output_dtype is None:
            output_dtype = x.dtype
            if x.dtype != torch.float32 and torch.is_autocast_enabled("cuda"):
                output_dtype = _autocast_output_dtype(
                    x.device,
                    x.dtype,
                    None if weight is None else weight.dtype,
                    torch.get_autocast_dtype("cuda"),
                )
        # Context-only Kumo passes have no query rows. A zero-sized launch is invalid.
        if x.numel() == 0:
            return torch.empty_like(x, dtype=output_dtype)
        if eps is None:
            eps = torch.finfo(torch.float32).eps
    else:
        fn = _CUSTOM[backend]
    result = fn(x, weight, eps, output_dtype=output_dtype, rope=rope)
    observe("rmsnorm", backend)
    if rope is not None and backend == "triton":
        observe("rotary", "triton")
    return result


class RMSNorm(nn.RMSNorm):
    """Same checkpoint parameters as nn.RMSNorm; select the backend per model."""

    rmsnorm_backend = "torch"

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps, backend=self.rmsnorm_backend)


def inference_autocast_dtype(x):
    """Return the CUDA autocast output dtype used by SDM during inference."""
    if (
        x.is_cuda
        and torch.is_autocast_enabled("cuda")
        and not torch.is_grad_enabled()
        and x.dtype in _DTYPES
    ):
        return torch.get_autocast_dtype("cuda")
    return None


def autocast_rms_norm(x, weight, eps, *, backend, rope=None):
    """SDM-style fusion only under CUDA inference autocast in automatic mode."""
    dtype = inference_autocast_dtype(x)
    if backend == "auto" and dtype is None:
        backend = "torch"
    return rms_norm(x, weight, eps, backend=backend, output_dtype=dtype, rope=rope)


class AutocastRMSNorm(RMSNorm):
    def forward(self, x, *, rope=None):
        return autocast_rms_norm(
            x, self.weight, self.eps, backend=self.rmsnorm_backend, rope=rope
        )


def configure_rmsnorm(network, backend):
    configure_operators(network, rmsnorm_backend=backend)


def folded_rms_norm(x, eps=None, *, output_dtype=None, out=None, backend="torch"):
    """Weight-free RMSNorm when the gain is folded into the next projection.

    A supplied output buffer belongs to the caller and must have separate storage.
    Strided 3D batches are read in place when channels are contiguous.
    """
    dtype = output_dtype or x.dtype
    acc = torch.float64 if x.dtype == torch.float64 else torch.float32
    eps = torch.finfo(acc).eps if eps is None else float(eps)
    if out is not None and (out.device != x.device or out.dtype != dtype or out.shape != x.shape):
        raise ValueError("Folded RMSNorm workspace must match shape, output dtype and device")
    width = x.size(-1)
    if backend in ("auto", "triton"):
        if (
            x.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and x.numel() and x.dtype in _DTYPES and dtype in _DTYPES
            and width <= 1024 and not width & (width - 1)
            and (x.is_contiguous() or (x.ndim == 3 and x.stride(-1) == 1 and x.size(0) <= 65535))
            and (out is None or out.is_contiguous()) and _triton_kernels() is not None
        ):
            if out is None:
                out = x.new_empty(x.shape, dtype=dtype)
            observe("rmsnorm", "triton")
            return _triton_kernels().folded(x, out, eps)
        if backend == "triton":
            raise RuntimeError("Triton folded RMSNorm requires compatible CUDA inference tensors")
    elif backend != "torch":
        raise ValueError(f"Unknown folded RMSNorm backend {backend!r}")
    observe("rmsnorm", "torch")
    result = F.rms_norm(x.to(acc), (width,), None, eps).to(dtype)
    return result if out is None else out.copy_(result)

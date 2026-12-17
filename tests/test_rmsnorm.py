import pytest
import torch
from torch.nn import functional as F

import tabkit as tk
from tabkit.nn.rmsnorm import record_rmsnorm_backends, rms_norm


def test_cpu_default_and_auto_preserve_gradients():
    x = torch.randn(3, 12, requires_grad=True)
    w = torch.rand(12, requires_grad=True)
    with record_rmsnorm_backends() as used:
        expected = F.rms_norm(x, (12,), w, 1e-6)
        for backend in ("torch", "auto"):
            actual = rms_norm(x, w, 1e-6, backend=backend)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), (x, w)),
                torch.autograd.grad(expected.sum(), (x, w), retain_graph=True),
            )
        assert used == {"torch"}
    with pytest.raises(RuntimeError, match="Triton RMSNorm"):
        rms_norm(x, w, backend="triton")


def test_instance_backend_and_checkpoint(tmp_path, monkeypatch):
    from tabkit.nn import rmsnorm

    monkeypatch.setattr(rmsnorm, "_CUSTOM", rmsnorm._CUSTOM.copy())
    name = "test_rmsnorm"

    def custom(x, weight, eps, *, output_dtype, rope):
        assert output_dtype is None and rope is None
        return F.rms_norm(x, (x.size(-1),), weight, eps)

    tk.register_rmsnorm_backend(name, custom)
    cfg = tk.KumoConfig(
        cell_channels=32,
        icl_channels=64,
        num_embedding_layers=1,
        num_icl_layers=1,
        rmsnorm_backend=name,
    )
    model = tk.AutoModelForTabularClassification.from_config(cfg).eval()
    model.save_pretrained(tmp_path)
    own = tk.AutoModelForTabularClassification.from_pretrained(tmp_path)
    other = tk.AutoModelForTabularClassification.from_pretrained(
        tmp_path, rmsnorm_backend="torch"
    )
    args = (
        torch.randn(2, 9, 4),
        torch.zeros(2, 7, dtype=torch.long),
        torch.zeros(2, 4, dtype=torch.bool),
    )
    with torch.no_grad(), record_rmsnorm_backends() as observed:
        result = own(*args)
        assert observed == {name}
        observed.clear()
        torch.testing.assert_close(other(*args), result)
        assert observed == {"torch"}
    with pytest.raises(ValueError, match="Unknown RMSNorm"):
        tk.KumoConfig(rmsnorm_backend="typo")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rotary", [False, True])
def test_cuda_backend_precision_and_layout(dtype, rotary):
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires supported NVIDIA hardware")
    x = torch.randn(2, 7, 2, 64, device="cuda", dtype=dtype)[..., ::2]
    w = torch.rand(64, device=x.device)[::2]
    phase = torch.randn(x.size(-3), 16, device=x.device)
    rope = (phase.cos().to(dtype), phase.sin().to(dtype)) if rotary else None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for output_dtype in (None, dtype, torch.float16):
            opts = dict(rope=rope, output_dtype=output_dtype)
            expected = rms_norm(x, w, 1e-6, **opts)
            with record_rmsnorm_backends() as used:
                result = rms_norm(x, w, 1e-6, backend="auto", **opts)
                assert used == {"triton"}
            torch.testing.assert_close(result, expected)
        empty = x[:, :0]
        expect_empty = rms_norm(empty, w)
        torch.testing.assert_close(rms_norm(empty, w, backend="triton"), expect_empty)
        with record_rmsnorm_backends() as used:
            rms_norm(x[..., :11], backend="auto")
            assert used == {"torch"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_official_automatic_kernel_eligibility(monkeypatch):
    from tabkit.models.inpriora.layers import ops
    from tabkit.nn.rmsnorm import autocast_rms_norm
    from tabkit.nn import swiglu

    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires supported NVIDIA hardware")

    x = torch.randn(7, 64, device="cuda")
    half = x.half()
    monkeypatch.delenv("INPRIORA_DISABLE_TRITON", raising=False)
    with torch.inference_mode(), record_rmsnorm_backends() as seen:
        autocast_rms_norm(half, None, 1e-6, backend="auto")
        ops.rms_norm(x, backend="auto")
        assert seen == {"torch"}
        seen.clear()
        with torch.autocast("cuda", dtype=torch.float16):
            autocast_rms_norm(x, None, 1e-6, backend="auto")
        ops.rms_norm(half, backend="auto")
        assert seen == {"triton"}
        fused = swiglu.triton_swiglu(half, gate_first=False)
        assert fused is not None
        torch.testing.assert_close(ops.swiglu(half, backend="auto"), fused)
        monkeypatch.setenv("INPRIORA_DISABLE_TRITON", "1")
        seen.clear()
        ops.rms_norm(half, backend="auto")
        assert seen == {"torch"}
        monkeypatch.setattr(swiglu, "triton_swiglu", lambda *a, **kw: pytest.fail("disabled"))
        torch.testing.assert_close(ops.swiglu(half, backend="auto"), ops.swiglu(half))

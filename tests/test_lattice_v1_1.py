"""Offline checks for the Lattice 1.1 checkpoint and table contracts."""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_config, task_factory

import tabkit as tk


def _head(task, **options):
    name = "Lattice-1.1-tiny"
    return task_factory(task).from_name(
        name, interface="native", **small_config(name), **options
    ).eval()


def _table():
    frame = pd.DataFrame({"x": np.arange(24, dtype=float), "z": ["a", "b", "c"] * 8})
    frame.loc[3, "x"] = np.nan
    frame.loc[22, "z"] = "unseen"
    frame["constant"] = 1
    return frame.iloc[:18], frame.iloc[18:]


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("shared", [False, True])
def test_mixed_table_replay(task, shared):
    x, query = _table()
    cls = task == "classification"
    y = np.array(["bee", "ant", "cat"] * 6) if cls else 200 + np.arange(len(x)) * 10
    options = {"preprocessing": {"transforms": ["identity", "power"]}} if shared else {}
    head = _head(task, member_batch_size=3, **options)

    def values(context, frame):
        result = context.predict(frame)
        if cls:
            np.testing.assert_array_equal(result.classes, np.unique(y))
            np.testing.assert_allclose(result.probabilities.sum(1), 1, atol=1e-6)
            return result.probabilities
        assert np.isfinite(result.mean).all() and (result.mean > 100).all()
        assert (np.diff(result.quantiles, axis=1) >= 0).all()
        return result.mean

    with head.prepare_support(x, y) as joint:
        expected = values(joint, query)
    with head.prepare_context(x, y, stream_from_cpu=True) as cached:
        assert cached.kind == "kv" and cached.cache_bytes > 0
        np.testing.assert_allclose(values(cached, query), expected, rtol=2e-5, atol=2e-6)
        cached.offload()
        with pickle.loads(pickle.dumps(cached)) as restored:
            rows = query[query.columns[::-1]]
            actual = np.concatenate([values(restored, rows[:1]), values(restored, rows[1:])])
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_many_classes_keep_support():
    x, query = _table()
    with _head("classification").prepare_context(x, np.arange(len(x)) % 11) as context:
        assert context.kind == "support"
        result = context.predict(query)
        assert result.probabilities.shape == (6, 11)
        np.testing.assert_allclose(result.probabilities.sum(1), 1, atol=1e-6)


def test_local_checkpoint_validation(tmp_path):
    loader = tk.Lattice11ForTabClassification.from_native_checkpoint
    path = tmp_path / "cls.ckpt"
    with pytest.raises(ValueError, match="local Lattice 1.1"):
        tk.inference_preset("Lattice-1.1").resolve_checkpoint("classification")
    torch.save({"model_impl": "other"}, path)
    with pytest.raises(ValueError, match="Lattice 1.1"):
        loader(path)
    meta = {"lattice_version": "1.1", "model_size": "tiny", "task": "regression"}
    torch.save({"model_impl": "lattice_v1_1", "config": meta}, path)
    with pytest.raises(ValueError, match="task"):
        loader(path)
    with pytest.raises(ValueError, match="size"):
        tk.Lattice11ForTabRegression.from_native_checkpoint(path, size="small")


@pytest.mark.parametrize("task", ["classification", "regression"])
@torch.no_grad()
def test_checkpoint_key_conversion_and_strict_loading(tmp_path, task):
    """A portable fixture uses the publisher's layer names and no SDK."""
    head = _head(task)
    state = {}
    for name, tensor in head.network.state_dict().items():
        if name.startswith("head."):
            name = "icl_block." + name
        name = name.replace(".sdpa.query_scaling.", ".query_scaling.")
        for part in ("gate", "up", "down"):
            name = name.replace(f".mlp.1.w_{part}.", f".mlp.1.{part}_lin.")
        state[name] = tensor
    path = tmp_path / "fixture.ckpt"
    blob = {
        "model_impl": "lattice_v1_1",
        "config": {"lattice_version": "1.1", "model_size": "tiny", "task": task},
        "state_dict": state,
    }
    torch.save(blob, path)
    options = small_config("Lattice-1.1-tiny")
    restored = type(head).from_native_checkpoint(path, **options)
    torch.testing.assert_close(restored.state_dict(), head.state_dict())
    del state["icl_block.head.0.weight"]
    torch.save(blob, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        type(head).from_native_checkpoint(path, **options)


def test_prefix_uses_the_same_member_draws(tmp_path):
    x, query = _table()
    y = np.arange(len(x)) % 3
    _head("classification").save_pretrained(tmp_path)

    def fit(count, batch):
        model = tk.AutoModel.from_name(
            "Lattice-1.1-tiny", task="classification", device="cpu", pretrained_dir=tmp_path,
            num_estimators=count, member_batch_size=batch, random_state=0,
        )
        return model.fit(x, y).predict_members(query)

    full = fit(8, 3)
    part = fit(3, 2)
    assert full.values.shape == (8, len(query), 3)
    np.testing.assert_allclose(full.values[:3], part.values, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("width", [256, 512])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fastpath")
@torch.inference_mode()
def test_fused_residual_bank_matches_checkpoint_order(width):
    pytest.importorskip("triton")
    from tabkit.models.lattice_v1_1.fused import Mixer
    from tabkit.models.lattice_v1_1.layers import BlockAttentionResidual

    generator = torch.Generator(device="cuda").manual_seed(17)
    module = BlockAttentionResidual(width).cuda()
    module.score.weight.normal_(generator=generator)
    inputs = torch.randn(7, 2, 13, width, device="cuda", generator=generator).bfloat16()
    mix = Mixer(inputs[0])
    completed = (inputs[0],)
    for partial in inputs[1:]:
        actual = mix(module, completed, partial)
        torch.testing.assert_close(actual, module(completed, partial), rtol=0, atol=0)
        completed = (*completed, partial)

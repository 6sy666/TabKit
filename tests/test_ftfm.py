"""FTFM support chunking, input gradients and checkpoint round trips."""

import numpy as np
import pandas as pd
import pytest
import torch

from tabkit import (
    AutoModelForTabularClassification, FTFMConfig, PreprocessingConfig, TableTensor, TabularTask,
)


def table_case(classes):
    rng = np.random.default_rng(20)
    rows = classes * 4 + 5
    frame = pd.DataFrame({
        "value": rng.standard_normal(rows),
        "skew": rng.lognormal(size=rows),
        "constant": 1.0,
        "group": np.resize(["A", "B", "C"], rows).astype(object),
    })
    frame.loc[[1, 3, rows - 1], "value"] = np.nan
    frame.loc[[4, rows - 2], "group"] = None
    frame.loc[rows - 1, "group"] = "unknown"
    labels = np.tile([f"class-{i:02}" for i in range(classes)], 4)
    return frame.iloc[:-5], labels, frame.iloc[-5:]


@pytest.mark.parametrize(("device", "grid_device", "autocast"), [
    ("cpu", "cpu", False),
    ("cuda", "cpu", False),
    ("cuda", "cpu", True),
    ("cuda", "cuda", True),
])
@torch.inference_mode()
def test_chunked_support_matches_dense_context(device, grid_device, autocast, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required to test moving the support grid through host memory")
    model = AutoModelForTabularClassification.from_config(
        FTFMConfig(dim=32, num_heads=4, num_layers=3)
    ).to(device).eval()
    rng = torch.Generator().manual_seed(123)
    support = torch.randn(2, 13, 5, generator=rng).to(device)
    support[:, 2, 3] = torch.nan
    query = torch.randn(2, 4, 5, generator=rng).to(device)
    labels = torch.randint(3, (2, 13), generator=rng).to(device)
    encoded_labels = torch.nn.functional.one_hot(labels, model.config.max_classes).float()
    stats = model.embedder.feature_stats(support)
    storage = torch.device(grid_device)
    with torch.autocast(device, dtype=torch.float16, enabled=autocast):
        dense = model._encode_support_dense(support, encoded_labels, stats)
        if device == "cuda":
            monkeypatch.setattr(model, "_support_plan", lambda _: (4, storage, False))
            chunked = model.encode_support(support, labels)
        else:
            chunked = model._encode_support_chunked(support, encoded_labels, stats, 4, storage)
        actual = model.decode_query(query, chunked)
        expected = model.decode_query(query, dense)
    tolerance = dict(atol=2e-3, rtol=2e-3) if autocast else dict(atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(actual, expected, **tolerance)


@pytest.mark.parametrize("custom_views", [False, True])
def test_mixed_tensor_query_preserves_values_and_gradients(custom_views):
    views = PreprocessingConfig(backend="torch", transforms=("identity", "power")) if custom_views else None
    model = AutoModelForTabularClassification.from_config(
        FTFMConfig(dim=16, num_heads=2, num_layers=2, num_estimators=2, preprocessing=views)
    ).eval()
    train, labels, query = table_case(3)
    values = torch.tensor(query["value"].to_numpy(), requires_grad=True)
    table = TableTensor.from_pandas(query).with_numeric_columns({"value": values})
    with model.prepare_context(train, labels) as context:
        expected = context.predict(query).probabilities
        scores = context.predict_tensor(table).scores
        np.testing.assert_allclose(scores.detach().numpy(), expected, atol=1e-5)
        grad, = torch.autograd.grad(scores[:, 0].sum(), values)
        assert grad.isfinite().all() and grad[:-1].abs().max() > 0 and grad[-1] == 0


@torch.inference_mode()
def test_context_separation_and_pretrained_round_trip(tmp_path):
    factory = AutoModelForTabularClassification
    model = factory.from_config(
        FTFMConfig(dim=16, num_heads=2, num_layers=2, num_estimators=2)
    ).eval()
    train, labels, query = table_case(3)
    other_labels = np.roll(labels, 1)
    with (
        model.prepare_context(train, labels) as first,
        model.prepare_context(train, other_labels) as second,
        model.prepare_support(train, labels) as uncached,
    ):
        prediction = first.predict(query).probabilities
        assert first.cache_info().total_bytes > 0
        assert uncached.cache_info().total_bytes == 0
        second.predict(query)
        first.offload()
        np.testing.assert_allclose(first.predict(query).probabilities, prediction)
        np.testing.assert_allclose(uncached.predict(query).probabilities, prediction)
    model.save_pretrained(tmp_path)
    restored = factory.from_pretrained(tmp_path)
    actual = restored.predict(TabularTask(train, labels, query))
    np.testing.assert_allclose(actual.probabilities, prediction, atol=1e-6)

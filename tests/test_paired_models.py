"""Offline checks for the dual-stream and column-summary architectures."""

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_kumo_architecture

import tabkit as tk
from tabkit.models.exaone_tabular_1_5.cells import _ranks, _statistics
from tabkit.models.tabldm_v2.modeling_tabldm_v2 import DualStreamCells


MODELS = ("EXAONE-Tabular-1.5", "Xiaomi-TabLDM-2")


def small_head(name, task, members=3):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        config = tk.AutoConfig.for_model(
            name, task=task, interface="native", num_estimators=members,
            estimator_batch_size=2, **small_kumo_architecture(num_icl_heads=4),
        )
        factory = (
            tk.AutoModelForTabClassification
            if task == "classification" else tk.AutoModelForTabRegression
        )
        head = factory.from_config(config).eval()
        # Exercise active residuals and the second feature stream on a fresh model.
        with torch.no_grad():
            for key, parameter in head.named_parameters():
                if "out_lin.weight" in key or key.endswith("dual_gate"):
                    parameter.normal_(std=0.1)
        return head


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("classes", [0, 2, 3, 12])
def test_label_order_cache_and_independent_queries(name, classes):
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.normal(size=(31, 5)), columns=list("abcde"))
    x["b"] = pd.Categorical(["y", "x", None, "z"] * 7 + ["unseen", None, "y"])
    x.iloc[0, 2] = np.nan
    y = np.arange(28) % classes * 3 + 7 if classes else rng.normal(size=28)
    task = "classification" if classes else "regression"
    head = small_head(name, task)
    support, q = x.iloc[:28], x.iloc[28:][list("bdeac")]
    prediction = head.predict(tk.TabTask(support, y, q))
    cached = head.prepare_context(support, y)

    def values(result):
        return result.probabilities if classes else result.mean

    if classes:
        np.testing.assert_array_equal(prediction.classes, np.unique(y))
        np.testing.assert_allclose(values(prediction).sum(1), 1, atol=1e-6)
    expected = values(prediction)
    assert np.isfinite(expected).all()
    for subset in ([2, 1, 0], [0], [1, 1]):
        actual = values(cached.predict(q.iloc[subset]))
        np.testing.assert_allclose(actual, expected[subset], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_training_uses_only_support_labels(name, task):
    head = small_head(name, task)
    x = torch.randn(2, 12, 5, requires_grad=True)
    y = torch.arange(9).expand(2, -1) % 3 if task == "classification" else torch.randn(2, 9)
    scores = head(x, y)
    assert scores.shape == (2, 3, 10 if task == "classification" else 999)
    grad, = torch.autograd.grad(scores[0, 0, 0], x)
    assert torch.isfinite(grad).all()
    assert grad[0, 9].abs().sum() > 0
    assert grad[1].count_nonzero() == grad[0, 10:].count_nonzero() == 0


@pytest.mark.parametrize("width", [1, 2, 3, 4, 10, 80])
def test_two_cell_streams_share_parameters_and_imputation(width):
    layer = DualStreamCells(16)
    x = torch.randn(9, width)
    x[1, 0] = x[-1, 0] = torch.nan
    mask = torch.arange(width) % 2 == 0
    with torch.no_grad():
        layer.dual_gate.fill_(0.3)
        expected = layer(x, mask, 7, None)
        cache = {}
        layer(x[:7], mask, 7, cache)
        out = torch.empty(2, width, 16)
        actual = layer(x[7:], mask, 0, cache, out=out)
        assert actual.data_ptr() == out.data_ptr()
        torch.testing.assert_close(actual, expected[7:])


def test_empirical_rank_ties_endpoints_and_constant_columns():
    x = torch.tensor([[1., 2.], [1., 2.], [3., 2.], [5., 2.]])
    _, *tables = _statistics(x)
    query = torch.tensor([[0., 1.], [1., 2.], [2., 3.], [6., 2.]])
    expected = torch.tensor([[0., 0.], [.25, .5], [.5, 1.], [1., .5]])
    torch.testing.assert_close(_ranks(query, *tables), expected)


def test_balanced_groups_restore_classes_before_averaging():
    head = small_head(MODELS[0], "classification", members=32)
    state = head.context_class.create(head, np.arange(36).reshape(12, 3), np.arange(12) % 3, ())
    assert len(state.recipe.views) == 2
    outputs = []
    for i, view in enumerate(state.recipe.views):
        assert [m.numeric.variant for m in view.members] == (
            ["power"] * 4 + ["identity"] * 4 + ["robust"] * 8
        )
        scores = torch.tensor([[6.0 * i, 0.0, 0.0]])
        offset = int(view.members[0].offset)
        outputs.extend([scores.roll(-offset, -1)] * 16)
    expected = (scores.softmax(-1) + 1 / 3) / 2
    torch.testing.assert_close(state._pool(outputs), expected)


def test_tabldm_support_controls_numeric_parsing_and_one_hot_width():
    from tabkit.models.tabldm_v2.processing_tabldm_v2 import MultiViewRecipe

    frame = pd.DataFrame({
        "numeric": pd.Categorical(["1.5", "2", "3", "4"] * 50),
        "text": ["a", "b", "c", None] * 50,
        "constant": [None] * 200,
        "binary": [0.25, 0.75] * 100,
    })
    config = tk.TabLDMv2Config(task="classification", num_estimators=3)
    recipe = MultiViewRecipe(frame, np.arange(200) % 3, None, config, "cpu")
    assert recipe.categories == ["text"]
    assert recipe.numeric == ["numeric", "binary"]
    assert recipe.expand == ["text"]
    assert len(recipe.members) == 9
    query = frame.iloc[:2].copy()
    query["text"] = ["new", None]
    before = list(recipe._tables(query))
    assert before[0][0]["numeric"].tolist() == [1.5, 2.0]
    assert before[2][0].shape == (2, 6)
    np.testing.assert_array_equal(before[2][0].iloc[0, 2:], before[2][0].iloc[1, 2:])
    assert before[2][0].iloc[0, 2:].sum() == 1
    query.loc[query.index[1], "text"] = "a"
    after = list(recipe._tables(query))
    for (left, _), (right, _) in zip(before, after, strict=True):
        pd.testing.assert_series_equal(left.iloc[0], right.iloc[0])


def test_rank_tables_keep_extreme_support_values_when_subsampling():
    values = torch.arange(9000, dtype=torch.float32).unsqueeze(-1)
    _, knots, left, right = _statistics(values)
    assert knots.shape == (1, 8192)
    assert (knots[0, 0], knots[0, -1]) == (0, 8999)
    ranks = _ranks(values, knots, left, right)
    assert torch.all(ranks[1:] >= ranks[:-1])
    assert torch.isfinite(ranks).all()


@pytest.mark.parametrize("name", MODELS)
def test_constant_only_support_fails_before_attention(name):
    head = small_head(name, "classification")
    with pytest.raises(ValueError, match="varying features"):
        head.prepare_context(np.ones((8, 3)), np.arange(8) % 2)


def test_exaone_automatic_batching_obeys_memory_budget():
    from tabkit.models.exaone_tabular_1_5.inference import EXAONEBatchSizing

    config = tk.EXAONETabular15Config(task="classification")
    cost = EXAONEBatchSizing.from_config(config, 500, 7, 3, torch.float16)
    assert cost.members(32, 100 * cost.fit_per_member) == 8
    assert cost.members(32, 3 * cost.fit_per_member) == 3
    assert cost.members(4, None) == 1

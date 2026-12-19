"""Check paired scores against independent metrics and explicit repeated rows."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

import tabkit as tk


@pytest.mark.parametrize("metric", ["accuracy", "log_loss", "brier", "roc_auc"])
def test_paired_scores_match_reference_and_reverse(metric):
    y = np.arange(20) % 2
    p = np.linspace(0.1, 0.9, len(y))
    a = np.column_stack((1 - p, p))
    b = np.roll(a, 3, axis=0)
    options = dict(metric=metric, classes=[0, 1], n_resamples=100, random_state=4)
    result = tk.paired_comparison(y, a, b, **options)
    reverse = tk.paired_comparison(y, b, a, **options)

    def reference(proba):
        if metric == "accuracy":
            return accuracy_score(y, proba.argmax(axis=1))
        if metric == "log_loss":
            return log_loss(y, proba)
        if metric == "brier":
            return np.mean(np.sum((np.eye(2)[y] - proba) ** 2, axis=1))
        return roc_auc_score(y, proba[:, 1])

    assert result.first == pytest.approx(reference(a))
    assert result.second == pytest.approx(reference(b))
    assert result.n_valid == result.n_resamples == 100
    assert result.difference == pytest.approx(-reverse.difference)
    assert result.lower == pytest.approx(-reverse.upper)
    assert result.upper == pytest.approx(-reverse.lower)
    np.testing.assert_array_equal(a[:, 1], p)


@pytest.mark.parametrize("metric", ["mae", "rmse"])
@pytest.mark.parametrize("grouped", [True, False])
def test_bootstrap_matches_explicit_row_repetition(metric, grouped):
    y = np.array([1, 4, 3, 0, 6])
    a, b = y[::-1], y + 1
    groups = np.array(["a", "b", "b", "a", "c"]) if grouped else None
    result = tk.paired_comparison(
        y, a, b, metric=metric, groups=groups, n_resamples=123, confidence=0.8, random_state=9
    )
    blocks = [[0, 3], [1, 2], [4]] if grouped else [[i] for i in range(5)]
    rng = np.random.default_rng(9)
    diffs = []
    for _ in range(123):
        draws = rng.integers(len(blocks), size=len(blocks))
        ix = np.concatenate([blocks[j] for j in draws])
        error = abs(y[ix] - a[ix])
        score = error.mean() if metric == "mae" else np.sqrt(np.mean(error**2))
        diffs.append(score - 1)
    assert result.n_units == len(blocks)
    assert result.second == pytest.approx(1)
    np.testing.assert_allclose([result.lower, result.upper], np.quantile(diffs, [0.1, 0.9]))


def test_paired_oof_and_labelled_probabilities_align_classes_and_indices():
    y = pd.Series(["a", "b", "c", "c"], index=[8, 2, 4, 3])
    p = pd.DataFrame(np.eye(3)[[0, 1, 2, 2]], columns=list("abc"), index=y.index)
    oof = tk.OOFResult(p.to_numpy(), np.array([1, 0, 0, 1]), p.columns.to_numpy(), None, None, y.index)
    for a in (p, oof):
        result = tk.paired_comparison(y, a, p.iloc[:, ::-1], metric="log_loss", n_resamples=20)
        assert result.first == result.second == result.lower == result.upper == 0
        with pytest.raises(ValueError, match="indices"):
            tk.paired_comparison(y, a, p[::-1], metric="log_loss")
    with pytest.raises(ValueError, match="indices"):
        tk.paired_comparison(y, p, p, groups=y[::-1], metric="log_loss")
    with pytest.raises(ValueError, match="same classes"):
        tk.paired_comparison(y, p, p.assign(d=0), metric="accuracy")
    oof.fold_ids[0] = -1
    with pytest.raises(ValueError, match="cover"):
        tk.paired_comparison(y, oof, p, metric="accuracy")


def test_single_class_auc_is_never_counted_as_perfect():
    p = pd.DataFrame([[0.6, 0.4], [0.4, 0.6]])
    with pytest.raises(ValueError, match="both classes"):
        tk.paired_comparison([0, 0], p, p, metric="roc_auc")
    result = tk.paired_comparison([0, 1], p, p, metric="roc_auc", n_resamples=100)
    assert 0 < result.n_valid < 90
    assert result.first == 1 and result.difference == 0
    assert np.isnan(result.lower) and np.isnan(result.upper)


def test_grouped_auc_matches_tied_score_resampling():
    y = np.tile([0, 1], 5)
    p = np.array([0.3, 0.3, 0.4, 0.1, 0.1, 0.5, 0.3, 0.5, 0.2, 0.2])
    a = np.column_stack([1 - p, p])
    b = a[::-1]
    groups = np.arange(len(p)) // 2
    result = tk.paired_comparison(
        y, a, b, metric="roc_auc", classes=[0, 1], groups=groups, n_resamples=30
    )
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(30):
        rows = np.concatenate([np.where(groups == j)[0] for j in rng.integers(5, size=5)])
        diffs.append(roc_auc_score(y[rows], a[rows, 1]) - roc_auc_score(y[rows], b[rows, 1]))
    np.testing.assert_allclose([result.lower, result.upper], np.quantile(diffs, [0.025, 0.975]))


def test_extreme_regression_scales_do_not_overflow():
    result = tk.paired_comparison([0, 0], [1e300, 1e300], [0, 0], metric="rmse", n_resamples=5)
    assert result.lower == result.upper == 1e300


@pytest.mark.parametrize(
    "options",
    [
        dict(groups=[1, 1]), dict(groups=[1]), dict(groups=[1, None]),
        dict(confidence=0), dict(confidence=1), dict(confidence=np.nan),
        dict(n_resamples=1), dict(n_resamples=True), dict(n_resamples=2.0),
        dict(metric="accuracy"), dict(metric="unknown"),
    ],
)
def test_invalid_comparison_inputs(options):
    with pytest.raises(ValueError):
        tk.paired_comparison([1, 2], [0, 1], [0, 2], **{"metric": "mae", **options})


def test_comparison_rejects_bad_shapes_probabilities_and_tasks():
    p = pd.DataFrame([[0.6, 0.4], [0.4, 0.6]])
    for other in (p * 2, p * np.nan, p.to_numpy(), [1, 0], [0]):
        with pytest.raises(ValueError):
            tk.paired_comparison([0, 1], p, other, metric="log_loss")
    with pytest.raises(ValueError, match="Classification metrics"):
        tk.paired_comparison([0, 1], p, p, metric="mae")


@pytest.mark.parametrize("metric", ["mae", "rmse"])
def test_resamples_preserve_small_errors_when_extreme_row_is_absent(metric):
    result = tk.paired_comparison(
        [0, 0], [1e-100, 1e300], [0, 0], metric=metric, n_resamples=100
    )
    assert result.lower == 1e-100
    assert result.upper == 1e300


def test_comparison_rejects_ambiguous_duplicate_row_ids():
    y = pd.Series([1, 2, 3], index=[1, 1, 2])
    other = y.iloc[[1, 0, 2]]
    with pytest.raises(ValueError, match="unique"):
        tk.paired_comparison(y, y, other, metric="mae")


def test_grouped_oof_flags_split_entities():
    y = np.arange(6.0)
    oof = tk.OOFResult(y, np.array([0, 1, 0, 1, 0, 1]), None, None, None)
    with pytest.warns(UserWarning, match="multiple folds"):
        tk.paired_comparison(
            y, y, oof, groups=[1, 1, 2, 2, 3, 3], metric="mae", n_resamples=10
        )


def test_grouped_oof_with_intact_entities_does_not_warn():
    groups = np.repeat([1, 2, 3], 2)
    y = np.arange(6.0)
    oof = tk.OOFResult(y, groups, None, None, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = tk.paired_comparison(
            y, oof, oof, metric="rmse", groups=groups, n_resamples=5
        )
    assert result.n_units == 3 and result.lower == result.upper == 0


def test_percentiles_remain_ordered_for_opposite_extreme_scores():
    with np.errstate(over="raise"):
        result = tk.paired_comparison(
            [0, 0], [1.7e308, 0], [0, 1.7e308], metric="mae",
            n_resamples=2, random_state=10,
        )
    np.testing.assert_allclose([result.lower, result.upper], [-1.615e308, 1.615e308])


def test_tied_accuracy_is_antisymmetric_across_reversed_columns():
    y = [1, 1, 0]
    a = pd.DataFrame([[0.5, 0.5]] * 3, columns=[0, 1])
    b = pd.DataFrame([[1.0, 0.0]] * 3, columns=[1, 0])
    forward = tk.paired_comparison(y, a, b, metric="accuracy", n_resamples=50)
    reverse = tk.paired_comparison(y, b, a, metric="accuracy", n_resamples=50)
    assert forward.difference == pytest.approx(-1 / 3)
    assert reverse.difference == pytest.approx(-forward.difference)
    assert reverse.lower == pytest.approx(-forward.upper)
    assert reverse.upper == pytest.approx(-forward.lower)
    explicit = tk.paired_comparison(
        y, a, b, classes=[1, 0], metric="accuracy", n_resamples=50
    )
    assert explicit.difference == 0


@pytest.mark.parametrize("metric", ["accuracy", "log_loss", "roc_auc", "brier"])
def test_oof_and_raw_probabilities_can_be_compared_in_either_order(metric):
    y = np.arange(20) % 2
    p = np.column_stack([np.linspace(0, 1, 20), np.linspace(1, 0, 20)])
    oof = tk.OOFResult(p, y, np.array([0, 1]), None, None)
    for a, b in [(oof, p[:, ::-1]), (p[:, ::-1], oof), (oof, oof)]:
        result = tk.paired_comparison(
            y, a, b, classes=[1, 0], metric=metric, n_resamples=30
        )
        assert result.difference == result.lower == result.upper == 0
    for bad in [[0, 2], [0, 0], [0], [None, 0]]:
        with pytest.raises(ValueError):
            tk.paired_comparison(y, oof, oof, classes=bad, metric=metric, n_resamples=10)
    with pytest.raises(ValueError, match="classes"):
        tk.paired_comparison(y, oof, p, metric=metric, n_resamples=10)


def test_incomparable_class_names_require_an_order_only_for_ties():
    y = ["positive", 0, 0]
    a = pd.DataFrame([[0.6, 0.4]] * 3, columns=[0, "positive"])
    b = a.iloc[:, ::-1]
    r = tk.paired_comparison(y, a, b, metric="accuracy", n_resamples=10)
    assert r.difference == 0
    tied = pd.DataFrame([[0.5, 0.5]] * 3, columns=b.columns)
    with pytest.raises(ValueError, match="classes"):
        tk.paired_comparison(y, a, tied, metric="accuracy", n_resamples=10)
    explicit = tk.paired_comparison(
        y, a, tied, classes=[0, "positive"], metric="accuracy", n_resamples=10
    )
    assert explicit.difference == 0


def test_regression_oof_cannot_be_reinterpreted_as_probabilities():
    y = np.arange(6)
    out = tk.OOFResult(y, y % 2, None, None, None)
    with pytest.raises(ValueError, match="classes"):
        tk.paired_comparison(y, out, out, classes=[0, 1], metric="mae")

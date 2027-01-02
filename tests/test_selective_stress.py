"""Randomized, boundary and statistical checks for selective classification."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from tabkit.decisions import (
    SelectiveClassifier,
    risk_coverage_curve,
    selective_metrics,
)


class Rows:
    """A fitted-style classifier returning prescribed rows on positional or frame input."""

    def __init__(self, values, classes=None):
        self.values = np.asarray(values, dtype=float)
        self.classes_ = np.arange(self.values.shape[1]) if classes is None else np.asarray(classes)

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(self.values[: len(X)], columns=self.classes_, index=X.index)
        X = np.asarray(X)
        rows = X[:, 0].astype(int) if X.ndim == 2 and X.shape[1] == 1 else np.arange(len(X))
        return self.values[rows]


def _scores(p, method):
    if method == "confidence":
        return p.max(axis=1)
    part = np.partition(p, -2, axis=1)
    return part[:, -1] - part[:, -2]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("method", ["confidence", "margin"])
def test_curve_and_metrics_match_brute_force(seed, method):
    rng = np.random.default_rng(9000 + seed)
    rows, classes = int(rng.integers(5, 50)), int(rng.integers(2, 6))
    p = rng.dirichlet(np.ones(classes), size=rows)
    if seed % 3 == 0:
        p[:3] = 1.0 / classes
    actual = rng.integers(classes, size=rows)
    predicted = p.argmax(axis=1)
    scores = _scores(p, method)
    thresholds = np.r_[0.0, 1.0, rng.uniform(0, 1, size=7)]

    table = risk_coverage_curve(actual, predicted, scores, thresholds=thresholds)
    grid = np.unique(thresholds)
    assert table["threshold"].tolist() == grid.tolist()
    for i, cutoff in enumerate(grid):
        mask = scores >= cutoff
        accepted = int(mask.sum())
        errors = int(np.count_nonzero(actual[mask] != predicted[mask]))
        assert table.loc[i, "accepted"] == accepted
        assert table.loc[i, "errors"] == errors
        assert table.loc[i, "coverage"] == pytest.approx(accepted / rows)
        if accepted:
            assert table.loc[i, "risk"] == pytest.approx(errors / accepted)
        else:
            assert np.isnan(table.loc[i, "risk"])
        metrics = selective_metrics(actual, predicted, mask)
        assert metrics.accepted_count == accepted
        assert metrics.errors == errors
        assert metrics.coverage == pytest.approx(accepted / rows)
        assert metrics.risk == (errors / accepted if accepted else None)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("method", ["confidence", "margin"])
def test_calibration_chooses_lowest_bounding_threshold(seed, method):
    rng = np.random.default_rng(12000 + seed)
    rows, classes = 30, 3
    p = rng.dirichlet(np.ones(classes), size=rows)
    ids = rng.integers(classes, size=rows)
    grid = (0.0, 0.35, 0.5, 0.65, 0.8, 1.0)
    scores = _scores(p, method)
    errors = p.argmax(axis=1) != ids
    bounds = np.ones(len(grid))
    for i, cutoff in enumerate(grid):
        mask = scores >= cutoff
        accepted = int(mask.sum())
        bad = int(errors[mask].sum())
        if accepted > bad:
            bounds[i] = beta.isf(0.05 / len(grid), bad + 1, accepted - bad)
    max_error, delta = 0.45, 0.05
    eligible = np.flatnonzero(bounds <= max_error)
    rule = SelectiveClassifier(Rows(p), confidence=method)
    rule.calibrate(np.zeros((rows, 1)), ids, max_error=max_error, delta=delta, thresholds=grid)
    if len(eligible):
        expected = grid[eligible[0]]
        assert rule.threshold_ == pytest.approx(expected)
        assert rule.calibration_.error_upper_bound == pytest.approx(bounds[eligible[0]])
        assert rule.calibration_.n_accepted == int((scores >= expected).sum())
        assert rule.calibration_.n_errors == int(errors[scores >= expected].sum())
        pred = rule.predict(np.zeros((rows, 1)))
        np.testing.assert_array_equal(pred.accepted, scores >= expected)
        assert rule.calibration_.coverage == pytest.approx(pred.accepted.mean())
    else:
        assert rule.threshold_ is None
        assert rule.calibration_.error_upper_bound is None
        assert not rule.predict(np.zeros((rows, 1))).accepted.any()


def test_calibration_bound_always_respects_max_error_across_datasets():
    rng = np.random.default_rng(20270102)
    p = np.array([[0.6, 0.4], [0.4, 0.6]])
    grid = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8)
    max_error = 0.55
    for _ in range(60):
        cal_p = p[np.repeat([0, 1], 40)]
        ids = np.array([rng.choice(2, p=row) for row in cal_p])
        rule = SelectiveClassifier(Rows(cal_p))
        rule.calibrate(np.zeros((len(ids), 1)), ids, max_error=max_error, thresholds=grid)
        if rule.threshold_ is not None:
            assert rule.calibration_.error_upper_bound <= max_error
            scores = _scores(cal_p, "confidence")
            assert rule.threshold_ == min(
                t
                for t in grid
                if beta.isf(
                    0.05 / len(grid),
                    int((ids != cal_p.argmax(axis=1))[scores >= t].sum()) + 1,
                    int((scores >= t).sum())
                    - int((ids != cal_p.argmax(axis=1))[scores >= t].sum()),
                )
                <= max_error
            )


@pytest.mark.parametrize("method", ["confidence", "margin"])
def test_ties_single_row_and_extreme_thresholds(method):
    p = np.full((4, 3), 1 / 3)
    threshold = 0.0 if method == "margin" else 1 / 3
    rule = SelectiveClassifier(Rows(p), confidence=method, threshold=threshold)
    out = rule.predict(np.zeros((4, 1)))
    assert out.accepted.all()
    np.testing.assert_allclose(out.confidence, np.full(4, threshold))
    rule = SelectiveClassifier(Rows(p), confidence=method, threshold=1.0)
    assert not rule.predict(np.zeros((4, 1))).accepted.any()
    single = SelectiveClassifier(Rows(np.array([[0.9, 0.1]])), confidence=method, threshold=0.0)
    assert single.predict(np.zeros((1, 1))).accepted.tolist() == [True]


def test_probability_columns_and_refit_class_order_change():
    p = np.array([[0.8, 0.2], [0.4, 0.6], [0.7, 0.3], [0.1, 0.9]])
    labels = ["a", "b"]
    frame = pd.DataFrame(p[:, ::-1], columns=labels[::-1], index=list("wxyz"))
    rule = SelectiveClassifier(Rows(p, labels), threshold=0.6)
    out = rule.predict(frame)
    assert out.confidence.tolist() == pytest.approx([0.8, 0.6, 0.7, 0.9])
    assert out.accepted.tolist() == [True, True, True, True]
    pd.testing.assert_frame_equal(
        frame, pd.DataFrame(p[:, ::-1], columns=labels[::-1], index=list("wxyz"))
    )

    class Mutable:
        classes_ = np.array(["a", "b"])

        def predict_proba(self, X):
            return p

    model = Mutable()
    rule = SelectiveClassifier(model, threshold=0.6)
    assert rule.predict(np.zeros((4, 1))).accepted.sum() == 4
    model.classes_ = np.array(["b", "a"])
    with pytest.raises(ValueError, match="class order"):
        rule.predict(np.zeros((4, 1)))


def test_deepcopy_and_real_classifier_end_to_end():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 3))
    y = ((X[:, 0] + 0.5 * X[:, 1]) > 0).astype(int)
    fitted = LogisticRegression().fit(X[:80], y[:80])
    built = SelectiveClassifier(fitted, threshold=0.6)
    built.calibrate(X[80:], y[80:])
    copied = clone(built.classifier)
    assert copied is not built.classifier
    out = built.predict(X[80:])
    assert len(out.accepted) == 40
    assert set(out.labels) <= {0, 1}
    assert built.calibration_.n_samples == 40

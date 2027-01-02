"""Selective classification, finite-sample calibration and risk-coverage tables."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from tabkit.decisions import (
    SelectiveCalibration,
    SelectiveClassifier,
    SelectiveMetrics,
    SelectivePrediction,
    risk_coverage_curve,
    selective_metrics,
)


class Rows:
    """A fitted-style classifier returning prescribed rows on positional or frame input."""

    def __init__(self, values, classes=None):
        self.values = np.asarray(values, dtype=float)
        self.classes_ = np.arange(self.values.shape[1]) if classes is None else np.asarray(classes)
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(self.values[: len(X)], columns=self.classes_, index=X.index)
        X = np.asarray(X)
        rows = X[:, 0].astype(int) if X.ndim == 2 and X.shape[1] == 1 else np.arange(len(X))
        return self.values[rows]


def test_manual_threshold_confidence_margin_ties_and_boundaries():
    p = np.array([[0.7, 0.3], [0.55, 0.45], [0.2, 0.8], [0.5, 0.5]])
    model = Rows(p, [0, 1])
    rule = SelectiveClassifier(model, confidence="confidence", threshold=0.55)
    out = rule.predict(np.zeros((4, 2)))
    assert isinstance(out, SelectivePrediction)
    np.testing.assert_array_equal(out.labels, [0, 0, 1, 0])
    np.testing.assert_allclose(out.confidence, [0.7, 0.55, 0.8, 0.5])
    np.testing.assert_array_equal(out.accepted, [True, True, True, False])
    np.testing.assert_allclose(rule.predict_proba(np.zeros((4, 2))), p)

    margin = SelectiveClassifier(model, confidence="margin", threshold=0.6)
    out = margin.predict(np.zeros((4, 2)))
    np.testing.assert_allclose(out.confidence, [0.4, 0.1, 0.6, 0.0])
    np.testing.assert_array_equal(out.accepted, [False, False, True, False])
    np.testing.assert_array_equal(out.labels, [0, 0, 1, 0])
    assert model.calls == 3

    for cutoff, expected in ((0.0, [True] * 4), (1.0, [False] * 4)):
        result = SelectiveClassifier(model, threshold=cutoff).predict(np.zeros((4, 2)))
        np.testing.assert_array_equal(result.accepted, expected)

    exact = SelectiveClassifier(Rows([[0.6, 0.4]], [0, 4]), threshold=0.6).predict(
        np.zeros((1, 2))
    )
    assert exact.accepted.tolist() == [True]


def test_probability_columns_align_without_renormalizing_or_mutation():
    X = pd.DataFrame({"x": [1, 2]}, index=[8, 5])
    model = Rows([[0.2, 0.8], [0.7, 0.3]], classes=["negative", "positive"])
    model.values = pd.DataFrame(
        [[0.8, 0.2], [0.3, 0.7]], columns=["positive", "negative"], index=X.index
    )
    saved = model.values.copy()
    rule = SelectiveClassifier(model, threshold=0.6)
    out = rule.predict(X)
    np.testing.assert_array_equal(out.labels, ["positive", "negative"])
    np.testing.assert_allclose(out.confidence, [0.8, 0.7])
    np.testing.assert_array_equal(out.accepted, [True, True])
    np.testing.assert_allclose(
        rule.predict_proba(X), [[0.2, 0.8], [0.7, 0.3]]
    )
    pd.testing.assert_frame_equal(model.values, saved)


def calibration_rows():
    # 20 confident and correct rows at 0.9, plus 20 rows at 0.6 with 10 errors.
    high = np.tile([0.9, 0.1], (20, 1))
    low = np.tile([0.6, 0.4], (20, 1))
    values = np.vstack([high, low])
    labels = np.r_[np.zeros(20, dtype=int), np.zeros(10, dtype=int), np.ones(10, dtype=int)]
    return values, labels


def test_calibration_selects_lowest_threshold_with_exact_bound():
    values, labels = calibration_rows()
    model = Rows(values, [0, 1])
    rule = SelectiveClassifier(model, confidence="confidence")
    with pytest.raises(NotFittedError, match="Calibrate"):
        rule.predict(np.zeros((40, 1)))
    grid = [0.85, 0.5, 0.7]  # Unsorted input must still choose the lowest qualifying.
    assert rule.calibrate(np.arange(40)[:, None], labels, max_error=0.2, delta=0.05, thresholds=grid) is rule
    bound = beta.isf(0.05 / 3, 1, 20)
    assert bound <= 0.2
    assert rule.threshold_ == 0.7
    cal = rule.calibration_
    assert cal.threshold == 0.7
    assert cal.n_samples == 40
    assert cal.n_accepted == 20
    assert cal.n_errors == 0
    assert cal.error_upper_bound == pytest.approx(bound)
    assert rule.calibration_.coverage == 0.5
    out = rule.predict(np.array([[0], [20], [39]]))
    np.testing.assert_array_equal(out.accepted, [True, False, False])
    assert model.calls == 2  # one calibration prediction and one test prediction


def test_calibration_abstains_on_every_row_when_no_threshold_qualifies():
    values, labels = calibration_rows()
    rule = SelectiveClassifier(Rows(values, [0, 1])).calibrate(
        np.arange(40)[:, None], labels, max_error=0.001, delta=0.05,
        thresholds=[0.5, 0.7],
    )
    assert rule.threshold_ is None
    assert rule.calibration_ == SelectiveCalibration(None, 40, 0, 0, None)
    assert rule.calibration_.coverage == 0
    out = rule.predict(np.array([[0], [20]]))
    assert out.accepted.tolist() == [False, False]

    empty = SelectiveClassifier(Rows(values, [0, 1])).calibrate(
        np.arange(40)[:, None], labels, thresholds=[1.0]
    )
    assert empty.threshold_ is None
    assert empty.predict(np.array([[0], [20]])).accepted.tolist() == [False, False]


def test_failed_calibration_preserves_previous_rule_atomically():
    values, labels = calibration_rows()
    rule = SelectiveClassifier(Rows(values, [0, 1])).calibrate(
        np.arange(40)[:, None], labels, max_error=0.2, delta=0.05, thresholds=[0.5, 0.7, 0.85]
    )
    saved = rule.calibration_
    assert rule.threshold_ == 0.7
    with pytest.raises(ValueError, match="Validation"):
        rule.calibrate(np.arange(40)[:, None], np.zeros(40, dtype=int))
    assert rule.threshold_ == 0.7 and rule.calibration_ == saved
    with pytest.raises(ValueError, match="thresholds"):
        rule.calibrate(np.arange(40)[:, None], labels, thresholds=[2.0])
    assert rule.threshold_ == 0.7 and rule.calibration_ == saved
    assert rule.predict(np.array([[0], [20]])).accepted.tolist() == [True, False]


def test_margin_calibration_uses_margin_scores():
    # The highest-confidence row has a smaller margin than the second row.
    values = np.array([[0.45, 0.45, 0.10], [0.60, 0.20, 0.20], [0.34, 0.33, 0.33]])
    labels = np.array([0, 1, 2])
    rule = SelectiveClassifier(Rows(values, [0, 1, 2]), confidence="margin").calibrate(
        np.arange(3)[:, None], labels, max_error=1 - 1e-6, delta=0.5,
        thresholds=[0.0, 0.3],
    )
    assert rule.threshold_ == 0.0
    out = rule.predict(np.arange(3)[:, None])
    np.testing.assert_allclose(out.confidence, [0.0, 0.4, 0.01])
    assert out.accepted.tolist() == [True, True, True]


def test_sklearn_classifier_calibration_and_calibration_row_counts():
    X, y = make_classification(
        n_samples=800, n_informative=4, n_redundant=0, weights=[0.7, 0.3], random_state=8
    )
    X_fit, X_rest, y_fit, y_rest = train_test_split(X, y, stratify=y, random_state=8)
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, stratify=y_rest, random_state=8
    )
    model = LogisticRegression(max_iter=500).fit(X_fit, y_fit)
    rule = SelectiveClassifier(model, confidence="confidence", threshold=0.99)
    rule.calibrate(X_cal, y_cal, max_error=0.2, delta=0.1)
    assert isinstance(rule.calibration_, SelectiveCalibration)
    if rule.threshold_ is None:
        assert rule.calibration_.n_accepted == 0
        out = rule.predict(X_test)
        assert not out.accepted.any()
    else:
        cal_out = rule.predict(X_cal)
        assert cal_out.accepted.sum() == rule.calibration_.n_accepted
        errors = (cal_out.labels[cal_out.accepted] != y_cal[cal_out.accepted]).sum()
        assert errors == rule.calibration_.n_errors
        assert rule.calibration_.error_upper_bound <= 0.2
    out = rule.predict(X_test)
    assert out.accepted.shape == out.labels.shape == out.confidence.shape == (len(X_test),)
    assert np.all(out.confidence >= 0) and np.all(out.confidence <= 1)


@pytest.mark.parametrize(
    "y,pred,confidence,thresholds,expected",
    [
        (
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            [0.9, 0.8, 0.7, 0.4],
            [0.5, 0.85],
            dict(threshold=[0.5, 0.85], accepted=[3, 1], coverage=[0.75, 0.25], errors=[1, 0], risk=[1 / 3, 0.0]),
        ),
        (
            [0, 1],
            [0, 0],
            [0.2, 0.2],
            [0.9],
            dict(threshold=[0.9], accepted=[0], coverage=[0.0], errors=[0], risk=[np.nan]),
        ),
    ],
)
def test_risk_coverage_curve_definition(y, pred, confidence, thresholds, expected):
    table = risk_coverage_curve(y, pred, confidence, thresholds=thresholds)
    assert table.columns.tolist() == [
        "threshold", "accepted", "coverage", "errors", "risk"
    ]
    for key, values in expected.items():
        np.testing.assert_allclose(table[key].to_numpy(dtype=float), values, equal_nan=True)
    default = risk_coverage_curve(y, pred, confidence)
    assert len(default) == 21
    np.testing.assert_allclose(default.threshold, np.linspace(0, 1, 21))


def test_risk_coverage_curve_deduplicates_unsorted_thresholds_and_keeps_inputs():
    y = pd.Series([0, 1], index=[5, 4])
    pred = pd.Series([0, 0], index=[5, 4])
    confidence = pd.Series([0.5, 0.8], index=[5, 4])
    saved = (y.copy(), pred.copy(), confidence.copy())
    table = risk_coverage_curve(y, pred, confidence, thresholds=[0.8, 0.5, 0.8])
    np.testing.assert_allclose(table.threshold, [0.5, 0.8])
    np.testing.assert_allclose(table.accepted, [2, 1])
    np.testing.assert_allclose(table.risk, [0.5, 1.0])
    pd.testing.assert_series_equal(y, saved[0])
    pd.testing.assert_series_equal(pred, saved[1])
    pd.testing.assert_series_equal(confidence, saved[2])
    with pytest.raises(ValueError, match="indices"):
        risk_coverage_curve(y, pred.iloc[::-1], confidence)
    with pytest.raises(ValueError, match="indices"):
        risk_coverage_curve(y, pred, confidence.iloc[::-1])


def test_selective_metrics_mask_definition_and_validation():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 0])
    mask = np.array([True, False, True, False])
    result = selective_metrics(y, pred, mask)
    assert result == SelectiveMetrics(4, 2, 0.5, 0, 0.0)
    none = selective_metrics(y, pred, np.zeros(4, dtype=bool))
    assert none == SelectiveMetrics(4, 0, 0.0, 0, None)
    with pytest.raises(ValueError, match="Boolean"):
        selective_metrics(y, pred, mask.astype(int))
    with pytest.raises(ValueError, match="Boolean"):
        selective_metrics(y, pred, [True, False])
    with pytest.raises(ValueError, match="Boolean"):
        selective_metrics(y, pred, np.ma.array(mask, mask=[True, False, False, False]))
    with pytest.raises(ValueError, match="Boolean"):
        selective_metrics(y, pred, np.array([[True, False]] * 4))
    with pytest.raises(ValueError, match="one prediction"):
        selective_metrics(y, pred[:2], mask)
    with pytest.raises(ValueError, match="non-missing"):
        selective_metrics([0, None, 1, 1], pred, mask)
    with pytest.raises(ValueError, match="indices"):
        selective_metrics(pd.Series(y, index=[0, 1, 2, 3]),
                          pd.Series(pred, index=[1, 0, 2, 3]), mask)


@pytest.mark.parametrize(
    "confidence", [[0.1, 1.1], [0.1, np.nan], [0.1, np.inf], [0.1, True], [[0.1], [0.2]], [0.1], ["a", "b"], [0.1, False]]
)
def test_invalid_curve_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        risk_coverage_curve([0, 1], [0, 1], confidence)


@pytest.mark.parametrize(
    "thresholds",
    [[], 0.5, [np.nan], [np.inf], [-0.1], [1.1], [True], [0.5, True], ["0.5"], [None], [[0.1, 0.2]]],
)
def test_invalid_threshold_grid(thresholds):
    with pytest.raises(ValueError, match="thresholds"):
        risk_coverage_curve([0, 1], [0, 1], [0.2, 0.8], thresholds=thresholds)
    model = Rows([[0.9, 0.1], [0.2, 0.8]], [0, 1])
    with pytest.raises(ValueError, match="thresholds"):
        SelectiveClassifier(model).calibrate(
            np.arange(2)[:, None], [0, 1], thresholds=thresholds
        )


@pytest.mark.parametrize(
    "options",
    [
        {"max_error": 0}, {"max_error": 1}, {"max_error": -0.1},
        {"max_error": np.nan}, {"max_error": True}, {"max_error": "0.1"},
        {"delta": 0}, {"delta": 1}, {"delta": np.inf}, {"delta": False},
    ],
)
def test_invalid_calibration_levels(options):
    model = Rows([[0.9, 0.1], [0.2, 0.8]], [0, 1])
    with pytest.raises(ValueError, match="max_error|delta"):
        SelectiveClassifier(model).calibrate(np.arange(2)[:, None], [0, 1], **options)
    assert model.calls == 0


def test_constructor_and_target_validation():
    values = [[0.9, 0.1], [0.2, 0.8]]
    for method in ("entropy", None, 1):
        with pytest.raises(ValueError, match="confidence"):
            SelectiveClassifier(Rows(values, [0, 1]), confidence=method)
    for threshold in (-0.1, 1.1, np.nan, np.inf, True, "0.2", np.bool_(True)):
        with pytest.raises(ValueError, match="threshold"):
            SelectiveClassifier(Rows(values, [0, 1]), threshold=threshold)
    model = Rows([[1.0]], [0])
    with pytest.raises(ValueError, match="at least two classes"):
        SelectiveClassifier(model)
    with pytest.raises(ValueError, match="Validation"):
        SelectiveClassifier(Rows(values, [0, 1])).calibrate(np.arange(2)[:, None], [0])
    with pytest.raises(ValueError, match="Validation"):
        SelectiveClassifier(Rows(values, [0, 1])).calibrate(np.arange(2)[:, None], [0, 2])
    bad = Rows([[0.6, 0.3], [0.2, 0.8]], [0, 1])
    with pytest.raises(ValueError, match="Probabilities"):
        SelectiveClassifier(bad, threshold=0.5).predict(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="distinct"):
        SelectiveClassifier(Rows(values, [0, 0]))
    with pytest.raises(ValueError, match="class order|Class order"):
        model = Rows(values, [0, 1])
        rule = SelectiveClassifier(model, threshold=0.5)
        model.classes_ = model.classes_[::-1]
        rule.predict(np.zeros((2, 3)))
    rule = SelectiveClassifier(Rows(values, [0, 1]))
    rule.classes_ = rule.classes_[::-1]
    with pytest.raises(ValueError, match="Class order"):
        rule.predict_proba(np.zeros((2, 3)))

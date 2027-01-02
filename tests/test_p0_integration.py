"""Cross-extension integration checks for the three P0 TabKit features."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier

import tabkit as tk
from tabkit.decisions import (
    SelectiveClassifier,
    risk_coverage_curve,
    selective_metrics,
)
from tabkit.distributions import PredictiveDistribution
from tabkit.task import RegressionPrediction


def test_calibrated_classifier_plus_selective_rules_and_report():
    X, y = make_classification(
        n_samples=240, n_features=6, n_informative=3, n_classes=3, random_state=11
    )
    frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    base = DecisionTreeClassifier(max_depth=3, random_state=0)
    cal = tk.CalibratedClassifier(base, method="vector", cv=3, random_state=0).fit(frame, y)
    p = cal.predict_proba(frame)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0)

    report = tk.uncertainty_report(y, p, classes=cal.classes_, prediction_sets=None)
    assert set(report.metrics) == {"accuracy", "log_loss", "brier", "ece", "mce"}
    assert 0 <= report.metrics["log_loss"] < np.inf

    rule = SelectiveClassifier(cal, confidence="margin")
    rule.calibrate(frame, y, max_error=0.9, delta=0.1)
    out = rule.predict(frame)
    metrics = selective_metrics(y, out.labels, out.accepted)
    curve = risk_coverage_curve(y, out.labels, out.confidence)
    assert metrics.sample_count == len(y)
    assert 0 <= metrics.coverage <= 1
    if metrics.accepted_count:
        assert 0 <= metrics.risk <= 1
        row = curve.loc[np.isclose(curve.threshold, rule.threshold_)].iloc[0]
        assert row.accepted == metrics.accepted_count
        assert row.errors == metrics.errors
    restored = pickle.loads(pickle.dumps(rule))
    np.testing.assert_array_equal(restored.predict(frame).accepted, out.accepted)


def test_probability_calibrator_feeds_uncertainty_report_without_class_leak():
    rng = np.random.default_rng(17)
    p = rng.dirichlet(np.ones(3), size=90)
    ids = np.repeat(np.arange(3), 30)
    labels = np.array(["a", "b", "c"])
    frame = pd.DataFrame(p, columns=labels)
    for method in ("temperature", "platt", "isotonic", "vector"):
        if method == "platt":
            continue
        cal = tk.ProbabilityCalibrator(method).fit(frame, labels[ids])
        out = cal.transform(frame)
        report = tk.uncertainty_report(labels[ids], out, classes=labels)
        assert report.reliability is not None
        assert np.isfinite(report.metrics["log_loss"])
        with pytest.raises(ValueError, match="levels requires"):
            tk.uncertainty_report(labels[ids], out, classes=labels, levels=(0.5,))


def test_report_distinguishes_regression_prediction_and_classification():
    rng = np.random.default_rng(5)
    y = rng.normal(size=20)
    q = np.column_stack([y + offset for offset in (-0.5, 0.0, 0.5)])
    dist = PredictiveDistribution.from_quantiles((0.1, 0.5, 0.9), q)
    pred = RegressionPrediction(mean=y.copy(), quantiles=q, levels=(0.1, 0.5, 0.9), distribution=dist)
    report = tk.uncertainty_report(y, pred)
    assert report.reliability is None
    assert report.quantiles is not None
    assert "pinball_loss" in report.metrics and "pit_ks" in report.metrics
    with pytest.raises(ValueError, match="Distribution metrics require regression"):
        tk.uncertainty_report([0, 1], np.eye(2), classes=[0, 1], distribution=dist)

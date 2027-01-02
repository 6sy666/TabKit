"""Randomized and adversarial checks for probability calibration."""

import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

import tabkit as tk


def _random_probs(rng, rows, classes, kind):
    if kind == "uniform":
        raw = np.ones((rows, classes))
    elif kind == "sharp":
        raw = np.full((rows, classes), 0.01 / (classes - 1))
        raw[np.arange(rows), rng.integers(classes, size=rows)] = 0.99
    elif kind == "extreme":
        raw = np.full((rows, classes), np.finfo(float).tiny)
        raw[np.arange(rows), rng.integers(classes, size=rows)] = 1.0
    else:
        raw = rng.dirichlet(np.ones(classes), size=rows)
    return raw / raw.sum(axis=1, keepdims=True)


def _log_loss(probabilities, ids):
    return -np.log(np.maximum(probabilities[np.arange(len(ids)), ids], 1e-300)).mean()


def _covering_ids(rng, rows, classes):
    ids = rng.integers(classes, size=rows)
    ids[:classes] = np.arange(classes)
    return rng.permutation(ids)


@pytest.mark.parametrize(
    "method,classes",
    [
        (m, c)
        for m in ("temperature", "isotonic", "vector")
        for c in (2, 3, 5)
    ]
    + [("platt", 2)],
)
@pytest.mark.parametrize("kind", ["dirichlet", "uniform", "sharp", "extreme"])
def test_calibration_invariants_on_random_inputs(method, classes, kind):
    rng = np.random.default_rng(1000 + classes * 17 + len(kind))
    p = _random_probs(rng, 60, classes, kind)
    ids = _covering_ids(rng, len(p), classes)
    labels = np.array([f"c{i}" for i in range(classes)])
    before = p.copy()
    frame = pd.DataFrame(p, columns=labels)
    shuffled = frame[labels[::-1]]
    frame_before = frame.copy()
    cal = tk.ProbabilityCalibrator(method).fit(shuffled, labels[ids], classes=labels)
    out = cal.transform(frame)
    assert np.isfinite(out).all()
    assert (out >= 0).all() and (out <= 1).all()
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-12)
    assert np.array_equal(p, before)
    pd.testing.assert_frame_equal(frame, frame_before)
    np.testing.assert_allclose(cal.transform(shuffled), out, atol=1e-12)
    np.testing.assert_allclose(cal.transform(p), out, atol=1e-12)
    restored = pickle.loads(pickle.dumps(cal))
    np.testing.assert_allclose(restored.transform(frame), out, atol=0.0)


@pytest.mark.parametrize(
    "method,classes",
    [("temperature", 2), ("temperature", 4), ("vector", 2), ("vector", 4), ("platt", 2)],
)
@pytest.mark.parametrize("kind", ["dirichlet", "uniform", "sharp"])
def test_parametric_methods_never_worsen_calibration_loss(method, classes, kind):
    rng = np.random.default_rng(700 + classes * 11 + len(kind))
    p = _random_probs(rng, 120, classes, kind)
    # Draw labels from a mixture of the model and a sharpened/shifted target.
    target = softmax(np.log(np.maximum(p, 1e-12)) * rng.uniform(0.2, 3.0), axis=1)
    ids = np.array([rng.choice(classes, p=row) for row in target])
    ids[:classes] = np.arange(classes)
    cal = tk.ProbabilityCalibrator(method).fit(p, ids)
    out = cal.transform(p)
    assert _log_loss(out, ids) <= _log_loss(p, ids) + 1e-8
    if method == "vector":
        assert (cal.weights_ >= 0.05).all() and (cal.weights_ <= 20.0).all()
        assert cal.biases_[0] == 0.0
        assert (np.abs(cal.biases_) <= 30.0).all()


@pytest.mark.parametrize("method", ["temperature", "platt", "isotonic", "vector"])
def test_single_row_and_constant_probabilities(method):
    for p, y in (
        (np.tile([0.4, 0.6], (5, 1)), [0, 1, 0, 1, 1]),
        (np.tile([1.0, 0.0], (3, 1)), [0, 1, 0]),
        (np.tile([0.5, 0.5], (2, 1)), [0, 1]),
    ):
        cal = tk.ProbabilityCalibrator(method).fit(p, y, classes=[0, 1])
        out = cal.transform(p)
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-12)
        assert (out >= 0).all() and (out <= 1).all()
        np.testing.assert_allclose(cal.transform(p[:1]), out[:1], atol=1e-12)
    with pytest.raises(ValueError, match="at least two"):
        tk.ProbabilityCalibrator(method).fit(np.array([[0.7, 0.3]]), [0])


@pytest.mark.parametrize("method", ["temperature", "platt", "isotonic", "vector"])
def test_invalid_inputs_never_leave_fitted_state(method):
    p = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.1, 0.9]])
    y = [0, 1, 0, 1]
    cal = tk.ProbabilityCalibrator(method).fit(p, y)
    bad_inputs = [
        (np.array([[np.nan, 1.0]]), [0]),
        (np.array([[0.5, 0.5]]), [0, 1]),
        (np.array([[0.5, 0.5, 0.0]]), [0]),
        (np.array([[0.6, 0.6]]), [0]),
        (np.array([[-0.1, 1.1]]), [0]),
        (np.array([[0.5, 0.5]]), [2]),
        (np.ma.masked_array([[0.5, 0.5]], mask=[[False, True]]), [0]),
    ]
    for bad_p, bad_y in bad_inputs:
        with pytest.raises(ValueError):
            cal.fit(bad_p, bad_y)
        with pytest.raises(NotFittedError):
            cal.transform(p)
    with pytest.raises(ValueError):
        cal.fit(p, y, classes=[0, 1, 2])
    with pytest.raises(NotFittedError):
        cal.transform(p)
    with pytest.raises(ValueError, match="method"):
        tk.ProbabilityCalibrator("unknown").fit(p, y)


@pytest.mark.parametrize("method", ["temperature", "platt", "vector"])
def test_solver_rejects_nonfinite_gradient_and_objective(monkeypatch, method):
    p = np.array([[0.8, 0.2], [0.2, 0.8], [0.7, 0.3], [0.3, 0.7]])
    y = [0, 1, 0, 1]
    bad_results = [
        SimpleNamespace(success=True, message="ok", x=np.array([np.nan]), fun=0.5),
        SimpleNamespace(success=True, message="ok", x=np.array([1.0]), fun=np.inf),
    ]
    if method == "platt":
        bad_results.append(
            SimpleNamespace(success=True, message="ok", x=np.array([1.0, 1.0]), fun=0.5)
        )
    if method == "vector":
        bad_results.append(
            SimpleNamespace(success=True, message="ok", x=np.array([1.0, 1.0, 1.0]), fun=0.5)
        )
    for result in bad_results:
        monkeypatch.setattr("tabkit.ensemble.calibration.minimize", lambda *a, _r=result, **k: _r)
        with pytest.raises(RuntimeError):
            tk.ProbabilityCalibrator(method).fit(p, y)


def test_sklearn_clone_and_calibrated_classifier_with_dataframe_index():
    X = pd.DataFrame(
        {"a": np.arange(40, dtype=float), "b": np.arange(40, dtype=float) % 5},
        index=np.arange(100, 140),
    )
    y = pd.Series((X["a"] > 20).astype(int), index=X.index)
    base = tk.ProbabilityCalibrator("vector")
    cloned = clone(base)
    assert cloned.get_params() == {"method": "vector"}
    clf = tk.CalibratedClassifier(DecisionTreeClassifier(max_depth=2), method="vector", cv=3)
    fitted = clone(clf).fit(X, y)
    prob = fitted.predict_proba(X)
    assert isinstance(prob, np.ndarray) and prob.shape == (40, 2)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0)
    assert set(fitted.predict(X)) <= {0, 1}
    assert fitted.calibrator_.__class__ is tk.ProbabilityCalibrator

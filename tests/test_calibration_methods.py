"""Isotonic and vector probability calibration on held-out predictions."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

import tabkit as tk


def exact_binary_counts():
    p = np.vstack([np.tile([0.75, 0.25], (100, 1)), np.tile([0.25, 0.75], (100, 1))])
    y = np.r_[np.zeros(75), np.ones(25), np.zeros(25), np.ones(75)].astype(int)
    return p, y


def exact_multiclass_counts():
    rows = [[0.2, 0.3, 0.5], [0.5, 0.2, 0.3], [0.3, 0.5, 0.2]]
    p = np.repeat(rows, 100, axis=0)
    labels = [[0] * 20 + [1] * 30 + [2] * 50,
              [0] * 50 + [1] * 20 + [2] * 30,
              [0] * 30 + [1] * 50 + [2] * 20]
    y = np.concatenate([np.array(x) for x in labels])
    return p, y


@pytest.mark.parametrize("method", ["temperature", "platt", "isotonic", "vector"])
def test_binary_identity_optimum_and_pickle(method):
    p, y = exact_binary_counts()
    data = pd.DataFrame(p, columns=[0, 1])
    before = data.copy()
    cal = tk.ProbabilityCalibrator(method).fit(data, y)
    fitted = pickle_roundtrip(cal)
    np.testing.assert_allclose(fitted.transform(data), p, atol=1e-5)
    assert log_loss(y, fitted.transform(data), labels=[0, 1]) <= log_loss(y, p, labels=[0, 1]) + 1e-10
    pd.testing.assert_frame_equal(data, before)
    if method == "vector":
        np.testing.assert_allclose(cal.weights_, 1.0, atol=1e-3)
        np.testing.assert_allclose(cal.biases_, 0.0, atol=1e-3)
    if method == "isotonic":
        assert len(cal.calibrators_) == 2
    np.testing.assert_array_equal(fitted.transform(data[[1, 0]]), fitted.transform(data))


def pickle_roundtrip(obj):
    import pickle

    return pickle.loads(pickle.dumps(obj))


@pytest.mark.parametrize("method", ["isotonic", "vector", "temperature"])
def test_multiclass_identity_and_class_alignment(method):
    p, y = exact_multiclass_counts()
    frame = pd.DataFrame(p, columns=[0, 1, 2])
    cal = tk.ProbabilityCalibrator(method).fit(frame, y)
    transformed = cal.transform(frame[[2, 0, 1]])
    expected = frame.to_numpy()
    np.testing.assert_allclose(transformed, expected, atol=1e-5)
    np.testing.assert_allclose(transformed.sum(axis=1), 1.0, atol=1e-12)
    if method == "vector":
        assert cal.weights_.shape == (3,)
        assert cal.biases_.shape == (3,)
        assert cal.biases_[0] == 0.0
    np.testing.assert_allclose(
        pickle_roundtrip(cal).transform(frame), transformed, atol=0.0
    )


def test_isotonic_learns_nonlinear_shift_and_handles_unseen_values():
    p = np.repeat([[0.5, 0.5]], 8, axis=0)
    # Add more uncertain and confident rows with a nonlinear miscalibration.
    p = np.vstack([p, [[0.8, 0.2]] * 5, [[0.2, 0.8]] * 5])
    y = np.array([0] * 8 + [0] * 4 + [1] + [0] + [1] * 4)
    cal = tk.ProbabilityCalibrator("isotonic").fit(p, y)
    unseen = np.array([[0.55, 0.45], [0.95, 0.05], [0.0, 1.0]])
    out = cal.transform(unseen)
    assert np.isfinite(out).all()
    assert (out >= 0).all() and (out <= 1).all()
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    # Per-class maps are monotone on the fitted range.
    grid = np.column_stack([np.linspace(0, 1, 11), 1 - np.linspace(0, 1, 11)])
    mapped = cal.transform(grid)
    assert np.all(np.diff(mapped[:, 0]) >= -1e-12)
    assert np.all(np.diff(mapped[:, 1]) <= 1e-12)


def test_isotonic_falls_back_to_input_when_all_class_scores_vanish():
    p = np.array([[0.6, 0.4], [0.2, 0.8]])
    cal = tk.ProbabilityCalibrator("isotonic").fit(p, [0, 1])

    class Zero:
        def predict(self, x):
            return np.zeros(len(x))

    cal.calibrators_ = (Zero(), Zero())
    out = cal.transform(p)
    np.testing.assert_allclose(out, p)


def test_vector_recovers_known_parameters_and_is_better_than_raw():
    rng = np.random.default_rng(12)
    n, k = 40000, 3
    logits = rng.normal(size=(n, k))
    logits -= logits.max(axis=1, keepdims=True)
    raw = np.exp(logits)
    raw /= raw.sum(axis=1, keepdims=True)
    weights = np.array([0.6, 1.4, 2.0])
    biases = np.array([0.0, 0.15, -0.2])
    target = np.exp(np.log(raw) * weights + biases)
    target /= target.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in target])
    cal = tk.ProbabilityCalibrator("vector").fit(raw, y)
    np.testing.assert_allclose(cal.weights_, weights, atol=0.06)
    np.testing.assert_allclose(cal.biases_, biases, atol=0.06)
    calibrated = cal.transform(raw)
    assert log_loss(y, calibrated, labels=range(k)) < log_loss(y, target, labels=range(k)) + 0.005
    assert log_loss(y, calibrated, labels=range(k)) < log_loss(y, raw, labels=range(k))


@pytest.mark.parametrize("method", ["isotonic", "vector"])
def test_calibrated_classifier_uses_oof_and_refits(method):
    X, y = load_iris(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=3)
    model = DecisionTreeClassifier(max_depth=3, random_state=0)
    clf = tk.CalibratedClassifier(model, method=method, cv=3).fit(X_tr, y_tr)
    direct = tk.oof_predict(model, X_tr, y_tr, cv=3, refit=True)
    expected = tk.ProbabilityCalibrator(method).fit(
        direct.predictions, y_tr, classes=direct.classes
    ).transform(direct.estimator.predict_proba(X_te))
    np.testing.assert_allclose(clf.predict_proba(X_te), expected, atol=1e-10)
    np.testing.assert_array_equal(
        clf.predict(X_te), clf.classes_[clf.predict_proba(X_te).argmax(axis=1)]
    )
    copy = pickle_roundtrip(clf)
    np.testing.assert_allclose(copy.predict_proba(X_te), expected, atol=0.0)


@pytest.mark.parametrize("method", ["isotonic", "vector"])
def test_input_validation_and_mutation_are_safe(method):
    p = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.1, 0.9]])
    y = [0, 1, 0, 1]
    saved = p.copy()
    cal = tk.ProbabilityCalibrator(method).fit(p, y, classes=[0, 1])
    assert np.array_equal(p, saved)
    out = cal.transform(p)
    assert np.array_equal(p, saved)
    assert np.isfinite(out).all()
    assert (out >= 0).all() and (out <= 1).all()
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    for bad in (
        [[0.5, 0.6]],
        [[np.nan, 1.0]],
        [[1.1, -0.1]],
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5, 0.5]],
        [[0.5], [0.5], [0.5], [0.5]],
    ):
        with pytest.raises(ValueError):
            cal.transform(bad)
    with pytest.raises(ValueError, match="column"):
        cal.transform(pd.DataFrame(p, columns=[0, 2]))
    with pytest.raises(ValueError, match="at least two"):
        tk.ProbabilityCalibrator(method).fit([[1.0]], [0], classes=[0])


@pytest.mark.parametrize("method", ["isotonic", "vector"])
def test_changed_class_order_and_failed_refit_clear_state(method):
    p, y = exact_binary_counts()
    cal = tk.ProbabilityCalibrator(method).fit(p, y)
    cal.classes_ = cal.classes_[::-1]
    with pytest.raises(ValueError, match="class order"):
        cal.transform(p)
    cal = tk.ProbabilityCalibrator(method).fit(p, y)
    with pytest.raises(ValueError):
        cal.fit(p, np.zeros(len(y)))
    with pytest.raises(NotFittedError):
        cal.transform(p)


def test_vector_rejects_false_solver_success(monkeypatch):
    p, y = exact_binary_counts()
    cal = tk.ProbabilityCalibrator("vector").fit(p, y)
    bad_results = [
        (SimpleNamespace(success=False, message="failed", x=np.ones(3), fun=1.0), "Calibration"),
        (SimpleNamespace(success=True, message="ok", x=np.array([0.0, 20.0, 50.0]), fun=1.0), "Calibration"),
        (SimpleNamespace(success=True, message="ok", x=np.array([1.0, 1.0]), fun=1.0), "Calibration"),
        (SimpleNamespace(success=True, message="ok", x=np.array([np.nan, 1.0, 1.0]), fun=1.0), "Calibration"),
        (SimpleNamespace(success=True, message="ok", x=np.ones(3), fun=0.5), "converge"),
    ]
    for result, message in bad_results:
        monkeypatch.setattr("tabkit.ensemble.calibration.minimize", lambda *a, _r=result, **k: _r)
        with pytest.raises(RuntimeError, match=message):
            cal.fit(p, y)
        with pytest.raises(NotFittedError):
            cal.transform(p)


def test_set_params_clears_fitted_state_for_new_methods():
    p, y = exact_binary_counts()
    cal = tk.ProbabilityCalibrator("vector").fit(p, y)
    cal.set_params(method="isotonic")
    with pytest.raises(NotFittedError):
        cal.transform(p)
    cal.fit(p, y)
    np.testing.assert_allclose(cal.transform(p), p, atol=1e-5)


def test_isotonic_small_sample_duplicate_probabilities_and_extremes():
    p = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    y = [0, 1, 0, 1]
    cal = tk.ProbabilityCalibrator("isotonic").fit(p, y)
    out = cal.transform(p)
    assert np.isfinite(out).all()
    assert (out >= 0).all() and (out <= 1).all()
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    extreme = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    assert np.isfinite(cal.transform(extreme)).all()
    vec = tk.ProbabilityCalibrator("vector").fit(p, y)
    assert np.isfinite(vec.transform(extreme)).all()
    np.testing.assert_allclose(vec.transform(extreme).sum(axis=1), 1.0)

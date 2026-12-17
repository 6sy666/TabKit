"""Held-out weighting contracts and independent checks of the simplex solution."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import NotFittedError
from tiny_models import Member

import tabkit as tk
from tabkit.ensemble import (
    EnsembleWeights,
    FittedClassifierEnsemble,
    FittedRegressorEnsemble,
    learn_ensemble_weights,
)


def regression(models, targets, **kwargs):
    return learn_ensemble_weights(
        models, np.zeros((len(targets), 1)), targets, task="regression", **kwargs
    )


@pytest.mark.parametrize(
    "count,strength", [(2, "auto"), (200, "auto"), (20, 0), (20, 0.01), (20, 2.0)]
)
def test_regression_matches_closed_form_and_reports_raw_losses(count, strength):
    # With points 0 and 2 and target 1.5, mean member MSE is 1.25.
    # The optimal weight on the first model solves a scalar quadratic.
    prior = np.array([3, 1])
    prior.setflags(write=False)
    models = [Member(np.full(count, v)) for v in [0, 2]]
    fit = regression(
        iter(models), np.full(count, 1.5), prior_weights=prior, regularization=strength
    )
    lam = 10 / count if strength == "auto" else strength
    a = (1.6 * 0.25 + lam * 0.75) / (1.6 + lam)
    assert isinstance(fit, EnsembleWeights)
    assert fit.metric == "mse" and fit.regularization == lam
    np.testing.assert_allclose(fit.weights, [a, 1 - a], atol=1e-7)
    np.testing.assert_allclose(fit.prior_weights, [0.75, 0.25])
    np.testing.assert_array_equal(prior, [3, 1])
    assert fit.uniform_loss == pytest.approx(0.25)
    assert fit.prior_loss == pytest.approx(1)
    assert fit.fitted_loss == pytest.approx((2 * a - 0.5) ** 2, abs=1e-8)
    assert [m.calls for m in models] == [1, 1]


def test_classes_and_pandas_outputs_are_aligned_once():
    X = pd.DataFrame({"a": [4, 3, 1, 2]}, index=[1, 1, 7, 2])
    y = pd.Series(["red", "red", "red", "blue"], index=X.index)
    a = Member(np.tile([0.9, 0.1], (4, 1)), ["red", "blue"])
    b = Member(
        pd.DataFrame({"red": [0.1] * 4, "blue": [0.9] * 4}, index=X.index),
        ["blue", "red"],
    )
    result = learn_ensemble_weights(
        [a, b], X, y, task="classification", regularization=0
    )
    # The optimal constant prediction assigns empirical mass 3/4 to red.
    np.testing.assert_allclose(result.weights, [0.8125, 0.1875], atol=1e-7)
    assert a.calls == b.calls == 1
    assert result.metric == "log_loss" and result.uniform_loss == pytest.approx(
        np.log(2)
    )
    assert result.fitted_loss == pytest.approx(
        -0.75 * np.log(0.75) - 0.25 * np.log(0.25)
    )
    model = FittedClassifierEnsemble([a, b], weights=result.weights)
    np.testing.assert_allclose(
        model.predict_proba(X), np.tile([0.75, 0.25], (4, 1)), atol=1e-7
    )


@pytest.mark.parametrize("strength", [0, 0.01, "auto"])
def test_multiclass_matches_scalar_optimization_with_zero_probabilities(strength):
    y = np.array([0, 1, 2, 2, 0, 1])
    a = np.eye(3)[[0, 1, 2, 2, 1, 2]]
    b = np.eye(3)[[2, 0, 1, 0, 0, 2]]
    models = [Member(a, [0, 1, 2]), Member(b[:, ::-1], [2, 1, 0])]
    result = learn_ensemble_weights(
        models,
        np.zeros((6, 1)),
        y,
        task="classification",
        regularization=strength,
        prior_weights=[0, 1],
    )
    lam = 10 / 6 if strength == "auto" else strength

    def objective(t):
        eps = np.finfo(float).eps
        p = t * np.maximum(a, eps) + (1 - t) * np.maximum(b, eps)
        return -np.log(p[np.arange(len(y)), y]).mean() + 2 * lam * t**2

    expected = minimize_scalar(
        objective, bounds=(0, 1), method="bounded", options={"xatol": 1e-12}
    )
    assert result.weights[0] == pytest.approx(expected.x, abs=1e-6)
    assert np.isfinite(result.fitted_loss)
    assert models[0].calls == models[1].calls == 1


def test_rare_class_with_opposing_one_hot_members():
    n = 1000
    models = [Member(np.tile(p, (n, 1)), ["no", "yes"]) for p in [[1, 0], [0, 1]]]
    fit = learn_ensemble_weights(
        models,
        np.arange(n),
        ["yes"] + ["no"] * (n - 1),
        task="classification",
        regularization=0,
    )
    np.testing.assert_allclose(fit.weights, [0.999, 0.001], atol=1e-7)


@pytest.mark.parametrize("scale", [1e-100, -1, 1e100])
def test_regression_is_invariant_to_target_units_and_model_order(scale):
    r = np.array([[1, 2, 4], [3, 1, 8], [4, 1, 0], [2, 5, -2]], float)
    y = np.array([2, 3, 4, 1])
    prior = np.array([6, 3, 1])
    a = regression([Member(col) for col in r.T], y, prior_weights=prior)
    b = regression(
        [Member(col * scale) for col in r.T[::-1]], y * scale, prior_weights=prior[::-1]
    )
    np.testing.assert_allclose(a.weights, b.weights[::-1], atol=1e-7)
    assert a.fitted_loss == pytest.approx(b.fitted_loss / scale**2)


def test_zero_prior_is_not_a_mask_but_zero_weight_skips_prediction():
    a, b = Member([0, 0]), Member([1, 1])
    fit = regression([a, b], [3, 4], prior_weights=[1, 0], regularization=0.01)
    np.testing.assert_array_equal(fit.weights, [0, 1])
    model = FittedRegressorEnsemble([a, b], weights=fit.weights)
    np.testing.assert_array_equal(model.predict([[1], [2]]), [1, 1])
    assert (a.calls, b.calls) == (1, 2)


def test_one_model_and_tied_predictions():
    assert regression([Member([2])], [1]).weights.tolist() == [1]
    models = [Member([1, 2]) for _ in range(3)]
    fit = regression(models, [1, 2], prior_weights=[1e308, 1e308, 0])
    np.testing.assert_array_equal(fit.weights, [0.5, 0.5, 0])
    assert fit.uniform_loss == fit.prior_loss == fit.fitted_loss == 0
    np.testing.assert_allclose(regression(models, [2, 3]).weights, [1 / 3] * 3)


@pytest.mark.parametrize("value", [-1, np.nan, True, "0.1"])
def test_invalid_strength_rejected_before_prediction(value):
    member = Member([1])
    with pytest.raises(ValueError, match="regularization"):
        regression([member], [1], regularization=value)
    assert member.calls == 0


def test_invalid_prior_rejected_before_prediction():
    member = Member([1])
    with pytest.raises(ValueError, match="positive"):
        regression([member, member], [1], prior_weights=[0, 0])
    assert not member.calls


@pytest.mark.parametrize("y", [[0, 1], [[1]], [np.nan]])
def test_invalid_regression_targets(y):
    with pytest.raises(ValueError):
        learn_ensemble_weights([Member([1])], [[1]], y, task="regression")


def test_invalid_task_and_unfitted_model():
    with pytest.raises(ValueError, match="task"):
        learn_ensemble_weights([], [], [], task="binary")
    with pytest.raises(NotFittedError):
        regression([DummyRegressor()], [1])


def test_unknown_classes_and_malformed_probabilities():
    a = Member([[0.2, 0.6]], ["a", "b"])
    b = Member([[0.2, 0.8]], ["a", "c"])
    with pytest.raises(ValueError, match="labels"):
        learn_ensemble_weights([a, b], [[1]], ["a"], task="classification")
    with pytest.raises(ValueError, match="labels"):
        learn_ensemble_weights([b], [[1]], ["d"], task="classification")
    assert not a.calls and not b.calls
    with pytest.raises(ValueError, match="Probabilities"):
        learn_ensemble_weights([a], [[1]], ["a"], task="classification")


def test_pandas_targets_and_predictions_must_match_validation_index():
    X = pd.DataFrame({"x": [1, 2]}, index=[3, 4])
    y = pd.Series([1, 2], index=[4, 3])
    member = Member(y)
    with pytest.raises(ValueError, match="index"):
        learn_ensemble_weights([member], X, y, task="regression")
    assert not member.calls
    with pytest.raises(ValueError, match="index"):
        learn_ensemble_weights([member], X, y.iloc[::-1], task="regression")


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_real_estimator_validation_and_full_refit(tiny_weights, task):
    x = np.random.default_rng(22).normal(size=64)
    X = pd.DataFrame({"a": x, "b": np.resize(["red", "blue"], 64)})
    y = np.where(x > 0, "yes", "no") if task == "classification" else x**2
    models = [
        tk.AutoModel.from_name(
            name, task=task, weights=tiny_weights, num_estimators=1, device="cpu", seed=seed
        ).fit(X[:32], y[:32])
        for seed, name in enumerate(("Kumo-Small", "TabFM", "Kumo-Small"))
    ]
    fit = learn_ensemble_weights(
        models, X.iloc[32:48, ::-1], y[32:48], task=task, prior_weights=[3, 1, 1], regularization=10
    )
    assert fit.weights.sum() == pytest.approx(1)
    assert (fit.weights > 0).all() and fit.fitted_loss <= fit.prior_loss + 1e-12
    for m in models:
        m.fit(X[:48], y[:48])
    query = X.iloc[48:, ::-1].copy()
    query.iloc[0] = ["unseen", np.nan]
    classification = task == "classification"
    cls = FittedClassifierEnsemble if classification else FittedRegressorEnsemble
    ensemble = cls(models, weights=fit.weights)

    def predict(model):
        return model.predict_proba(query) if classification else model.predict(query)

    predictions = [predict(model) for model in models]
    assert not np.allclose(*predictions[:2])
    expected = np.average(predictions, axis=0, weights=fit.weights)
    if classification:
        expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(predict(ensemble), expected)
    details = ensemble.predict_disagreement(query)
    np.testing.assert_allclose(details.weights, fit.weights)
    np.testing.assert_allclose(details.probabilities if classification else details.mean, expected)

    routed = ensemble.predict_adaptive(query, first_stage=2, fraction=0.25)
    assert routed.routed.sum() == 4
    partial = predict(cls(models[:2], weights=fit.weights[:2]))
    partial[routed.routed] = expected[routed.routed]
    actual = routed.probabilities if classification else routed.predictions
    np.testing.assert_allclose(actual, partial, rtol=1e-4, atol=1e-4)

    # Refitting even a deferred member invalidates all three prediction methods.
    models[-1].fit(X[:32], y[:32])
    with pytest.raises(NotFittedError, match="refit"):
        ensemble.predict_adaptive(query, first_stage=2, fraction=0)
    with pytest.raises(NotFittedError, match="refit"):
        predict(ensemble)
    with pytest.raises(NotFittedError, match="refit"):
        ensemble.predict_disagreement(query)


def test_equal_prior_default_and_adaptive_shrinkage():
    results = []
    for n in [10, 100, 1000]:
        fit = regression([Member(np.zeros(n)), Member(np.ones(n))], np.zeros(n))
        np.testing.assert_allclose(fit.prior_weights, [0.5, 0.5])
        results.append(fit.weights[0])
    assert 0.5 < results[0] < results[1] < results[2] < 1


def test_classification_missing_validation_class_and_zero_true_probability():
    a = Member(np.array([[1, 0, 0], [0, 1, 0]], float), ["x", "y", "z"])
    b = Member(np.array([[0, 1, 0], [0, 0, 1]], float), ["y", "x", "z"])
    result = learn_ensemble_weights(
        [a, b], [[1], [2]], ["x", "x"], task="classification", prior_weights=[2, 1]
    )
    assert np.isfinite(result.fitted_loss)
    np.testing.assert_allclose(result.weights, [2 / 3, 1 / 3])


def test_mixed_label_types_do_not_silently_coerce_to_strings():
    with pytest.raises(ValueError, match="labels"):
        learn_ensemble_weights(
            [Member([[0.8, 0.2], [0.2, 0.8]], ["1", "2"])],
            [[0], [1]],
            [1, "2"],
            task="classification",
        )


def test_extreme_regression_targets():
    result = regression([Member([1e154, 1e154])], [0, 0])
    assert result.fitted_loss == pytest.approx(1e308)
    with pytest.raises(ValueError, match="MSE"):
        regression([Member([1e155])], [0])
    with pytest.raises(ValueError, match="residuals"):
        regression([Member([1e308])], [-1e308])


@pytest.mark.parametrize(
    "success, weights",
    [
        (False, [0.5, 0.5]),
        (True, [np.nan, 0]),
        (True, [0.0, 0.0]),
        (True, [1.0]),
        (True, [-0.1, 1.1]),
        (True, [0.5, 0.5]),
    ],
)
def test_solver_failures_and_false_success_do_not_return_bad_weights(
    monkeypatch, success, weights
):
    from types import SimpleNamespace

    from tabkit.ensemble import weights as module

    result = SimpleNamespace(
        success=success, x=np.asarray(weights), message="solver status"
    )
    monkeypatch.setattr(module, "minimize", lambda *args, **kwargs: result)
    with pytest.raises(RuntimeError, match="optimization"):
        regression([Member([0]), Member([1])], [0], regularization=0)


@pytest.mark.parametrize("strength", [0, "auto"])
def test_reported_log_loss_uses_the_same_floor_as_optimization(strength):
    p = np.array([[6e-16, 0.0], [0.2, 0.8]])
    models = [Member(np.column_stack([col, 1 - col]), [0, 1]) for col in p.T]
    fit = learn_ensemble_weights(
        models, [[0], [1]], [0, 0], task="classification", regularization=strength
    )

    def loss(w):
        return -np.log(np.maximum(p, np.finfo(float).eps) @ w).mean()

    assert fit.uniform_loss == pytest.approx(loss([0.5, 0.5]))
    assert fit.prior_loss == pytest.approx(loss(fit.prior_weights))
    assert fit.fitted_loss == pytest.approx(loss(fit.weights))
    assert fit.fitted_loss <= fit.prior_loss


def test_rare_multiclass_solution_satisfies_optimality_condition():
    # Nine classes appear just once and each member predicts a single class.
    n, k = 20_000, 10
    labels = np.arange(k)
    y = np.zeros(n, dtype=int)
    y[-k:] = labels
    models = [Member(np.broadcast_to(row, (n, k)), labels) for row in np.eye(k)]
    fit = learn_ensemble_weights(
        models, np.arange(n), y, task="classification", regularization=0.01
    )
    # At an interior solution the derivatives must agree across classes.
    w = fit.weights
    assert np.all(w > 0)
    gradient = -np.bincount(y) / (n * w) + 0.02 * (w - 1 / k)
    assert np.ptp(gradient) < 1e-5
    assert all(m.calls == 1 for m in models)


def test_retry_uses_cached_predictions_after_premature_solver_success(monkeypatch):
    from types import SimpleNamespace

    from tabkit.ensemble import weights as module

    minimize = module.minimize
    calls = []

    def early_stop(fun, x, **kwargs):
        calls.append(x.copy())
        if len(calls) == 1:
            return SimpleNamespace(success=True, x=np.array([0.75, 0.25]))
        return minimize(fun, x, **kwargs)

    monkeypatch.setattr(module, "minimize", early_stop)
    models = [Member([0]), Member([1])]
    fit = regression(models, [0.4], regularization=0)
    np.testing.assert_allclose(calls, [[0.5, 0.5], [0.75, 0.25]])
    np.testing.assert_allclose(fit.weights, [0.6, 0.4])
    assert all(m.calls == 1 for m in models)

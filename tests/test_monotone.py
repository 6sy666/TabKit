"""Monotone wrappers on fixed training grids and independent queries."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import tabkit as tk


class Wavy(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.support_ = X.copy()
        return self

    def predict(self, X):
        x, y, z = np.asarray(X).T
        return x - y + z + 0.8 * np.sin(7 * x - 3 * y + z)


class Reverse(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)[::-1]
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-Wavy().predict(X)))
        return np.column_stack([p, 1 - p])


def table():
    return np.random.default_rng(8).uniform(-2, 2, (60, 3))


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("grid_size", [2, 7, 12])
def test_joint_constraints_hold_for_each_fixed_slice(classification, grid_size):
    X = table()
    if classification:
        wrapper, estimator = tk.MonotoneClassifier, Reverse()
        y = np.where(X[:, 0] > 0, "yes", "no")
    else:
        wrapper, estimator = tk.MonotoneRegressor, Wavy()
        y = X[:, 0]
    model = wrapper(estimator, [1, -1, 0], grid_size=grid_size, batch_size=2).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    assert not hasattr(estimator, "support_")
    for pos, sign in enumerate([1, -1]):
        query = np.repeat(X[:5], 101, axis=0)
        query[:, pos] = np.tile(np.linspace(-4, 4, 101), 5)
        before = query.copy()
        order = np.random.default_rng(17).permutation(len(query))
        if classification:
            p = model.predict_proba(query)
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_array_equal(model.classes_, ["no", "yes"])
            np.testing.assert_array_equal(model.predict(query), model.classes_[p.argmax(1)])
            scores = p[:, 1]
            replay = restored.predict_proba(query[order])[:, 1]
        else:
            scores = model.predict(query)
            replay = restored.predict(query[order])
        np.testing.assert_allclose(scores[order], replay)
        np.testing.assert_array_equal(query, before)
        delta = sign * np.diff(scores.reshape(5, -1))
        assert (delta >= 0).all() and (delta > 0).any()
        assert (delta[:, [0, -1]] == 0).all()


def test_linear_interpolation_and_constant_extrapolation():
    X = np.arange(9.)[:, None]
    model = tk.MonotoneRegressor(LinearRegression(), {0: 1}, grid_size=3)
    model.fit(X, 3 * X[:, 0] + 1)
    query = [[-5], [0], [1.5], [4], [7.5], [10]]
    np.testing.assert_allclose(model.predict(query), [1, 1, 5.5, 13, 23.5, 25])
    model.set_params(monotone_constraints=[-1])
    with pytest.raises(NotFittedError):
        model.predict(query)
    model.fit(X, 3 * X[:, 0] + 1)
    np.testing.assert_allclose(model.predict(query), 13)


def test_training_only_grid_and_schema():
    X = pd.DataFrame(table(), columns=list("abc"), index=[7] * 60)
    orig = X.copy()
    model = tk.MonotoneRegressor(Wavy(), {"a": 1, 1: -1}).fit(X, X.a)
    q = X.iloc[:4].copy()
    ref = model.predict(q)
    q.loc[100] = [2e4, -2e4, 8e4]
    np.testing.assert_allclose(ref, model.predict(q[list("cba")])[:4])
    pd.testing.assert_frame_equal(orig, X)
    for i, grid in model.grids_.items():
        np.testing.assert_allclose(grid[[0, -1]], [X.iloc[:, i].min(), X.iloc[:, i].max()])
    with pytest.raises(ValueError, match="column"):
        model.predict(q.rename(columns={"a": "x"}))
    with pytest.raises(ValueError, match="finite"):
        model.predict(q.assign(a=np.nan))
    with pytest.raises(ValueError, match="query"):
        model.predict(q.iloc[:0])


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_support_and_mixed_columns(tensor, task, tiny_weights):
    X = pd.DataFrame({"a": np.arange(20.), "cat": pd.Categorical(["a", "b"] * 10)})
    q = pd.DataFrame({"a": np.arange(8.), "cat": pd.Categorical(["new"] * 8)})
    if tensor:
        X = tk.TabTensor.from_pandas(X)
        q = tk.TabTensor.from_pandas(q)
    base = tk.AutoModel.from_name(
        "Kumo-Small", task=task, device="cpu", weights=tiny_weights, num_estimators=1
    )
    if task == "classification":
        model = tk.MonotoneClassifier(base, {"a": 1}).fit(X, np.arange(20) % 2)
        values = model.predict_proba(q)[:, 1]
    else:
        model = tk.MonotoneRegressor(base, {"a": 1}).fit(X, np.arange(20))
        values = model.predict(q)
    assert np.isfinite(values).all() and (np.diff(values) >= 0).all()


@pytest.mark.parametrize(
    "constraints",
    [{}, [0, 0, 0], [1], [1, -2, 0], [True, 0, 1], {"z": 1}, {3: 1},
     {"a": 1, 0: -1}, {0: 1.0}, {False: 1}, None],
)
def test_invalid_constraints(constraints):
    X = pd.DataFrame(table(), columns=list("abc"))
    with pytest.raises(ValueError):
        tk.MonotoneRegressor(Wavy(), constraints).fit(X, X.a)


def test_input_boundaries_and_failed_refit():
    X = pd.DataFrame(table(), columns=list("abc"))
    y = X.a.copy()
    model = tk.MonotoneRegressor(Wavy(), {"a": 1})
    model.fit(X, y)
    with pytest.raises(ValueError, match="index"):
        model.fit(X, y.iloc[::-1])
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(ValueError, match="query rows"):
        model.fit(tk.TabTensor.from_pandas(X, support_rows=50), y)
    with pytest.raises(ValueError, match="group"):
        model.fit(X, y, groups=[1, 2])
    with pytest.raises(ValueError, match="numeric"):
        model.fit(X, y, categorical_columns=["a"])
    with pytest.raises(ValueError, match="vary"):
        model.fit(X.assign(a=1), y)
    for bad in [np.inf, -np.inf, np.nan]:
        with pytest.raises(ValueError, match="finite"):
            model.fit(X.assign(a=bad), y)
    for kwargs in [dict(grid_size=1), dict(grid_size=True), dict(batch_size=0)]:
        with pytest.raises(ValueError):
            clone(model).set_params(**kwargs).fit(X, y)


def test_classifier_contract_and_oof():
    X = table()
    y = (X[:, 0] > 0).astype(int)
    model = tk.MonotoneClassifier(make_pipeline(StandardScaler(), LogisticRegression()), {0: 1})
    result = tk.oof_predict(model, X, y, cv=3)
    np.testing.assert_allclose(result.predictions.sum(1), 1)
    with pytest.raises(ValueError, match="binary"):
        model.fit(X, np.arange(len(X)) % 3)
    with pytest.raises(TypeError, match="predict_proba"):
        model.set_params(estimator=LinearSVC()).fit(X, y)
    with pytest.raises(TypeError, match="regressor"):
        tk.MonotoneRegressor(LogisticRegression(), [1, 0, 0]).fit(X, y)


def test_bad_query_types_and_extreme_range():
    X = pd.DataFrame(table(), columns=list("abc"))
    model = tk.MonotoneRegressor(Wavy(), {"a": 1}).fit(X, X.a)
    for value in [True, "invalid"]:
        with pytest.raises(ValueError, match="numeric"):
            model.predict(X.assign(a=value))
    X.loc[:1, "a"] = [-1e308, 1e308]
    with pytest.raises(ValueError, match="Rescale"):
        model.fit(X, X.b)


def test_multifeature_reference_preserves_additive_effects():
    X = table()
    y = 3 * X[:, 0] - 2 * X[:, 1] + 4 * X[:, 2]
    model = tk.MonotoneRegressor(LinearRegression(), [1, -1, 0])
    model.fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)
    for i in range(4):
        np.testing.assert_allclose(model.predict(X[i:i + 1]), y[i:i + 1])


def test_held_out_values_do_not_enter_reference_grid():
    X = table()
    y = X[:, 0].copy()
    train, test = np.arange(40), np.arange(40, 60)
    model = tk.MonotoneRegressor(Wavy(), {0: 1})
    expected = clone(model).fit(X[train], y[train]).predict(X[test[:1]])
    X[test[1:]] = 1e5
    y[test] = -1e6
    result = tk.oof_predict(model, X, y, cv=[(train, test)], allow_partial=True)
    np.testing.assert_allclose(result.predictions[test[:1]], expected)
    assert np.isnan(result.predictions[train]).all()

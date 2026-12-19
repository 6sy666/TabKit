"""Sampling and deletion effects on fixed training contexts."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import tabkit as tk


def test_quantile_context_keeps_bins_in_order_and_handles_ties():
    X = np.arange(100)[:, None]
    policy = tk.QuantileContext(20, seed=4, bins=5)
    rows = policy.fit(X, X.ravel(), task="regression").select()
    np.testing.assert_array_equal(np.bincount(rows // 20), [4] * 5)
    assert np.all(np.diff(rows) > 0)
    for y in [np.ones(100), np.repeat([1, 3, 4], [70, 25, 5])]:
        a = policy.fit(X, y, task="regression", seed=9).select()
        b = policy.fit(X, y, task="regression", seed=10).select()
        np.testing.assert_array_equal(a, b)
        assert len(np.unique(a)) == 20
    with pytest.raises(ValueError, match="regression"):
        policy.fit(X, X.ravel())


@pytest.mark.parametrize("policy", [tk.QuantileContext, tk.KMeansContext])
def test_sample_limits_and_noop(policy):
    for invalid in [0, -1, 0.5, True]:
        with pytest.raises(ValueError, match="size"):
            policy(invalid)
        with pytest.raises(ValueError, match="bins"):
            tk.QuantileContext(5, bins=invalid)
    with pytest.raises(ValueError, match="seed"):
        policy(2, seed=-1)
    X = np.zeros((9, 2))
    for k in (1, 4, 9, 12):
        ids = policy(k).fit(X, np.arange(9), task="regression").select()
        assert len(np.unique(ids)) == min(9, k)
        if k >= 9:
            np.testing.assert_array_equal(ids, np.arange(9))


def test_cluster_sampling_mixed_columns_and_class_coverage():
    X = pd.DataFrame(
        {
            "category": pd.Categorical(["a", "b", None] * 10),
            "flag": [True, False] * 15,
            "missing": pd.array([pd.NA] * 30, dtype="Float64"),
            "value": [1, 2, np.nan] * 10,
        },
        index=[0] * 30,
    )
    original = X.copy()
    y = np.array(["a"] * 20 + ["z"] * 9 + ["rare"])
    with pytest.raises(ValueError, match="all classes"):
        tk.KMeansContext(2).fit(X, y)
    for table in [X, X[["category"]], tk.TabTensor.from_pandas(X[["value"]])]:
        rows = tk.KMeansContext(11).fit(table, y, seed=3).select()
        assert len(rows) == 11 and np.all(np.diff(rows) > 0)
        assert set(y[rows]) == set(y)
        np.testing.assert_array_equal(rows, tk.KMeansContext(11, seed=3).fit(table, y).select())
    pd.testing.assert_frame_equal(X, original)


@pytest.mark.parametrize("kind", ["kmeans", "quantile"])
def test_context_configuration_replays_multiple_seeds(tiny_weights, kind):
    X = np.random.default_rng(7).normal(size=(40, 3))
    y = X[:, 0]
    policy = tk.KMeansContext if kind == "kmeans" else tk.QuantileContext
    model = tk.AutoModel.from_name(
        "Kumo-Small", task="regression", weights=tiny_weights, device="cpu",
        num_estimators=1, num_contexts=2, context_selector=dict(kind=kind, size=12, seed=8),
    ).fit(X, y)
    for seed, rows in enumerate(model.context_indices_, 8):
        np.testing.assert_array_equal(rows, policy(12, seed).fit(X, y, task="regression").select())
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(model.predict(X[:2]), restored.predict(X[:2]))


def test_influence_matches_manual_refit_on_an_intact_query_batch(tiny_classifier):
    X = pd.DataFrame(np.random.default_rng(7).normal(size=(20, 2)), columns=["a", "b"])
    y = np.array(["z", "a"] * 10)
    q = X.iloc[[5, 3, 5]]
    model = tiny_classifier.fit(X, y)
    before = model.predict_proba(q)[:, 1]
    report = tk.context_influence(model, X, y, q, positions=[4, 1])
    assert report.context_position.tolist() == [4] * 3 + [1] * 3
    assert report.query_position.tolist() == [0, 1, 2] * 2
    for pos in [4, 1]:
        table = report[report.context_position == pos]
        keep = np.arange(len(y)) != pos
        expected = clone(model).fit(X[keep], y[keep]).predict_proba(q)[:, 1]
        np.testing.assert_allclose(table.prediction, expected)
        np.testing.assert_allclose(table.change, expected.astype(float) - before)
    np.testing.assert_array_equal(model.predict_proba(q)[:, 1], before)


def test_influence_handles_missing_class_and_class_choice():
    X = np.arange(5)[:, None]
    y = ["red", "red", "blue", "blue", "green"]
    with pytest.raises(ValueError, match="class_label"):
        tk.context_influence(DummyClassifier(), X, y, X[:1])
    report = tk.context_influence(DummyClassifier(), X, y, X[:1], class_label="red")
    np.testing.assert_allclose(report.change[:4], [-0.15, -0.15, 0.1, 0.1])
    assert report.missing_class.tolist() == [False] * 4 + [True]
    assert np.isnan(report.prediction[4]) and np.isnan(report.change[4])


def test_influence_isolates_mutating_fits_and_queries():
    X = np.arange(12.0)[:, None]
    original = X.copy()
    model = make_pipeline(StandardScaler(copy=False), LinearRegression(copy_X=False))
    report = tk.context_influence(model, X, X.ravel(), X[:2], positions=[0, 4])
    np.testing.assert_allclose(report.change, 0, atol=1e-12)
    np.testing.assert_array_equal(X, original)
    assert not hasattr(model[0], "mean_")


def test_influence_validates_support_and_query(tiny_classifier):
    X = pd.DataFrame({"a": [0, 1, 2, 3]})
    y = pd.Series([0, 1, 0, 1])
    for positions in [[], [-1], [1, 1], [4], [True], [0, True], [0.5]]:
        with pytest.raises(ValueError, match="positions"):
            tk.context_influence(tiny_classifier, X, y, X, positions=positions)
    with pytest.raises(ValueError, match="index"):
        tk.context_influence(tiny_classifier, X, y[::-1], X)
    with pytest.raises(ValueError, match="class_label"):
        tk.context_influence(DummyRegressor(), X, y, X, class_label=1)
    with pytest.raises(ValueError, match="query"):
        tk.context_influence(DummyRegressor(), X, y, X[:0])
    with pytest.raises(ValueError, match="context_selector"):
        tk.context_influence(tiny_classifier.set_params(context_selector=tk.RandomContext(3)), X, y, X)


def test_influence_drops_unused_categories_and_detects_changed_support():
    class CheckSupport(DummyRegressor):
        def fit(self, X, y):
            assert len(X.c.cat.categories) == len(X)
            self.context_indices_ = np.arange(len(X))
            if len(X) == 2:
                self.context_indices_ = self.context_indices_[::-1]
            return super().fit(X, y)

    X = pd.DataFrame({"c": pd.Categorical(list("abc"), categories=list("abcd"))})
    with pytest.raises(ValueError, match="changed the supplied support"):
        tk.context_influence(CheckSupport(), X, [1, 2, 3], X, task="regression")
    assert len(X.c.cat.categories) == 4


def test_influence_rejects_ambiguous_predictions():
    class MultiTarget(DummyRegressor):
        def predict(self, X):
            return np.ones((len(X), 2))

    class Reordered(DummyClassifier):
        def predict_proba(self, X):
            return pd.DataFrame(super().predict_proba(X), columns=self.classes_[::-1])

    X = np.arange(4)[:, None]
    y = [1, 0, 1, 0]
    with pytest.raises(ValueError, match="task"):
        tk.context_influence(DummyClassifier(), X, y, X, task="ranking")
    with pytest.raises(ValueError, match="match the estimator"):
        tk.context_influence(DummyClassifier(), X, y, X, task="regression")
    with pytest.raises(TypeError, match="predict_proba"):
        tk.context_influence(LinearSVC(), X, y, X)
    with pytest.raises(ValueError, match="regression prediction"):
        tk.context_influence(MultiTarget(), X, y, X)
    with pytest.raises(ValueError, match="Probability columns"):
        tk.context_influence(Reordered(), X, y, X)


def test_sampling_keeps_clusters_and_handles_rare_classes():
    X = np.repeat(np.array([[-20.0], [20.0]]), 30, axis=0)
    rows = tk.KMeansContext(2).fit(X, np.arange(60), task="regression").select()
    np.testing.assert_array_equal(X[rows, 0], [-20, 20])
    y = [0] * 57 + [1, 1, 2]
    selected = tk.KMeansContext(4).fit(X, y).select()
    np.testing.assert_array_equal(np.bincount(np.asarray(y)[selected]), [2, 1, 1])

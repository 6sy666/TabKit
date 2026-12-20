"""Balanced sampling and class priors on training rows only."""

import pickle
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tiny_models import mixed_table

import tabkit as tk


@pytest.mark.parametrize(
    "size, expected",
    [(4, [1, 1, 1, 1]), (9, [1, 3, 3, 2]), (17, [1, 3, 7, 6]),
     (23, [1, 3, 8, 11]), (40, [1, 3, 8, 11])],
)
def test_balanced_quotas_and_replay(size, expected):
    y = np.repeat(["a", "b", "c", "d"], [1, 3, 8, 11])
    X = pd.DataFrame({"x": range(len(y))}, index=[1] * len(y))
    rows = tk.BalancedContext(size, seed=2).fit(X, y).select()
    assert np.all(np.diff(rows) > 0)
    np.testing.assert_array_equal(np.unique(y[rows], return_counts=True)[1], expected)
    np.testing.assert_array_equal(rows, tk.BalancedContext(size).fit(X, y, seed=2).select())


def test_balanced_limits():
    X = np.zeros((3, 1))
    for bad in (False, 0, -1, 1.5):
        with pytest.raises(ValueError, match="size"):
            tk.BalancedContext(bad)
    with pytest.raises(ValueError, match="seed"):
        tk.BalancedContext(2, seed=-1)
    with pytest.raises(ValueError, match="all classes"):
        tk.BalancedContext(2).fit(X, [1, 2, 3])
    with pytest.raises(ValueError, match="classification"):
        tk.BalancedContext(3).fit(X, [0, 1, 1], task="regression")


@pytest.mark.parametrize("y", [[0, 1, "1"], [0.1, 0.2, 0.3], [0, 1, np.inf]])
def test_reject_invalid_labels_before_encoding(y):
    X = np.arange(3)[:, None]
    policy = tk.BalancedContext(3)
    with pytest.raises(ValueError):
        policy.fit(X, y)
    with pytest.raises(ValueError):
        policy(X, y, task="classification", seed=0)
    with pytest.raises(ValueError):
        tk.PriorCorrectionClassifier(DummyClassifier(), policy).fit(X, y)


def test_smote_dependency_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "imblearn.over_sampling", None)
    X = np.arange(10)[:, None]
    y = [0] * 8 + [1] * 2
    model = tk.PriorCorrectionClassifier(DummyClassifier(), tk.BalancedContext(8))
    assert model.fit(X, y).n_synthetic_ == 0
    model.set_params(oversampling="smote")
    assert model.fit(X, [0, 1] * 5).n_synthetic_ == 0
    with pytest.raises(ImportError, match=r"tfmkit\[smote\]"):
        model.fit(X, y)
    with pytest.raises(NotFittedError):
        model.predict_proba(X)


@pytest.mark.parametrize("bad", [False, 0, -1, 1.5, None])
def test_smote_parameter_validation(bad):
    X = np.arange(6)[:, None]
    y = [0] * 5 + [1]
    model = tk.PriorCorrectionClassifier(
        DummyClassifier(), tk.BalancedContext(6), oversampling="smote", k_neighbors=bad
    )
    with pytest.raises(ValueError, match="k_neighbors"):
        model.fit(X, y)


def test_smote_requires_a_balanced_policy_and_neighbors():
    X = np.arange(6)[:, None]
    y = [0] * 5 + [1]
    model = tk.PriorCorrectionClassifier(
        DummyClassifier(), tk.StratifiedContext(6), oversampling="smote"
    )
    with pytest.raises(ValueError, match="BalancedContext"):
        model.fit(X, y)
    model.set_params(context_selector=tk.BalancedContext(6))
    with pytest.raises(ValueError, match="two real"):
        model.fit(X, y)
    with pytest.raises(ValueError, match="oversampling"):
        model.set_params(oversampling="unknown").fit(X, y)


def test_native_context_config_and_multiple_seeds(tiny_classifier):
    X = np.arange(80).reshape(40, 2)
    y = np.array(["rare"] * 3 + ["common"] * 37)
    model = tiny_classifier.set_params(
        context_selector={"kind": "balanced", "size": 12, "seed": 7}, num_contexts=2,
    ).fit(X, y)
    for seed, rows in enumerate(model.context_indices_, 7):
        np.testing.assert_array_equal(rows, tk.BalancedContext(12, seed).fit(X, y).select())
    assert not np.array_equal(*model.context_indices_)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict_proba(X[:2]), model.predict_proba(X[:2]))


@pytest.mark.parametrize("selector", [tk.BalancedContext(6), tk.StratifiedContext(5)])
def test_prior_uses_realized_counts_and_preserves_labels(selector):
    X = np.arange(24).reshape(12, 2)
    y = np.repeat(["z", "b", "a"], [8, 3, 1])
    base = DummyClassifier(strategy="prior")
    model = tk.PriorCorrectionClassifier(base, selector).fit(X, y)
    assert not hasattr(base, "classes_")
    np.testing.assert_array_equal(model.classes_, ["a", "b", "z"])
    np.testing.assert_array_equal(model.context_indices_, selector.fit(X, y).select())
    np.testing.assert_allclose(model.class_prior_, np.array([1, 3, 8]) / 12)
    np.testing.assert_allclose(model.context_prior_, model.estimator_.class_prior_)
    np.testing.assert_allclose(model.predict_proba(X[:2]), np.tile(model.class_prior_, (2, 1)))
    np.testing.assert_array_equal(model.predict(X[:2]), ["z", "z"])
    assert not hasattr(clone(model), "estimator_")
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict_proba(X), model.predict_proba(X))


@pytest.mark.parametrize("size", [6, 30])
def test_native_correction_matches_manual(tiny_classifier, size):
    X = pd.DataFrame({"x": np.arange(20.0), "c": ["d", "e"] * 10})
    y = np.repeat([-3, 14], [16, 4])
    selector = tk.BalancedContext(size, seed=3)
    model = tk.PriorCorrectionClassifier(tiny_classifier, selector)
    model.fit(X, y, categorical_columns=["c"])
    ref = clone(tiny_classifier).set_params(context_selector=selector)
    ref.fit(X, y, categorical_columns=["c"])
    np.testing.assert_array_equal(model.context_indices_, ref.context_indices_)
    p = ref.predict_proba(X[:4]).astype(float)
    if size == 6:
        p *= [1.6, 0.4]
    np.testing.assert_allclose(model.predict_proba(X[:4]), p / p.sum(1, keepdims=True))


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
@pytest.mark.parametrize("tensor", [False, True])
def test_mixed_columns_and_unseen_categories(tiny_weights, name, tensor):
    X, y, query = mixed_table("classification")
    if tensor:
        X = tk.TabTensor.from_pandas(X)
        query = tk.TabTensor.from_pandas(query)
    base = tk.AutoModel.from_name(
        name, task="classification", weights=tiny_weights, device="cpu", num_estimators=1,
    )
    model = tk.PriorCorrectionClassifier(base, tk.BalancedContext(15, seed=8))
    model.fit(X, y, categorical_columns=["category"])
    p = model.predict_proba(query)
    assert p.shape == (4, 3) and np.all(p >= 0)
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_array_equal(model.predict(query), model.classes_[p.argmax(1)])


class Probe(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, *, categorical_columns=None, groups=None):
        self.classes_ = np.unique(y)[::-1]
        self.seen_ = X.index.copy()
        self.categories_ = X["category"].cat.categories
        self.columns_ = categorical_columns
        self.groups_ = groups
        return self

    def predict_proba(self, X):
        assert self.seen_.intersection(X.index).empty
        return pd.DataFrame({0: 0.25, 1: 0.75}, index=X.index)


def test_grouped_oof_uses_only_training_rows_and_categories():
    X = pd.DataFrame({"category": pd.Categorical(range(18))}, index=np.arange(18) + 100)
    groups = np.repeat(np.arange(6), 3)
    y = np.array([0, 0, 1] * 5 + [0, 1, 1])
    model = tk.PriorCorrectionClassifier(Probe(), tk.BalancedContext(6))
    result = tk.oof_predict(
        model, X, y, cv=3, groups=groups, categorical_columns=["category"], refit=True,
    )
    for fold in range(3):
        held = result.fold_ids == fold
        p = np.array([0.25, 0.75]) * np.bincount(y[~held])
        np.testing.assert_allclose(result.predictions[held], np.tile(p / p.sum(), (held.sum(), 1)))
    fitted = result.estimator
    rows = fitted.context_indices_
    assert fitted.estimator_.columns_ == ["category"]
    np.testing.assert_array_equal(fitted.estimator_.groups_, groups[rows])
    np.testing.assert_array_equal(fitted.estimator_.categories_, rows)
    assert fitted.estimator_.seen_.equals(X.index[rows])


def test_correction_rejects_query_rows_and_misalignment():
    X = pd.DataFrame({"f": range(8)}, index=np.arange(8) + 10)
    y = pd.Series([1, 0] * 4, index=X.index)
    policy = tk.BalancedContext(4)
    model = tk.PriorCorrectionClassifier(DummyClassifier(), policy)
    for obj in (model, policy):
        with pytest.raises(ValueError, match="query rows"):
            obj.fit(tk.TabTensor.from_pandas(X, support_rows=6), y)
        with pytest.raises(ValueError, match="index"):
            obj.fit(X, y.iloc[::-1])
    with pytest.raises(ValueError, match="index"):
        model.fit(X, y, groups=y.iloc[::-1])
    with pytest.raises(ValueError, match="group"):
        model.fit(X, y, groups=[0, 1])
    with pytest.raises(ValueError, match="group"):
        model.fit(X, y, groups=[1] * 7 + [None])


@pytest.mark.parametrize("y", [[0, 0, 0], [0, 1], [0, 1, None], [0.1, 0.3, 0.5]])
def test_failed_refit_discards_old_state(y):
    X = [[1], [2], [3]]
    model = tk.PriorCorrectionClassifier(DummyClassifier(), tk.BalancedContext(2))
    model.fit(X, [1, 0, 0])
    with pytest.raises(ValueError):
        model.fit(X, y)
    with pytest.raises(NotFittedError):
        model.predict_proba(X)
    assert not hasattr(model, "class_prior_")


def test_reject_incompatible_estimators_and_policies(tiny_classifier):
    X, y = np.arange(8)[:, None], [0, 1] * 4
    for estimator in (DummyRegressor(), LinearSVC()):
        with pytest.raises(TypeError, match="predict_proba"):
            tk.PriorCorrectionClassifier(estimator, tk.BalancedContext(6)).fit(X, y)
    with pytest.raises(TypeError, match="BalancedContext"):
        tk.PriorCorrectionClassifier(DummyClassifier(), tk.KMeansContext(6)).fit(X, y)
    tiny_classifier.set_params(context_selector=tk.RandomContext(4))
    with pytest.raises(ValueError, match="context_selector"):
        tk.PriorCorrectionClassifier(tiny_classifier, tk.BalancedContext(6)).fit(X, y)


def test_pipeline_fits_after_sampling_and_resets_on_parameter_change():
    X = np.arange(30.0)[:, None]
    y = np.repeat([2, 9], [25, 5])
    base = make_pipeline(StandardScaler(), LogisticRegression())
    model = tk.PriorCorrectionClassifier(base, {"kind": "balanced", "size": 10})
    model.fit(X, y)
    np.testing.assert_allclose(model.estimator_[0].mean_, X[model.context_indices_].mean(0))
    np.testing.assert_allclose(model.predict_proba(X).sum(1), 1)
    model.set_params(estimator__logisticregression__C=2)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_no_second_sampling_or_frozen_fit():
    class Resampler(DummyClassifier):
        def fit(self, X, y):
            self.context_indices_ = np.arange(len(X) - 1)
            return super().fit(X[:-1], y[:-1])

    class Frozen(DummyClassifier):
        def __sklearn_clone__(self):
            return self

    X, y = np.arange(12)[:, None], [0, 1] * 6
    for base, error in [(Resampler(), "sampled support"), (Frozen(), "fresh clone")]:
        model = tk.PriorCorrectionClassifier(base, tk.BalancedContext(8))
        with pytest.raises(ValueError, match=error):
            model.fit(X, y)
        assert not hasattr(model, "estimator_")


def test_extreme_imbalance_preserves_zero_probabilities():
    X = np.arange(10001)[:, None]
    y = np.zeros(len(X), dtype=int)
    y[-1] = 1
    base = DummyClassifier(strategy="constant", constant=1)
    model = tk.PriorCorrectionClassifier(base, tk.BalancedContext(2)).fit(X, y)
    np.testing.assert_array_equal(model.context_prior_, [0.5, 0.5])
    np.testing.assert_array_equal(model.predict_proba(X[:1]), [[0, 1]])


@pytest.mark.parametrize("issue", ["rows", "columns", "nan", "negative", "classes"])
def test_malformed_predictions_and_stale_classes(issue):
    class Broken(DummyClassifier):
        def predict_proba(self, X):
            frame = pd.DataFrame(super().predict_proba(X), index=X.index)
            if issue == "rows":
                return frame.iloc[::-1]
            if issue == "columns":
                frame.columns = [1, 2]
            if issue == "nan":
                frame.iloc[0, 0] = np.nan
            if issue == "negative":
                frame.iloc[0] = [-1, 2]
            return frame

    X = pd.DataFrame({"x": range(10)}, index=range(20, 30))
    model = tk.PriorCorrectionClassifier(Broken(), tk.BalancedContext(4))
    model.fit(X, [0, 1] * 5)
    if issue == "classes":
        model.estimator_.classes_ = np.array([1, 0])
    with pytest.raises(ValueError):
        model.predict_proba(X[:3])


def test_refit_inputs_and_training_priors_are_independent_of_queries():
    X = np.arange(60.0).reshape(30, 2)
    y = np.repeat(["many", "few"], [25, 5])
    base = make_pipeline(StandardScaler(), LogisticRegression())
    model = tk.PriorCorrectionClassifier(base, tk.BalancedContext(8))
    model.fit(X, y)
    old = model.predict_proba(X[:2])
    more = model.predict_proba(np.vstack([X[:2], X[0], X + 1e6]))
    np.testing.assert_allclose(old, more[:2])
    np.testing.assert_allclose(old[0], more[2])
    model.fit(X, np.repeat([10, 20, 30], [2, 21, 7]))
    np.testing.assert_array_equal(model.classes_, [10, 20, 30])
    np.testing.assert_allclose(model.class_prior_, np.array([2, 21, 7]) / 30)
    np.testing.assert_allclose(model.context_prior_, np.array([2, 3, 3]) / 8)


def test_balanced_context_matches_small_exhaustive_allocation():
    for counts in ([1, 1, 5], [1, 7, 2, 4], [7, 2, 2, 2], [4, 4, 4, 4, 4]):
        y = np.repeat(np.arange(len(counts)), counts)
        X = np.arange(len(y))[:, None]
        take = np.ones(len(counts), dtype=int)
        for size in range(len(counts), len(y) + 1):
            policy = tk.BalancedContext(size)
            rows = policy.fit(X, y).select()
            np.testing.assert_array_equal(np.bincount(y[rows]), take)
            if size < len(y):
                take[np.argmin(np.where(take < counts, take, len(y)))] += 1

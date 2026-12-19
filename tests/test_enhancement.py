"""Request-local classification enhancements. No released checkpoints required."""

import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from tiny_models import mixed_table

import tabkit as tk


class Probe(ClassifierMixin, BaseEstimator):
    """Return controlled probabilities in reverse label order and record calls."""

    calls = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)[::-1]
        self.n_ = len(y)
        self.calls.append(("fit", X.copy(), y.copy()))
        return self

    def predict_proba(self, X):
        self.calls.append(("predict", X.copy()))
        p = X.iloc[:, 0].to_numpy() if self.n_ == 50 else np.full(len(X), 0.8)
        return np.column_stack([p, 1 - p])


def test_confidence_reuse_is_local_and_preserves_labels():
    Probe.calls.clear()
    X = np.arange(50)[:, None]
    y = np.resize(["no", "yes"], 50)
    rule = tk.ConfidenceReuse(max_inject=2)
    model = tk.EnhancedClassifier(Probe(), confidence_reuse=rule).fit(X, y)
    X[:] = 0
    y[:] = "no"
    query = np.array([0.85, 0.6, 0.5, 0.01, 0.55, 0.9])[:, None]
    p = model.predict_proba(query)
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])
    np.testing.assert_array_equal(model.reuse_info_["injected"], [3, 5])
    np.testing.assert_array_equal(model.reuse_info_["reinferred"], [2, 4])
    assert [c[0] for c in Probe.calls] == ["fit", "predict", "fit", "predict"]
    _, expanded, labels = Probe.calls[2]
    np.testing.assert_array_equal(expanded.iloc[:50, 0], np.arange(50))
    np.testing.assert_array_equal(labels[-2:], ["no", "yes"])
    np.testing.assert_array_equal(Probe.calls[-1][1].to_numpy(), query[[2, 4]])
    first = np.column_stack([1 - query[:, 0], query[:, 0]])
    expected = first.copy()
    expected[[2, 4]] = softmax(0.6 * np.log(first[[2, 4]]) + 0.4 * np.log([0.2, 0.8]), axis=1)
    np.testing.assert_allclose(p, expected)
    np.testing.assert_allclose(model.predict_proba(query[[2]]), [[0.5, 0.5]])
    assert not model.reuse_info_["injected"].size
    np.testing.assert_allclose(model.predict_proba(query), expected)
    np.testing.assert_array_equal(model.predict(query), model.classes_[p.argmax(axis=1)])


@pytest.mark.parametrize(
    "options", [{"gate": 50}, {"min_samples": 51}, {"blend": 0}, {"max_inject": 0}]
)
def test_skip_second_fit(options):
    Probe.calls.clear()
    clf = tk.EnhancedClassifier(Probe(), confidence_reuse=tk.ConfidenceReuse(**options))
    clf.fit(np.zeros((50, 1)), np.arange(50) % 2)
    np.testing.assert_allclose(clf.predict_proba([[0.85], [0.51]])[:, 1], [0.85, 0.51])
    assert len(Probe.calls) == 2


def test_multiview_is_geometric_and_learns_only_from_support():
    x = pd.DataFrame({"a": np.arange(36.0) ** 2, "b": np.arange(36) % 3})
    y = (x.a > 600).astype(int)
    q = pd.DataFrame({"b": [2, 4, 0], "a": [5.0, 90.0, 4000.0]}, index=[5, 7, 5])
    base = LogisticRegression(max_iter=1000)
    clf = tk.EnhancedClassifier(base, views=("original", "quantile", "onehot"))
    clf.fit(x, y, categorical_columns=["b"])
    mapped = QuantileTransformer(n_quantiles=36, output_distribution="normal").fit(x[["a"]])

    def numeric(z):
        return np.column_stack((mapped.transform(z[["a"]]), z.b))

    def dummies(z):
        return np.column_stack((z.a, z.b.to_numpy()[:, None] == np.arange(3)))

    probs = [
        clone(base).fit(fn(x), y).predict_proba(fn(q))
        for fn in (lambda z: z[["a", "b"]], numeric, dummies)
    ]
    expected = softmax(np.log(np.maximum(probs, 1e-12)).mean(axis=0), axis=1)
    np.testing.assert_allclose(clf.predict_proba(q), expected)
    assert not hasattr(base, "classes_")
    with pytest.raises(ValueError, match="columns"):
        clf.predict_proba(q.rename(columns={"a": "z"}))


def test_tabkit_clone_mixed_tables_and_pickle(test_estimator_name):
    X, y, q = mixed_table("classification")
    base = tk.AutoModel.from_name(test_estimator_name, task="classification")
    clf = tk.EnhancedClassifier(
        base,
        views=("original", "quantile", "onehot"),
        prior_matching="exact",
        confidence_reuse=tk.ConfidenceReuse(),
    )
    fitted = clone(clf).fit(X, y)
    np.testing.assert_allclose(fitted.predict_proba(q).mean(0), fitted.class_prior_)
    plain = tk.EnhancedClassifier(DummyClassifier()).fit(X, y)
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(plain)).predict_proba(q), plain.predict_proba(q)
    )


def test_prior_matching_deadzone_exact_and_zeros():
    p = np.tile([0.8, 0.12, 0.08], (20, 1))
    prior = [0.5, 0.3, 0.2]
    np.testing.assert_allclose(tk.match_class_prior(p, prior).mean(0), [0.55, 0.28, 0.17])
    np.testing.assert_allclose(tk.match_class_prior(p[:2], prior), p[:2])
    hard = np.eye(3)[[0, 0, 0, 1, 2]]
    q = tk.match_class_prior(hard, prior, mode="exact")
    np.testing.assert_allclose(q.sum(1), 1)
    np.testing.assert_allclose(q.mean(0), prior, atol=1e-8)
    np.testing.assert_array_equal(hard, np.eye(3)[[0, 0, 0, 1, 2]])


@pytest.mark.parametrize("prior", [[0, 1], [1, 2], [np.nan, 0.5], [1]])
def test_invalid_prior(prior):
    with pytest.raises(ValueError, match="frequencies"):
        tk.match_class_prior([[0.3, 0.7]], prior)


def test_invalid_configuration_and_targets():
    X = np.zeros((4, 2))
    y = [0, 1, 0, 1]
    with pytest.raises(TypeError, match="classifier"):
        tk.EnhancedClassifier(DummyRegressor()).fit(X, y)
    with pytest.raises(ValueError, match="low_threshold"):
        tk.ConfidenceReuse(low_threshold=0.95)
    with pytest.raises(ValueError, match="max_inject"):
        tk.ConfidenceReuse(max_inject=1.2)
    for options in ({"views": ()}, {"views": ("original", "original")}, {"prior_matching": "test"}):
        with pytest.raises(ValueError):
            tk.EnhancedClassifier(DummyClassifier(), **options).fit(X, y)
    with pytest.raises(ValueError, match="index"):
        tk.EnhancedClassifier(DummyClassifier()).fit(pd.DataFrame(X), pd.Series(y)[::-1])


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
def test_native_enhancements(name, tiny_weights):
    X, y, q = mixed_table("classification")
    base = tk.AutoModel.from_name(
        name,
        task="classification",
        weights=tiny_weights,
        device="cpu",
        num_estimators=2,
    )
    clf = tk.EnhancedClassifier(
        base,
        views=("original", "quantile", "onehot"),
        prior_matching="exact",
    ).fit(X, y)
    p = clf.predict_proba(q)
    np.testing.assert_allclose(p.mean(0), clf.class_prior_, atol=1e-7)
    np.testing.assert_allclose(p, clf.predict_proba(q.iloc[::-1])[::-1], atol=1e-6)
    assert base.backend_ is None


def test_rare_classes_at_the_edge_of_the_prior_band():
    p = np.tile([0.75, 0.25, 0], (10, 1))
    adjusted = tk.match_class_prior(p, [0.5, 0.45, 0.05])
    np.testing.assert_allclose(adjusted.mean(axis=0), [0.6, 0.4, 0])
    assert np.isfinite(adjusted).all()
    with pytest.raises(ValueError, match="finite"):
        tk.match_class_prior([[0.4, np.nan]], [0.5, 0.5])


def test_unseen_and_missing_categories_have_distinct_indicators():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "color": pd.array(["a", "b", None, "a"])})
    q = pd.DataFrame({"x": [5.0, 6.0], "color": pd.array(["unknown", None])})
    Probe.calls.clear()
    clf = tk.EnhancedClassifier(Probe(), views=("onehot",)).fit(X, [0, 1, 0, 1])
    clf.predict(q)
    np.testing.assert_array_equal(Probe.calls[-1][1].to_numpy(), [[5, 0, 0, 0], [6, 0, 0, 1]])


def test_confidence_budget_ties_and_boundaries():
    high, low = tk.ConfidenceReuse(max_inject=0.25).select(np.array([0.85, 0.85, 0.6, 0.59]), 50)
    np.testing.assert_array_equal(high, [0])
    np.testing.assert_array_equal(low, [3])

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


@pytest.mark.parametrize("bad", [[0.4, np.nan], [1.1, 0.51], [[0.5, 0.9]], [0.9, -1]])
def test_selection_rejects_invalid_scores(bad):
    with pytest.raises(ValueError, match="confidence"):
        tk.ConfidenceReuse().select(np.asarray(bad), 100)


@pytest.mark.parametrize("n", [-1, 0.5, np.nan, True])
def test_selection_rejects_invalid_context_size(n):
    with pytest.raises(ValueError, match="n_support"):
        tk.ConfidenceReuse().select(np.array([0.9, 0.5]), n)


def test_selection_accepts_sequences_and_never_overlaps():
    rule = tk.ConfidenceReuse(high_threshold=0.7, low_threshold=0.7, gate=0)
    high, low = rule.select([0.7, 0.699, 0.9, 0.6], 40_000)
    assert set(high) == {0, 2}
    assert set(low) == {1, 3}


@pytest.mark.parametrize("change", ["threshold", "estimator", "failed_refit"])
def test_stale_fit_cannot_survive_configuration_or_split_change(change):
    from sklearn.exceptions import NotFittedError

    X = np.arange(50)[:, None]
    clf = tk.EnhancedClassifier(DummyClassifier(), confidence_reuse=tk.ConfidenceReuse())
    clf.fit(X, np.arange(len(X)) % 2)
    if change == "failed_refit":
        with pytest.raises(ValueError):
            clf.fit(X, np.zeros(len(X)))
    elif change == "threshold":
        clf.set_params(confidence_reuse=None)
    else:
        clf.set_params(estimator__strategy="most_frequent")
    with pytest.raises(NotFittedError):
        clf.predict_proba(X[:1])
    assert not hasattr(clf, "_support")


def test_failed_request_does_not_report_a_successful_second_pass(monkeypatch):
    clf = tk.EnhancedClassifier(Probe(), confidence_reuse=tk.ConfidenceReuse())
    clf.fit(np.arange(50)[:, None], np.arange(50) % 2)
    query = np.array([[0.99], [0.5]])
    p = clf.predict_proba(query)
    assert len(clf.reuse_info_["injected"]) == 1

    def fail(self, X, y):
        raise RuntimeError("temporary fit failed")

    with monkeypatch.context() as patch:
        patch.setattr(Probe, "fit", fail)
        with pytest.raises(RuntimeError, match="temporary fit failed"):
            clf.predict_proba(query)
        assert clf.reuse_info_ is None
    np.testing.assert_allclose(clf.predict_proba(query), p)
    with pytest.raises(ValueError):
        clf.predict_proba(np.zeros((1, 2)))
    assert clf.reuse_info_ is None


@pytest.mark.parametrize("mode", ["deadzone", "exact"])
@pytest.mark.parametrize("n,k", [(1, 2), (7, 5), (65, 3), (211, 12)])
def test_marginal_constraints_and_permutations(mode, n, k):
    rng = np.random.default_rng(20 + n)
    p = rng.dirichlet(np.full(k, 0.25), size=n)
    prior = rng.dirichlet(np.ones(k))
    expected = tk.match_class_prior(p, prior, mode=mode)
    rows, cols = rng.permutation(n), rng.permutation(k)
    reordered = tk.match_class_prior(p[rows][:, cols], prior[cols], mode=mode)
    np.testing.assert_allclose(reordered, expected[rows][:, cols], atol=1e-7)
    assert np.isfinite(expected).all() and expected.min() >= 0
    np.testing.assert_allclose(expected.sum(axis=1), 1, atol=1e-12)
    radius = 0 if mode == "exact" else 1 / n
    assert np.max(abs(expected.mean(0) - prior)) <= radius + 1e-7
    # Reweighting should preserve pairwise log odds differences across rows.
    residual = np.log(expected) - np.log(np.maximum(p, 1e-12))
    if mode == "exact":
        np.testing.assert_allclose(np.ptp(residual - residual[:, :1], axis=0), 0, atol=1e-8)


def test_query_batch_is_intentionally_transductive():
    X = np.zeros((50, 1))
    clf = tk.EnhancedClassifier(Probe(), confidence_reuse=tk.ConfidenceReuse())
    clf.fit(X, np.arange(50) % 2)
    query = np.array([[0.99], [0.52], [0.11], [0.51]])
    before = clf.predict_proba(query[1:2])
    together = clf.predict_proba(query)
    assert not np.allclose(before, together[1:2])
    np.testing.assert_allclose(together, clf.predict_proba(query[::-1])[::-1])
    np.testing.assert_allclose(before, clf.predict_proba(query[1:2]))


def test_each_view_uses_its_own_label_with_frozen_view_transform():
    class ViewProbe(Probe):
        def predict_proba(self, X):
            self.calls.append(("predict", X.copy()))
            if self.n_ == 50:
                confident = 0.98 if X.shape[1] == 2 else 0.02
                return np.array([[confident, 1 - confident], [0.5, 0.5]])
            return np.array([[0.6, 0.4]])

    Probe.calls.clear()
    X = pd.DataFrame({"x": np.arange(50), "c": np.arange(50) % 3})
    q = pd.DataFrame({"x": [999, 0], "c": [99, 1]}, index=[3, 3])
    original = q.copy()
    clf = tk.EnhancedClassifier(
        ViewProbe(),
        views=("quantile", "onehot"),
        confidence_reuse=tk.ConfidenceReuse(),
    ).fit(X, np.arange(50) % 2, categorical_columns=["c"])
    clf.predict_proba(q)
    pd.testing.assert_frame_equal(q, original)
    fits = [entry for entry in Probe.calls if entry[0] == "fit"]
    assert [len(entry[1]) for entry in fits] == [50, 50, 51, 51]
    assert fits[2][2][-1] == 1 and fits[3][2][-1] == 0
    np.testing.assert_allclose(fits[0][1], fits[2][1].iloc[:-1])
    np.testing.assert_array_equal(fits[3][1].iloc[-1, 1:], [0, 0, 0])


def test_prior_matching_on_score_sorted_batches_can_reverse_decisions():
    # Artificial stress case. Each batch contains only one side of the decision boundary.
    p = np.tile([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]], (10, 1))
    prior = [0.5, 0.5]
    np.testing.assert_allclose(tk.match_class_prior(p, prior), p)
    ordered = p[np.argsort(p[:, 1])]
    split = np.vstack([tk.match_class_prior(batch, prior) for batch in np.split(ordered, 2)])
    assert np.count_nonzero(ordered.argmax(1) != split.argmax(1)) == 20


@pytest.mark.parametrize("use_reuse", [False, True])
@pytest.mark.parametrize("mode", [None, "deadzone", "exact"])
def test_combined_prediction_matches_explicit_postprocessing(use_reuse, mode):
    from sklearn.datasets import load_wine
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier

    X, y = load_wine(return_X_y=True, as_frame=True)
    a, b, train, _ = train_test_split(X, y, test_size=0.3, random_state=11, stratify=y)
    opts = dict(
        views=("original", "quantile"),
        confidence_reuse=tk.ConfidenceReuse() if use_reuse else None,
    )
    base = DecisionTreeClassifier(max_depth=2, random_state=8)
    plain = tk.EnhancedClassifier(base, **opts).fit(a, train)
    expected = plain.predict_proba(b)
    if mode:
        expected = tk.match_class_prior(expected, np.bincount(train) / len(train), mode=mode)
    clf = tk.EnhancedClassifier(base, prior_matching=mode, **opts).fit(a, train)
    np.testing.assert_allclose(clf.predict_proba(b), expected)
    restored = pickle.loads(pickle.dumps(clf))
    np.testing.assert_allclose(restored.predict_proba(b), expected)


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
def test_all_switches_off_matches_native_predictions(name, tiny_weights):
    X, y, q = mixed_table("classification")
    template = tk.AutoModel.from_name(
        name, task="classification", weights=tiny_weights, device="cpu", num_estimators=2, seed=7
    )
    native = clone(template).fit(X, y)
    wrapped = tk.EnhancedClassifier(template).fit(X, y)
    np.testing.assert_array_equal(wrapped.classes_, native.classes_)
    np.testing.assert_allclose(wrapped.predict_proba(q), native.predict_proba(q), atol=1e-6)
    assert wrapped.reuse_info_ is None

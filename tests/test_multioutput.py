"""Independent classification targets with disjoint support and query rows."""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone, is_classifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from tiny_models import mixed_table

import tabkit as tk


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
def test_classification_matches_separate_contexts(tiny_weights, name):
    X, y, query = mixed_table("classification")
    targets = pd.DataFrame({"kind": y, "flag": np.where(y == "alpha", -7, 19)}, index=X.index)
    base = tk.AutoModel.from_name(
        name, task="classification", weights=tiny_weights, device="cpu", num_estimators=1
    )
    model = tk.MultiOutputClassifier(base).fit(X, targets, categorical_columns=["category"])
    assert model.n_outputs_ == 2 and model.n_features_in_ == X.shape[1]
    assert model.target_names_ == ("kind", "flag") and base.backend_ is None
    assert is_classifier(clone(model))
    predictions = model.predict(query)
    probabilities = model.predict_proba(query)
    distributions = model.predict_distribution(query[query.columns[::-1]])
    for i, column in enumerate(targets):
        single = clone(base).fit(X, targets[column], categorical_columns=["category"])
        np.testing.assert_array_equal(model.classes_[i], single.classes_)
        np.testing.assert_array_equal(distributions[i].classes, single.classes_)
        np.testing.assert_array_equal(predictions[:, i], single.predict(query))
        expected = single.predict_proba(query)
        np.testing.assert_allclose(probabilities[i], expected, atol=1e-6)
        np.testing.assert_allclose(distributions[i].probabilities, expected, atol=1e-6)

    old = model.contexts_
    targets["kind"] = np.roll(y, 1)
    model.fit(X, targets, categorical_columns=["category"])
    assert all(context.closed for context in old)
    np.testing.assert_allclose(model.predict_proba(query)[1], probabilities[1], atol=1e-6)
    contexts = model.contexts_
    model.clear().clear()
    assert all(context.closed for context in contexts) and not hasattr(model, "classes_")
    with pytest.raises(NotFittedError):
        model.predict_proba(query)


def test_multilabel_matches_sklearn_and_keeps_template_unfitted():
    X = np.random.default_rng(12).normal(size=(40, 4))
    y = (X[:, :3] > 0).astype(int)
    base = make_pipeline(StandardScaler(), LogisticRegression())
    expected = MultiOutputClassifier(base).fit(X[:30], y[:30])
    model = tk.MultiOutputClassifier(base).fit(X[:30], y[:30])
    assert model.target_names_ == (0, 1, 2)
    assert not hasattr(base[0], "mean_")
    query = X[30:]
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(query), expected.predict(query))
    np.testing.assert_allclose(model.predict_proba(query), expected.predict_proba(query))
    assert model.score(query, y[30:]) == expected.score(query, y[30:])


def test_constant_training_targets_and_unseen_query_labels(tiny_classifier):
    X = pd.DataFrame({"x": np.arange(8)})
    y = pd.DataFrame({"code": [13] * 8, "kind": ["a", "b"] * 4})
    model = tk.MultiOutputClassifier(tiny_classifier).fit(X, y)
    query = X.iloc[:2]
    dist = model.predict_distribution(query)[0]
    np.testing.assert_array_equal(dist.classes, [13])
    np.testing.assert_array_equal(dist.probabilities, np.ones((2, 1)))
    np.testing.assert_array_equal(dist.log_prob([13, 21]), [0, -np.inf])
    model.fit(X, y[["code"]])
    assert model.predict(query).shape == (2, 1)
    assert model.score(query, [[13], [21]], sample_weight=[1, 3]) == 0.25
    with pytest.raises(ValueError, match="columns"):
        model.predict(query.rename(columns={"x": "other"}))


def test_mixed_labels_preserve_types_and_class_order():
    X = np.arange(12).reshape(6, 2)
    y = [[7, "low"], [7, "high"], [-2, "low"]] * 2
    model = tk.MultiOutputClassifier(DummyClassifier()).fit(X, y)
    assert model.predict(X[:1]).tolist() == [[7, "low"]]
    assert model.score(X, y) == pytest.approx(1 / 3)
    model.classes_[1] = model.classes_[1][::-1]
    with pytest.raises(ValueError, match="class order"):
        model.predict_proba(X)


def test_tensor_targets_and_feature_order(tiny_classifier):
    X = torch.arange(36, dtype=torch.float32).reshape(18, 2)
    targets = torch.stack((torch.arange(18) % 2, torch.arange(18) % 3), dim=1)
    model = tk.MultiOutputClassifier(tiny_classifier).fit(X[:15], targets[:15])
    assert [p.shape for p in model.predict_proba(X[15:])] == [(3, 2), (3, 3)]


def test_failed_refit_closes_only_new_contexts(tiny_classifier, monkeypatch):
    X = np.arange(36).reshape(18, 2)
    y = np.tile([[0, 1], [1, 0]], (9, 1))
    model = tk.MultiOutputClassifier(tiny_classifier).fit(X, y)
    before = model.predict(X[:2])
    original = tiny_classifier.prepare_context
    created = []

    def prepare(*args, **kwargs):
        if created:
            raise RuntimeError("second context failed")
        created.append(original(*args, **kwargs))
        return created[0]

    monkeypatch.setattr(tiny_classifier, "prepare_context", prepare)
    with pytest.raises(RuntimeError, match="second context"):
        model.fit(X, y + 5)
    assert created[0].closed
    np.testing.assert_array_equal(model.predict(X[:2]), before)


def test_fit_rejects_query_suffix_and_misaligned_targets():
    X = pd.DataFrame({"x": range(6)}, index=range(10, 16))
    y = pd.DataFrame({"a": [0, 1] * 3, "b": [2, 3, 4] * 2}, index=X.index)
    model = tk.MultiOutputClassifier(DummyClassifier())
    with pytest.raises(ValueError, match="query rows"):
        model.fit(tk.TabTensor.from_pandas(X, support_rows=4), y)
    with pytest.raises(ValueError, match="index"):
        model.fit(X, y.iloc[::-1])
    with pytest.raises(ValueError, match="unique"):
        model.fit(X, y.set_axis(["a", "a"], axis=1))
    with pytest.raises(ValueError, match="feature table"):
        model.fit(y, y)
    model.fit(X, y)
    with pytest.raises(ValueError, match="order"):
        model.score(X, y[["b", "a"]])


@pytest.mark.parametrize("y", [
    [0, 1], [[0]], [[], []], [[1, np.nan], [2, 0]], [[1], [None]],
    [[0.1], [1.2]], [[0], [np.inf]], [[1, 2], [0]],
])
def test_invalid_targets(y):
    with pytest.raises(ValueError):
        tk.MultiOutputClassifier(DummyClassifier()).fit([[0], [1]], y)


@pytest.mark.parametrize("base", [DummyRegressor(), LinearSVC(), None])
def test_invalid_classifier(base):
    with pytest.raises(ValueError, match="classifier"):
        tk.MultiOutputClassifier(base).fit([[0], [1]], [[0], [1]])


def test_frozen_classifier_cannot_reuse_labels():
    class Frozen(DummyClassifier):
        def __sklearn_clone__(self):
            return self

    with pytest.raises(ValueError, match="fresh clone"):
        tk.MultiOutputClassifier(Frozen()).fit([[0], [1]], [[0], [1]])


def test_each_fit_sees_only_its_own_labels_and_a_fresh_table():
    seen = []

    class Recorder(DummyClassifier):
        def fit(self, X, y, *, categorical_columns=None):
            seen.append((X.copy(), y.copy(), categorical_columns))
            X.iloc[:, 0] = -1
            return super().fit(X, y)

    X = pd.DataFrame({"x": range(6)})
    y = pd.DataFrame({"a": [2, 3] * 3, "b": [4, 5, 6] * 2})
    model = tk.MultiOutputClassifier(Recorder()).fit(X, y, categorical_columns=iter(["x"]))
    assert len(seen) == 2
    for i, (table, labels, categorical) in enumerate(seen):
        pd.testing.assert_frame_equal(table, X)
        np.testing.assert_array_equal(labels, y.iloc[:, i])
        assert categorical == ("x",)
    with pytest.raises(ValueError, match="feature table"):
        model.fit(X.join(y), y)
    with pytest.raises(ValueError, match="index"):
        model.score(X, y.iloc[::-1])
    with pytest.raises(ValueError, match="index"):
        model.score(X, y, sample_weight=y.a.iloc[::-1])
    model.set_params(estimator=DummyClassifier())
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_external_classifier_probability_order_and_invalid_outputs():
    class Reverse(DummyClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = self.classes_[::-1]
            return self

        def predict_proba(self, X):
            return np.tile([0.9, 0.1] if X[0][0] == 0 else [0.9, 0.9], (len(X), 1))

    model = tk.MultiOutputClassifier(Reverse()).fit([[0], [1]], [[2], [5]])
    np.testing.assert_array_equal(model.classes_[0], [2, 5])
    np.testing.assert_allclose(model.predict_proba([[0]])[0], [[0.1, 0.9]])
    np.testing.assert_array_equal(model.predict([[0]]), [[5]])
    with pytest.raises(ValueError, match="sum"):
        model.predict([[1]])


def test_classifier_catalog_supports_cloning_without_weights():
    for name in tk.list_models("classification"):
        base = tk.AutoModel.from_name(name, task="classification")
        model = clone(tk.MultiOutputClassifier(base))
        assert is_classifier(model) and model.estimator is not base
        assert not hasattr(model, "contexts_")

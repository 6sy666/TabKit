import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

import tabkit as tk
from tabkit.many_class import ManyClassClassifier


def test_automatic_capacity_follows_the_classification_head():
    class Binary(DecisionTreeClassifier):
        class_capacity = 2

    x = np.arange(12)[:, None]
    model = ManyClassClassifier(Binary()).fit(x, x[:, 0] % 4)
    assert model.alphabet_size_ == 2 and model.codebook_.max() == 1
    assert tk.AutoModel.from_name("Kumo-Small", task="classification").class_capacity == 10
    assert tk.model_info("TabPFN-3.5-Fast")["native"]["class_capacity"] == 160


# Direct prediction, exact powers, uneven codes and one class beyond capacity.
@pytest.mark.parametrize(
    "base,k", [(10, 2), (3, 3), (3, 7), (5, 17), (2, 64), (10, 11), (10, 101)]
)
def test_unique_balanced_codes_and_exact_recovery(base, k):
    X = pd.DataFrame({"x": range(k)})
    y = np.array([f"class{i}" for i in range(k)])
    tree = DecisionTreeClassifier(random_state=7)
    m = ManyClassClassifier(tree, alphabet_size=base, random_state=17)
    other = clone(m)
    m.fit(X, y)
    assert not hasattr(tree, "classes_")
    np.testing.assert_array_equal(m.codebook_, other.fit(X, y).codebook_)
    assert len(m.estimators_) == (
        1 if k <= base else 2 * int(np.ceil(np.log(k) / np.log(base)))
    )
    for code in np.array_split(m.codebook_, 1 if k <= base else 2):
        assert len(np.unique(code.T, axis=0)) == k
        for row in code:
            assert np.ptp(np.bincount(row)) <= 1
    p = m.predict_proba(X)
    assert p.shape == (k, k) and np.isfinite(p).all() and np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_array_equal(m.predict(X), y)


class Reverse(DecisionTreeClassifier):
    def fit(self, X, y):
        super().fit(X, y)
        self.classes_ = self.classes_[::-1]
        return self

    def predict_proba(self, X):
        return super().predict_proba(X)[:, ::-1]


def test_decode_reversed_columns_and_refit():
    X = np.arange(15)[:, None]
    rule = ManyClassClassifier(Reverse(), alphabet_size=3)
    with pytest.raises(NotFittedError):
        rule.predict(X)
    for k in (5, 3):
        y = np.arange(len(X)) % k
        rule.fit(X, y)
        np.testing.assert_array_equal(rule.predict(X), y)
        if k == 3:
            assert (rule.predict_proba(X) == 0).sum() == 30


@pytest.mark.parametrize(
    "opts",
    [{"alphabet_size": v} for v in (True, 1, 0, 2.1, None)]
    + [{"n_estimators_redundancy": 0}, {"random_state": -1}],
)
def test_options(opts):
    with pytest.raises(ValueError):
        ManyClassClassifier(DecisionTreeClassifier(), **opts).fit([[0], [1]], [2, 3])


@pytest.mark.parametrize(
    "y",
    [[1], [1, 1], [1, None], [[0], [1]], [0.1, 0.2], pd.Series([0, 1], index=[1, 0])],
)
def test_labels(y):
    with pytest.raises(ValueError):
        ManyClassClassifier(DecisionTreeClassifier()).fit(
            pd.DataFrame({"x": [1, 2]}), y
        )


def test_native_and_schema(tiny_weights):
    X = pd.DataFrame(
        np.random.default_rng(10).normal(size=(48, 3)), columns=list("abc")
    )
    clf = tk.AutoModel.from_name(
        "Kumo-Small",
        task="classification",
        num_estimators=1,
        device="cpu",
        weights=tiny_weights,
    )
    model = ManyClassClassifier(clf, alphabet_size=3, n_estimators_redundancy=1).fit(
        X, np.arange(len(X)) % 12
    )
    p = model.predict_proba(X.iloc[:4])
    assert p.shape == (4, 12) and clf.backend_ is None
    np.testing.assert_allclose(p.sum(axis=1), 1)
    for bad in (X.to_numpy(), X.iloc[:, ::-1], X.iloc[:, :1], X.iloc[:0]):
        with pytest.raises(ValueError):
            model.predict(bad)


def test_geometric_pooling_and_immutable_template():
    from sklearn.dummy import DummyClassifier

    X = np.arange(13)[:, None]
    y = np.array([0, 1, 2, 3, 4, 5, 6, 0, 0, 1, 2, 1, 3])
    clf = DummyClassifier(strategy="prior")
    model = ManyClassClassifier(clf, alphabet_size=3).fit(X, y)
    ps = np.stack([np.bincount(code[y])[code] / len(y) for code in model.codebook_])
    expected = ps.prod(axis=0) ** (1 / len(ps))
    np.testing.assert_allclose(model.predict_proba(X[:1])[0], expected / expected.sum())
    assert not hasattr(clf, "classes_")


@pytest.mark.parametrize("labels", [[1, "1", "b"], [2**53 + 1, 2**53, 3.0]])
def test_reject_lossy_label_coercion(labels):
    with pytest.raises(ValueError, match="coercion"):
        ManyClassClassifier(DecisionTreeClassifier()).fit([[1], [2], [3]], labels)


def test_tuple_labels_and_duplicate_input_columns():
    X = pd.DataFrame({"a": [1, 2, 3], "b": [3, 4, 2]})
    m = ManyClassClassifier(DecisionTreeClassifier()).fit(X, ("b", "c", "b"))
    np.testing.assert_array_equal(m.predict(X), ["b", "c", "b"])
    with pytest.raises(ValueError, match="unique"):
        m.predict(X.set_axis(["a", "a"], axis=1))


def test_wrong_estimator_classes_and_damaged_codebook():
    class Wrong(DecisionTreeClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = self.classes_ + 1
            return self

    X = np.arange(8)[:, None]
    y = np.arange(8) % 4
    with pytest.raises(ValueError, match="symbols"):
        ManyClassClassifier(Wrong()).fit(X, y)
    m = ManyClassClassifier(DecisionTreeClassifier(), alphabet_size=2).fit(X, y)
    m.codebook_[0, 0] = 12
    with pytest.raises(ValueError, match="symbol"):
        m.predict(X)


def test_malformed_probability_mass():
    class Bad(DecisionTreeClassifier):
        def predict_proba(self, X):
            return np.full((len(X), len(self.classes_)), 0.8)

    m = ManyClassClassifier(Bad(), alphabet_size=2).fit([[1], [2], [3]], [1, 2, 3])
    with pytest.raises(ValueError, match="sum"):
        m.predict_proba([[0]])


def test_fitted_classifier_pickle_roundtrip():
    X = np.arange(12).reshape(-1, 1)
    model = ManyClassClassifier(DecisionTreeClassifier(random_state=0), alphabet_size=2)
    model.fit(X, X[:, 0] % 4)
    restored = pickle.loads(pickle.dumps(model))
    assert isinstance(restored, ManyClassClassifier)
    np.testing.assert_allclose(restored.predict_proba(X), model.predict_proba(X))

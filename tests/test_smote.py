"""Optional oversampling inside a training fold."""

import pickle
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import tabkit as tk

sampling = pytest.importorskip("imblearn.over_sampling")


class Recorder(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, *, categorical_columns=None):
        self.X_ = X
        self.y_ = y
        self.columns_ = categorical_columns
        self.classes_, counts = np.unique(y, return_counts=True)
        self.prior_ = counts / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))


def wrapper(size, seed=7, **kwargs):
    return tk.PriorCorrectionClassifier(
        Recorder(), tk.BalancedContext(size, seed=seed), oversampling="smote", **kwargs
    )


@pytest.mark.parametrize(
    "counts, size, expected",
    [
        ([2, 10], 9, [4, 5]),
        ([2, 2, 10], 11, [4, 3, 4]),
        ([9, 95, 2309], 512, [171, 170, 171]),
        ([11, 2, 3, 9], 40, [7, 6, 6, 6]),
        ([1, 2, 9], 5, [1, 2, 2]),
        ([5, 5, 5], 7, [3, 2, 2]),
    ],
)
def test_fixed_budget_and_realized_priors(counts, size, expected):
    y = np.repeat(list("abcd")[:len(counts)], counts)
    X = np.arange(len(y) * 2).reshape(-1, 2)
    model = wrapper(size, seed=2**40)
    model.fit(X, y)
    real = model.context_indices_
    fitted = model.estimator_
    assert np.all(np.diff(real) > 0)
    assert len(real) + model.n_synthetic_ == len(fitted.y_) == min(size, len(X))
    np.testing.assert_array_equal(fitted.X_[:len(real)], X[real])
    np.testing.assert_array_equal(fitted.y_[:len(real)], y[real])
    np.testing.assert_array_equal(np.unique(fitted.y_, return_counts=True)[1], expected)
    retained = np.unique(y[real], return_counts=True)[1]
    np.testing.assert_array_equal(retained, np.minimum(counts, expected))
    np.testing.assert_allclose(model.context_prior_, fitted.prior_)
    np.testing.assert_allclose(model.predict_proba(X[:1])[0], np.array(counts) / len(y))
    replay = clone(model).fit(X, y)
    np.testing.assert_array_equal(replay.context_indices_, real)
    np.testing.assert_array_equal(replay.estimator_.X_, fitted.X_)
    if model.n_synthetic_:
        assert np.any(fitted.X_[len(real):] % 1)
    else:
        np.testing.assert_array_equal(real, model.context_selector.fit(X, y).select())


def test_smote_uses_only_selected_values_and_matches_upstream(monkeypatch):
    y = np.repeat([0, 1], [40, 4])
    X = np.random.default_rng(4).normal(size=(len(y), 3)) * [1, 1000, 10]
    observed = []
    original = sampling.SMOTE.fit_resample

    def record(self, data, ids):
        observed.append((self.random_state, self.k_neighbors, data.copy()))
        return original(self, data, ids)

    monkeypatch.setattr(sampling.SMOTE, "fit_resample", record)
    model = wrapper(20, k_neighbors=2).fit(X, y)
    rows = model.context_indices_
    seed, k, scaled = observed[0]
    assert k == 2
    scaler = StandardScaler().fit(X[rows])
    np.testing.assert_allclose(scaled, scaler.transform(X[rows]))
    direct = sampling.SMOTE(random_state=seed, k_neighbors=2)
    sampled, labels = original(direct, scaled, y[rows])
    np.testing.assert_allclose(model.estimator_.X_, scaler.inverse_transform(sampled))
    np.testing.assert_array_equal(model.estimator_.y_, labels)
    X[np.setdiff1d(np.arange(len(y)), rows)] = np.nan
    replay = clone(model).fit(X, y)
    np.testing.assert_array_equal(replay.estimator_.X_, model.estimator_.X_)


@pytest.mark.parametrize("mixed", [False, True])
def test_categorical_dispatch_and_round_trip(monkeypatch, mixed):
    X = pd.DataFrame({
        "cat": pd.Categorical(["blue", "red"] * 6, categories=["blue", "red", "held"]),
        3: [20, 80, 20] * 4,
        "flag": [True, False] * 6,
    }, index=[4] * 12)
    if mixed:
        X["value"] = np.arange(12)
    before = X.copy()
    sampler = sampling.SMOTENC if mixed else sampling.SMOTEN
    original = sampler.fit_resample
    calls = []

    def record(self, data, ids):
        calls.append(self.k_neighbors)
        return original(self, data, ids)

    monkeypatch.setattr(sampler, "fit_resample", record)
    columns = ["cat", 3, "flag"]
    model = wrapper(12).fit(X, [0] * 10 + [1] * 2, categorical_columns=columns)
    assert calls == [1]
    fitted = model.estimator_
    assert fitted.columns_ == columns
    assert fitted.X_.columns.equals(X.columns)
    assert list(fitted.X_["cat"].cat.categories) == ["blue", "red"]
    for column in columns:
        assert fitted.X_[column].isin(X[column]).all()
        assert fitted.X_[column].dtype == X[column].dtype or column == "cat"
    pd.testing.assert_frame_equal(X, before)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
def test_native_mixed_support_and_unseen_queries(tiny_weights, name, tensor):
    X = pd.DataFrame({"x": range(24), "cat": pd.Categorical(["a", "b", "c"] * 8)})
    query = pd.DataFrame({"x": [5, 10], "cat": pd.Categorical(["unseen", "a"])})
    if tensor:
        X = tk.TabTensor.from_pandas(X)
        query = tk.TabTensor.from_pandas(query)
    base = tk.AutoModel.from_name(
        name, task="classification", weights=tiny_weights, device="cpu", num_estimators=1,
    )
    model = wrapper(18).set_params(estimator=base)
    model.fit(X, np.repeat(["a", "b", "c"], [18, 3, 3]))
    assert model.n_synthetic_ == 6
    p = model.predict_proba(query)
    assert p.shape == (2, 3) and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1)


def test_grouped_oof_never_uses_held_out_features_or_labels(monkeypatch):
    groups = np.repeat(np.arange(6), 6)
    X = pd.DataFrame({"x": np.arange(36), "cat": pd.Categorical(groups)})
    y = np.tile([0] * 5 + [1], 6)
    y[:2] = 1
    fits = []
    original = Recorder.fit

    def record(self, X, y, **kwargs):
        fits.append(X)
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(Recorder, "fit", record)
    result = tk.oof_predict(wrapper(20), X, y, groups=groups, cv=3)
    assert len(fits) == 3
    for fold, support in enumerate(fits):
        held = result.fold_ids == fold
        assert len(support) == 20
        assert not set(groups[held]).intersection(support.cat.cat.categories)
        assert not support.cat.isin(groups[held]).any()
        prior = np.bincount(y[~held]) / (~held).sum()
        np.testing.assert_allclose(result.predictions[held], np.tile(prior, (held.sum(), 1)))


def test_disallow_nested_sampling_validation_and_invented_groups():
    from imblearn.pipeline import make_pipeline

    X = np.arange(12)[:, None]
    y = [0] * 10 + [1, 1]
    pipeline = make_pipeline(sampling.SMOTE(), LogisticRegression())
    with pytest.raises(ValueError, match="second sampler"):
        wrapper(12).set_params(estimator=pipeline, oversampling=None).fit(X, y)
    with pytest.raises(ValueError, match="cross-validation"):
        wrapper(12).set_params(estimator=CalibratedClassifierCV()).fit(X, y)

    class Grouped(Recorder):
        def fit(self, X, y, *, groups=None):
            return super().fit(X, y)

    with pytest.raises(ValueError, match="groups"):
        wrapper(12).set_params(estimator=Grouped()).fit(X, y, groups=np.arange(12))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_or_nonfinite_support(bad):
    X = np.arange(12.0)[:, None]
    X[-1] = bad
    with pytest.raises(ValueError, match="missing|finite"):
        wrapper(12).fit(X, [0] * 10 + [1, 1])


def test_nonfinite_generated_values_fail_before_fit(monkeypatch):
    original = sampling.SMOTE.fit_resample

    def corrupt(self, data, ids):
        result, labels = original(self, data, ids)
        result[-1, 0] = np.nan
        return result, labels

    monkeypatch.setattr(sampling.SMOTE, "fit_resample", corrupt)
    with pytest.raises(ValueError, match="non-finite"):
        wrapper(12).fit(np.arange(12)[:, None], [0] * 10 + [1, 1])


def test_inference_does_not_need_sampler(monkeypatch):
    X = np.arange(12)[:, None]
    model = wrapper(12).set_params(estimator=LogisticRegression())
    model.fit(X, [0] * 10 + [1, 1])
    expected = model.predict_proba(X)
    monkeypatch.setitem(sys.modules, "imblearn.over_sampling", None)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict_proba(X), expected)

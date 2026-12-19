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


@pytest.mark.parametrize("policy", [tk.KMeansContext(4), tk.QuantileContext(4)])
def test_samplers_reject_query_rows_and_misaligned_targets(policy, tiny_weights):
    X = pd.DataFrame({"x": np.arange(8)}, index=np.arange(8) + 10)
    y = pd.Series(np.arange(8.0), index=X.index)
    joint = tk.TabTensor.from_pandas(X, support_rows=5)
    model = tk.AutoModel.from_name(
        "Kumo-Small", task="regression", weights=tiny_weights, device="cpu",
        context_selector=policy, num_estimators=1,
    )
    for fit in (model.fit, lambda x, y: policy.fit(x, y, task="regression")):
        with pytest.raises(ValueError, match="query rows"):
            fit(joint, y)
        for table in (X, joint[:5]):
            with pytest.raises(ValueError, match="index"):
                fit(table, y.iloc[: len(table)][::-1])
    rows = policy.fit(joint[:5], y[:5], task="regression").select()
    np.testing.assert_array_equal(model.fit(joint[:5], y[:5]).context_indices_, rows)
    # An internal RangeIndex on converted arrays is not a user-supplied row ID.
    expected = policy.fit(X.to_numpy(), y, task="regression").select()
    np.testing.assert_array_equal(model.fit(X.to_numpy(), y).context_indices_, expected)
    with pytest.raises(ValueError, match="query rows"):
        policy(joint, y, task="regression", seed=0)


def test_influence_does_not_train_on_declared_queries():
    X = pd.DataFrame({"x": range(6)}, index=range(10, 16))
    joint = tk.TabTensor.from_pandas(X, support_rows=4)
    y = pd.Series(np.arange(6.0), index=X.index)
    with pytest.raises(ValueError, match="query rows"):
        tk.context_influence(DummyRegressor(), joint, y, X[:1])
    with pytest.raises(ValueError, match="index"):
        tk.context_influence(DummyRegressor(), joint[:4], y.iloc[:4][::-1], X[:1])


def test_tensor_removal_drops_held_out_vocabulary():
    class VocabularyProbe(DummyRegressor):
        def fit(self, X, y):
            column = X.to_pandas()["c"]
            assert set(column.cat.categories) == set(column)
            return super().fit(X, y)

    X = tk.TabTensor.from_pandas(pd.DataFrame({"c": pd.Categorical(list("abcd"))}))
    values = tk.context_influence(VocabularyProbe(), X[:3], [0, 1, 2], X[3:])
    np.testing.assert_allclose(values.change, [0.5, 0, -0.5])
    assert len(X.to_pandas().c.cat.categories) == 4


def test_influence_keeps_target_metadata_and_isolates_fit_options():
    class MetadataProbe(DummyRegressor):
        def fit(self, X, y, *, categorical_columns):
            assert y.name == "outcome" and y.index.equals(X.index)
            assert categorical_columns == ["a"]
            categorical_columns.clear()
            return super().fit(X, y)

    X = pd.DataFrame({"a": list("abc")}, index=[8, 4, 9])
    y = pd.Series([2, 3, 4], name="outcome", index=X.index)
    columns = ["a"]
    result = tk.context_influence(
        MetadataProbe(), X, y, X.iloc[:1], categorical_columns=columns
    )
    assert columns == ["a"]
    np.testing.assert_allclose(result.change, [0.5, 0, -0.5])


def test_influence_rejects_changing_class_order():
    class ChangingOrder(DummyClassifier):
        def predict_proba(self, X):
            result = super().predict_proba(X)
            self.classes_ = self.classes_[::-1]
            return result[:, ::-1]

    X = np.arange(6)[:, None]
    with pytest.raises(ValueError, match="class order"):
        tk.context_influence(ChangingOrder(), X, [0, 1, 0, 1, 0, 0], X[:1])


def test_influence_rejects_duplicate_class_metadata():
    class DuplicateLabels(DummyClassifier):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ = np.array([0, 1, 1])
            return self

    X = np.arange(4)[:, None]
    with pytest.raises(ValueError, match="distinct label"):
        tk.context_influence(DuplicateLabels(), X, [0, 1, 0, 1], X[:1])


@pytest.mark.parametrize("policy", [tk.KMeansContext(8), tk.QuantileContext(8)])
def test_oof_sampling_is_fitted_inside_each_group_split(tiny_weights, monkeypatch, policy):
    from tabkit.inference import runtime

    X = pd.DataFrame({"x": np.arange(24.0)}, index=np.arange(24) + 70)
    y = pd.Series(np.arange(24.0) ** 2, index=X.index)
    groups = np.repeat(np.arange(6), 4)
    model = tk.AutoModel.from_name(
        "Kumo-Small", task="regression", weights=tiny_weights, device="cpu",
        context_selector=policy, num_estimators=1, seed=3,
    )
    seen = []
    select = runtime.select_context

    def record(selector, frame, labels, **kwargs):
        support, targets, positions = select(selector, frame, labels, **kwargs)
        seen.append((frame.index, support.index, targets))
        return support, targets, positions

    monkeypatch.setattr(runtime, "select_context", record)
    out = tk.oof_predict(model, X, y, cv=3, groups=groups, refit=False)
    assert len(seen) == 3
    for fold, (candidates, support, targets) in enumerate(seen):
        keep = out.fold_ids != fold
        assert candidates.equals(X.index[keep])
        rows = policy.fit(X[keep], y[keep], task="regression", seed=3).select()
        assert support.equals(X.index[keep][rows])
        np.testing.assert_array_equal(targets, y.loc[support])
        assert not set(groups[keep]).intersection(groups[~keep])


@pytest.mark.parametrize("policy", [tk.KMeansContext(12), tk.QuantileContext(12)])
def test_full_budget_keeps_only_training_categories(policy):
    from tabkit.selection import select_context

    frame = pd.DataFrame({"kind": pd.Categorical(["a", "a", "b", "held-out"])})
    for train in (frame[:3], tk.TabTensor.from_pandas(frame)[:3]):
        support, _, _ = select_context(
            policy, train, np.arange(3), task="regression", seed=1
        )
        if isinstance(support, tk.TabTensor):
            support = support.to_pandas()
        assert support.kind.cat.categories.tolist() == ["a", "b"]
    assert "held-out" in frame.kind.cat.categories


def test_influence_does_not_reuse_frozen_estimator():
    frozen = pytest.importorskip("sklearn.frozen")
    X = np.arange(12.0)[:, None]
    model = frozen.FrozenEstimator(LinearRegression().fit(X, X.ravel()))
    with pytest.raises(ValueError, match="fresh clone"):
        tk.context_influence(model, X, X.ravel(), X[:2], positions=[0])


@pytest.mark.parametrize("nested", [False, True])
def test_influence_refuses_selectors_inside_ensemble_members(tiny_classifier, nested):
    X = np.arange(48.0).reshape(24, 2)
    member = tiny_classifier.set_params(context_selector=tk.KMeansContext(6))
    if nested:
        member = make_pipeline(StandardScaler(), member)
    ensemble = tk.OOFClassifierEnsemble([member, DummyClassifier()], cv=2)
    with pytest.raises(ValueError, match="context_selector"):
        tk.context_influence(ensemble, X, np.arange(24) % 2, X[:1], positions=[1])


@pytest.mark.parametrize("scale", [1e-220, 1e220, 1e308])
def test_kmeans_preserves_separation_under_extreme_unit_changes(scale):
    X = np.repeat([[-1.0], [1.0]], 24, axis=0)
    y = np.arange(len(X))
    policy = tk.KMeansContext(2, seed=7)
    expected = policy.fit(X, y, task="regression").select()
    with np.errstate(invalid="raise", over="raise"):
        rows = policy.fit(X * scale, y, task="regression").select()
    np.testing.assert_array_equal(rows, expected)


def test_influence_keeps_group_boundaries_during_nested_calibration():
    class CheckGroups:
        def split(self, X, y, groups=None):
            from sklearn.model_selection import GroupKFold

            assert groups is not None
            np.testing.assert_array_equal(groups, X.index // 4)
            yield from GroupKFold(3).split(X, y, groups)

    X = pd.DataFrame({"x": np.arange(24.0)}, index=np.arange(24) + 100)
    y = np.arange(24) % 2
    groups = pd.Series(X.index // 4, index=X.index)
    model = tk.CalibratedClassifier(DummyClassifier(), cv=CheckGroups())
    out = tk.context_influence(model, X, y, X[:2], groups=groups, positions=[4, 0])
    assert len(out) == 4 and np.isfinite(out.change).all()
    for pos in [4, 0]:
        keep = np.arange(len(y)) != pos
        reduced = clone(model).fit(X[keep], y[keep], groups=groups[keep])
        expected = reduced.predict_proba(X[:2])[:, 1]
        np.testing.assert_allclose(out.prediction[out.context_position == pos], expected)
    with pytest.raises(ValueError, match="index"):
        tk.context_influence(model, X, y, X[:1], groups=groups[::-1])


def test_influence_rejects_invalid_or_unused_groups():
    X = np.arange(12)[:, None]
    y = np.arange(12) % 2
    model = tk.CalibratedClassifier(DummyClassifier(), cv=2)
    for bad in [np.arange(11), [0] * 11 + [None], np.ones((12, 1))]:
        with pytest.raises(ValueError, match="group"):
            tk.context_influence(model, X, y, X[:1], groups=bad)
    with pytest.raises(TypeError, match="groups"):
        tk.context_influence(DummyClassifier(), X, y, X[:1], groups=np.arange(12))


def test_influence_detects_reordered_tensor_queries():
    class Reordered(DummyRegressor):
        def predict(self, X):
            return pd.Series([1.0, 2.0], index=X.index[::-1])

    query = tk.TabTensor.from_pandas(pd.DataFrame({"a": [2, 1]}, index=[69, 122]))
    with pytest.raises(ValueError, match="index"):
        tk.context_influence(Reordered(), np.arange(3)[:, None], [1, 2, 3], query)


def test_grouped_influence_for_oof_ensemble_matches_manual_deletion():
    X = np.arange(24.0)[:, None]
    y = np.cos(X[:, 0])
    groups = np.arange(len(y)) // 4
    model = tk.OOFRegressorEnsemble([LinearRegression(), DummyRegressor()], cv=3)
    out = tk.context_influence(model, X, y, X[:3], positions=[5], groups=groups)
    keep = np.arange(len(y)) != 5
    baseline = clone(model).fit(X, y, groups=groups).predict(X[:3])
    reduced = clone(model).fit(X[keep], y[keep], groups=groups[keep]).predict(X[:3])
    np.testing.assert_allclose(out.change, reduced - baseline)
    assert not hasattr(model, "estimators_")

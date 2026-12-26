import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline

import tabkit as tk
from benchmarks._common import imputation_summary
from benchmarks.order_audit import run_order_audit


class FirstColumn(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.first_ = y[0]
        return self

    def predict(self, X):
        return np.asarray(X)[:, 0]


class ByAppearance(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = pd.unique(y)
        return self

    def predict_proba(self, X):
        p = X["score"]
        # Both fit order and labeled output order can differ between calls.
        return pd.DataFrame({"a": 1 - p, "b": p})[self.classes_[::-1]]


def test_refit_on_raw_rows_within_groups_and_restore_query_order(tmp_path):
    observations = []

    class Features(TransformerMixin, BaseEstimator):
        def fit(self, X, y):
            assert not hasattr(self, "seen_")
            self.seen_ = True
            np.testing.assert_array_equal(X.value * 2, y)
            assert X.value.max() <= 4
            assert isinstance(X.key.dtype, pd.CategoricalDtype)
            observations.append([list(X.value), list(X.columns)])
            return self

        def transform(self, X):
            if X.value.min() > 4:
                assert observations[-1][1] == list(X.columns)
                observations[-1].append(list(X.value))
            values = X[["value"]].copy()
            X["value"] = -1
            return values

    raw = pd.DataFrame({
        "value": np.arange(1, 9),
        "key": pd.Categorical(["a", "b"] * 4),
        "unused": [np.nan, 1, 2, 3] * 2,
    }, index=[8, 8, 2, 5] * 2)
    saved = raw.copy()
    model = make_pipeline(Features(), FirstColumn(), memory=str(tmp_path))
    groups = raw.key.iloc[:4]
    report = tk.audit_prediction_order(
        model, raw.iloc[:4], raw.value.iloc[:4] * 2, raw.iloc[4:, ::-1],
        groups=groups, query_groups=groups, repeats=1,
    )
    assert report["status"] == "stable"
    assert report["train_missing_fraction"] == pytest.approx(1 / 12)
    assert report["query_missing_fraction"] == pytest.approx(1 / 12)
    base, control, train, query, columns, joint, final = observations
    assert final == base
    assert base == control == [[1, 2, 3, 4], list(raw.columns), [5, 6, 7, 8]]
    assert train == [[3, 4, 1, 2], base[1], base[2]]
    assert query == [base[0], base[1], [7, 8, 5, 6]]
    assert columns[1] != base[1] and joint == [train[0], columns[1], query[2]]
    assert not hasattr(model[0], "seen_")
    assert model.memory == str(tmp_path) and not list(tmp_path.iterdir())
    pd.testing.assert_frame_equal(raw, saved)


def test_aligned_probabilities_and_zero_changes_despite_reversed_class_order():
    X = pd.DataFrame({"score": [0.1, 0.9], "other": [1, 2]})
    result = tk.audit_prediction_order(ByAppearance(), X, ["a", "b"], X)
    assert result["status"] == "stable"
    assert all(
        check["max_abs_change"] == check["argmax_flip_fraction"] == 0
        for runs in result["checks"].values() for check in runs
    )


def test_order_sensitive_features_and_repeatability():
    class Position(TransformerMixin, BaseEstimator):
        def fit(self, X, y):
            self.offset_ = y[0]
            return self

        def transform(self, X):
            return (self.offset_ + np.arange(len(X)))[:, None]

    X = np.arange(16).reshape(8, 2)
    args = (make_pipeline(Position(), FirstColumn()), X[:2], [0, 4], X[2:])
    result = tk.audit_prediction_order(*args, repeats=4, seed=8)
    assert result == tk.audit_prediction_order(*args, repeats=4, seed=8)
    assert result["status"] == "sensitive"
    assert all(r["flagged"] for r in result["checks"]["query_rows"])
    assert not any(r["flagged"] for r in result["checks"]["columns"])
    assert result["checks"]["train_rows"][0]["mean_abs_change"] == 4.0


def test_column_only_sensitivity_and_tolerance():
    args = (FirstColumn(), [[1, 2], [3, 4]], [0, 1], [[0, 1], [2, 2]])
    result = tk.audit_prediction_order(*args, repeats=1)
    assert result["status"] == "sensitive"
    assert result["checks"]["columns"][0]["changed_fraction"] == 0.5
    assert result["checks"]["train_rows"][0]["max_abs_change"] == 0
    assert tk.audit_prediction_order(*args, atol=1)["status"] == "stable"


def test_argmax_flip_inside_numeric_tolerance():
    class Close(ByAppearance):
        def predict_proba(self, X):
            return np.asarray(X)[:, :2]

    X = np.array([[0.5000001, 0.4999999], [0.5, 0.5]])
    result = tk.audit_prediction_order(Close(), X, [0, 1], X, repeats=1)
    change = result["checks"]["columns"][0]
    assert change["argmax_flip_fraction"] == 0.5
    assert change["changed_fraction"] == 0 and change["flagged"]
    assert "columns" in result["flip_only"]
    assert result["flagged_repeats"]["columns"] == 1


def test_remap_categorical_positions_and_fit_groups():
    received = []

    class Category(FirstColumn):
        def fit(self, X, y, *, categorical_columns, groups):
            self.position_, = categorical_columns
            np.testing.assert_array_equal(X[:, self.position_], y)
            np.testing.assert_array_equal(y // 2, groups)
            received.append(self.position_)
            return self

        def predict(self, X):
            return X[:, self.position_]

    X = np.array([[0, 10], [1, 13], [2, 11], [3, 15]])
    result = tk.audit_prediction_order(
        Category(), X, X[:, 0], X, groups=[0, 0, 1, 1], categorical_columns=[0], repeats=2
    )
    assert result["status"] == "stable" and set(received) == {0, 1}
    with pytest.raises(TypeError, match="categorical_columns"):
        tk.audit_prediction_order(FirstColumn(), X, X[:, 0], X, categorical_columns=[0])


def test_control_drift_is_inconclusive():
    calls = []

    class Drifting(FirstColumn):
        def predict(self, X):
            calls.append(None)
            return np.full(len(X), len(calls))

    result = tk.audit_prediction_order(Drifting(), [[1], [2]], [0, 1], [[3]])
    assert result["control"]["flagged"] and result["status"] == "unstable"
    assert result["skipped_axes"] == ["query_rows", "columns"]
    assert list(result["checks"]) == ["train_rows"]


@pytest.mark.parametrize("X", [
    pd.DataFrame({"event_timestamp": [100, 200]}),
    pd.DataFrame({"eventTimestamp": [100, 200]}),
    pd.DataFrame({"x": [date(2025, 1, 1), None]}),
    pd.DataFrame({"x": ["2025-10-01T00:00:00", "2025-11-01T00:00:00"]}),
    pd.DataFrame({"x": pd.date_range("2024", periods=2, tz="UTC")}),
    pd.DataFrame({"x": [1, 2]}, index=pd.date_range("2024", periods=2)),
    pd.DataFrame({"x": [1, 2]}, index=pd.MultiIndex.from_product([[1], pd.date_range("2024", periods=2)])),
])
def test_automatic_timestamp_skip_before_fit(X):
    result = tk.audit_prediction_order(object(), X, [0, 1], X)
    assert result["reason"] == "timestamp_detected" and not result["checks"]


def test_declared_temporal_and_immovable_tasks_are_not_passes():
    result = tk.audit_prediction_order(object(), [[1], [2]], [0, 1], [[3]], temporal=True)
    assert result["status"] == "skipped" and result["reason"] == "temporal_task"
    result = tk.audit_prediction_order(FirstColumn(), [[1], [2]], [0, 1], [[3]], groups=[1, 2])
    assert result["status"] == "skipped" and result["reason"] == "no_permutable_axis"


def test_timestamp_only_in_late_query_rows_and_explicit_override():
    train = pd.DataFrame({"x": [0, 1]})
    query = pd.DataFrame({"x": [None] * 128 + ["2025-01-01"]})
    result = tk.audit_prediction_order(object(), train, [0, 1], query)
    assert result["reason"] == "timestamp_detected"
    X = train.rename(columns={"x": "year"})
    assert tk.audit_prediction_order(FirstColumn(), X, [0, 1], X, temporal=False)["status"] == "stable"


def test_joint_table_boundary_and_positional_group_alignment():
    X = tk.TabTensor.from_pandas(pd.DataFrame({"x": [1, 2, 3]}), support_rows=2)
    with pytest.raises(ValueError, match="query rows"):
        tk.audit_prediction_order(FirstColumn(), X, [1, 2, 3], X[2:])
    with pytest.raises(ValueError, match="support rows"):
        tk.audit_prediction_order(FirstColumn(), X[:2], [1, 2], X)
    result = tk.audit_prediction_order(FirstColumn(), X[:2], [1, 2], X[2:])
    assert result["status"] == "stable"
    with pytest.raises(ValueError, match="index"):
        tk.audit_prediction_order(
            FirstColumn(), [[1], [2]], pd.Series([1, 2]), [[3]], groups=pd.Series([1, 1], index=[1, 0])
        )


def test_reject_shared_fitted_clones_and_wrong_estimator_kind():
    from sklearn.cluster import KMeans

    class Frozen(BaseEstimator):
        def fit(self, X, y):
            return self

        def __sklearn_clone__(self):
            return self

    with pytest.raises(ValueError, match="fresh clone"):
        tk.audit_prediction_order(Frozen(), [[1], [2]], [0, 1], [[3]])
    with pytest.raises(TypeError, match="classifier or regressor"):
        tk.audit_prediction_order(KMeans(), [[1], [2]], [0, 1], [[3]])


@pytest.mark.parametrize("options", [
    {"seed": -1}, {"repeats": True}, {"repeats": 0}, {"rtol": -1}, {"atol": np.nan},
    {"temporal": "False"}, {"groups": [0, None]}, {"query_groups": [1]},
    {"groups": pd.Series([0, 1], index=[1, 0])},
])
def test_invalid_arguments(options):
    X = pd.DataFrame({"x": [1, 2]})
    with pytest.raises((ValueError, TypeError)):
        tk.audit_prediction_order(FirstColumn(), X, [0, 1], X, **options)


def test_invalid_rows_and_schema():
    X = pd.DataFrame({"x": [1, 2], "z": [3, 4]})
    with pytest.raises(ValueError, match="index"):
        tk.audit_prediction_order(FirstColumn(), X, pd.Series([1, 2], index=[1, 0]), X)
    for query in (X.iloc[:0], X[["x"]], X.to_numpy(), X.rename(columns={"z": "x"})):
        with pytest.raises(ValueError):
            tk.audit_prediction_order(FirstColumn(), X, [1, 2], query)
    with pytest.raises(ValueError, match="masked"):
        tk.audit_prediction_order(FirstColumn(), X, np.ma.array([1, 2], mask=[0, 1]), X)


@pytest.mark.parametrize("invalid", [
    np.array([1, np.nan]), np.ma.array([1, 2], mask=[1, 0]),
    np.zeros((2, 1)), pd.Series([1, 2], index=[1, 0]),
])
def test_invalid_prediction_cannot_pass(invalid):
    class Invalid(FirstColumn):
        def predict(self, X):
            return invalid

    X = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(ValueError):
        tk.audit_prediction_order(Invalid(), X, [0, 1], X)


def test_native_estimator_is_not_fitted_in_place(tiny_classifier):
    X = np.random.default_rng(1).normal(size=(12, 3))
    result = tk.audit_prediction_order(tiny_classifier, X[:8], [0, 1] * 4, X[8:], repeats=1)
    assert set(result["checks"]) == {"train_rows", "query_rows", "columns", "joint"}
    assert result["task"] == "classifier" and tiny_classifier.backend_ is None
    json.dumps(result, allow_nan=False)


def test_batch_reports_failures_separately_from_replacements(tmp_path):
    def load(name):
        if name == "broken":
            raise ValueError("private details")
        model = LogisticRegression() if name == "binary" else LinearRegression()
        return dict(estimator=model, X=[[1], [2]], y=[0, 1], X_query=[[3]], temporal=name == "time")

    out = tmp_path / "results"
    with pytest.raises(RuntimeError, match="1 failed"):
        run_order_audit(["broken", "binary", "time", "regression"], load, version="v3", output=out)
    content = (out / "order_audit.json").read_text()
    report = json.loads(content)
    assert "private details" not in content
    assert report["version"] == "v3" and report["tabkit"] == tk.__version__
    assert report["failed"] == {"broken": "ValueError"} and report["skipped"] == ["time"]
    assert report["imputed_splits"] == report["imputed_fraction"] == 0
    assert report["expected_splits"] == 4 and report["results"]["binary"]["status"] == "stable"
    assert imputation_summary(4, 1)["imputed_fraction"] == 0.25
    assert imputation_summary(0)["imputed_fraction"] is None
    with pytest.raises(ValueError):
        imputation_summary(2, 3)
    with pytest.raises(FileExistsError):
        run_order_audit(["other"], load, version="v4", output=out)
    result = run_order_audit(["binary"], load, version="v4", output=tmp_path / "ok")
    assert result["flagged"] == [] and not result["failed"]


@pytest.mark.parametrize("names, version", [([], "v1"), (["x", "x"], "v1"), (["x"], " ")])
def test_invalid_batches_create_no_reports(names, version, tmp_path):
    with pytest.raises(ValueError):
        run_order_audit(names, None, version=version, output=tmp_path / "invalid")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("seed", range(8))
def test_single_draw_moves_every_possible_position_within_each_group(seed):
    seen = []

    class Recorder(FirstColumn):
        def fit(self, X, y):
            seen.append((X.index.tolist(), X.id.to_numpy(), X.columns.to_numpy()))
            return self

        def predict(self, X):
            return X.id

    X = pd.DataFrame({"id": np.arange(9), "a": 1, "b": 2, "c": 3, "d": 4})
    groups = np.array([1, 0, 1, 2, 1, 1, 0, 1, 1])
    tk.audit_prediction_order(Recorder(), X, X.id, X, groups=groups, repeats=1, seed=seed)
    moved = seen[2][1]
    np.testing.assert_array_equal(groups[moved], groups)
    np.testing.assert_array_equal(moved != X.id, groups != 2)
    assert np.all(seen[4][2] != X.columns)


def test_late_refit_drift_is_not_order_sensitivity():
    calls = []

    class Late(FirstColumn):
        def predict(self, X):
            calls.append(None)
            return np.full(len(X), float(len(calls) > 2))

    result = tk.audit_prediction_order(Late(), [[1], [2]], [1, 2], [[3], [4]], repeats=1)
    assert result["status"] == "unstable"
    assert result["final_control"]["flagged"] and not result["control"]["flagged"]

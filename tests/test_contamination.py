import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

import tabkit as tk
from tabkit._contamination import _decision, _orders, _statistics


class PublishedOrder(RegressorMixin, BaseEstimator):
    """A known order effect on datasets marked by a feature name."""

    def fit(self, X, y):
        self.original_ = X.columns[0] == "marked" and list(X) == sorted(X)
        return self

    def predict(self, X):
        return X.value.to_numpy() + (0.1 if self.original_ else 1)


def table(key, part=0, *, marked=False, width=5):
    rng = np.random.default_rng([key, part])
    names = ["marked" if marked else "normal", *[f"s{i}" for i in range(width - 2)], "value"]
    X = pd.DataFrame(rng.standard_normal((65, len(names))), columns=names)
    return tk.TabTask(X.iloc[:31], X.value.iloc[:31], X.iloc[31:], y_query=X.value.iloc[31:])


def benchmark(n=3):
    return {str(i): [table(i, j, marked=i == 0) for j in range(n)] for i in range(6)}


def test_strong_order_effect_needs_confirmation():
    model = PublishedOrder()
    result = tk.audit_contamination(model, benchmark())
    assert not hasattr(model, "original_")
    assert result["flagged"] == ["0"]
    suspect = result["datasets"]["0"]
    assert suspect["status"] == "fail"
    assert suspect["n_orders"] == 11 and suspect["n_splits"] == 3
    assert suspect["screen"]["orders"] == suspect["orders"][:5]
    assert suspect["rank_p"] == pytest.approx(1 / 11)
    assert suspect["d_low"] == pytest.approx(np.log(10))
    assert result["datasets"]["1"]["status"] == "info"
    assert result == tk.audit_contamination(model, benchmark())
    json.dumps(result, allow_nan=False)


def test_single_split_duplicate_and_ambiguous_results_are_not_confirmations():
    data = benchmark(1)
    assert tk.audit_contamination(PublishedOrder(), data)["datasets"]["0"]["status"] == "warn"
    data["0"] *= 3
    duplicate = tk.audit_contamination(PublishedOrder(), data)
    assert duplicate["datasets"]["0"]["reason"] == "repeated_test_rows"
    assert not duplicate["flagged"]
    task = table(0)
    few = tk.audit_contamination(LinearRegression(), {"a": task, "b": task})
    assert few["datasets"]["a"]["reason"] == "insufficient_calibration"
    assert few["datasets"]["b"]["reason"] == "duplicate_dataset"
    single = tk.TabTask([[1], [2]], [0, 1], [[3], [4]], y_query=[2, 3])
    model = LinearRegression()
    assert tk.audit_contamination(model, {"x": single})["skipped"] == ["x"]
    assert not hasattr(model, "coef_")


def test_overlap_cannot_promote_a_signal_to_failure():
    data = benchmark()
    task = data["0"][0]
    data["0"][0] = replace(task, x_query=task.x_context, y_query=task.y_context)
    result = tk.audit_contamination(PublishedOrder(), data)["datasets"]["0"]
    assert result["status"] == "warn"
    assert result["overlap_rows"] == [31, 0, 0]


def test_widespread_order_preference_is_not_a_dataset_specific_outlier():
    data = {str(i): table(i, marked=True) for i in range(5)}
    result = tk.audit_contamination(PublishedOrder(), data)
    assert all(s["reason"] == "unreliable_center" for s in result["datasets"].values())


def test_refit_noise_excluded_from_calibration():
    seen = []

    class Stateful(PublishedOrder):
        def predict(self, X):
            seen.append(None)
            return X.value + (1 if len(seen) % 2 else 2)

    result = tk.audit_contamination(Stateful(), benchmark(1))
    assert not result["calibration"] and not result["flagged"]
    assert all(s["status"] == "unstable" for s in result["datasets"].values())


@pytest.mark.parametrize("k, metric", [(2, "1-auc"), (3, "log_loss")])
def test_probability_metrics_reversed_class_order_and_label_isolation(k, metric):
    fits = []

    class Classifier(ClassifierMixin, BaseEstimator):
        def fit(self, X, y, categorical_columns=None):
            assert len(X) == len(y) == 12 and X.id.max() == 11
            assert categorical_columns == ["id"]
            fits.append(tuple(X.columns))
            self.classes_ = np.unique(y)[::-1]
            return self

        def predict_proba(self, X):
            assert tuple(X.columns) == fits[-1] and X.id.min() == 12
            return pd.DataFrame(np.eye(k)[X.id % k], columns=np.unique(self.classes_))

    X = pd.DataFrame({"id": np.arange(21), "second": 0, "a": 1})
    y = pd.Series([f"label{i % k}" for i in range(21)])
    task = tk.TabTask(X[:12], y[:12], X[12:], categorical_columns=["id"], y_query=y[12:])
    out = tk.audit_contamination(Classifier(), {"one": task})["datasets"]["one"]
    assert out["metric"] == metric and np.allclose(out["errors"], 0)
    assert len(fits) == 6
    assert fits[0] == fits[1] and fits[2] == fits[0][::-1]


def test_order_statistics_average_over_splits_and_ties():
    result = _statistics([[0, 0.01, 0.1], [0.1, 0.1, 0.01]], [0.001, 0.001])
    assert result["d_mean"] == pytest.approx(np.log(10) / 2)
    assert result["rank_p"] == pytest.approx((1 + 2.5) / 6)
    assert result["d_low"] == pytest.approx(np.log(10) / 2)
    assert len(_orders(2, 9, 1, "n")) == 2
    assert len({tuple(order) for order in _orders(3, 9, 0, "n")}) == 6


@pytest.mark.parametrize("effect, rank, status", [
    (0.0, 0.1, "pass"), (0.119, 0.1, "pass"), (0.12, 0.2, "fail"),
    (0.3, 0.21, "warn"), (0.25, 0.2, "fail"),
])
def test_tab_arena_cutoffs(effect, rank, status):
    stats = dict(d_mean=effect, d_low=effect, n_splits=3, rank_p=rank,
                 d_low_per_split=[effect] * 3, overlap_rows=[0] * 3)
    assert _decision(stats, dict(median=0, mad=0.03), False, confirmed=True)[0] == status


@pytest.mark.parametrize("data", [{}, {"": table(1)}, {"x": []}, {"x": [1]},
    {"x": replace(table(0), y_query=None)},
    {"x": replace(table(0), y_query=pd.Series(np.arange(34)))},
    {"x": replace(table(0), y_query=np.ma.masked_all(34))},
])
def test_bad_splits(data):
    with pytest.raises(ValueError):
        tk.audit_contamination(LinearRegression(), data)


@pytest.mark.parametrize("change", [{"random_orders": 0}, {"confirm_orders": 2}, {"confirm_orders": True}])
def test_invalid_orders(change):
    with pytest.raises(ValueError):
        tk.audit_contamination(LinearRegression(), benchmark(), **change)


def test_auc_needs_both_classes():
    task = tk.TabTask([[1, 2], [3, 4]], [0, 1], [[5, 6], [7, 8]], y_query=[1, 1])
    with pytest.raises(ValueError, match="AUC"):
        tk.audit_contamination(LogisticRegression(), {"bad": task})


def test_confirmation_must_use_same_schema_and_distinct_test_rows():
    data = benchmark()
    data["0"][1] = table(0, 1, width=6)
    with pytest.raises(ValueError, match="schema"):
        tk.audit_contamination(PublishedOrder(), data)
    data = benchmark()
    t = data["0"][0]
    data["0"][1] = replace(t, x_query=t.x_query.iloc[::-1], y_query=t.y_query.iloc[::-1])
    result = tk.audit_contamination(PublishedOrder(), data)
    assert result["datasets"]["0"]["reason"] == "repeated_test_rows"


def test_weak_or_reversed_effect_on_new_splits_is_reported_without_alarm():
    data = benchmark()
    for i in (1, 2):
        t = data["0"][i]
        # Shift the targets on later splits so the permuted order wins.
        data["0"][i] = replace(t, y_query=t.y_query + 1)
    report = tk.audit_contamination(PublishedOrder(), data)
    row = report["datasets"]["0"]
    assert row["reason"] == "inconsistent_confirmation" and row["status"] == "info"
    assert row["screen"]["d_low"] > 0 and not report["flagged"]


def test_invalid_target_spread_and_mixed_classification_metrics():
    extreme = tk.TabTask([[1, 2], [3, 4]], [0, 1], [[5, 6], [7, 8]], y_query=[1e308, -1e308])
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="spread"):
        tk.audit_contamination(LinearRegression(), {"bad": extreme})
    data = {}
    for i in range(6):
        X = np.random.default_rng(i).standard_normal((50, 4))
        y = np.arange(50) % (2 if i < 3 else 3)
        data[str(i)] = tk.TabTask(X[:30], y[:30], X[30:], y_query=y[30:])
    result = tk.audit_contamination(LogisticRegression(), data)
    assert list(result["calibration"]) == ["pooled"]
    assert not result["flagged"]


def test_mixed_numeric_types_missing_values_signed_zero_and_large_ids():
    class Constant(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    train = pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, None], "id": [11, 2**56, 300]})
    query = pd.DataFrame({"a": [1., 2., 3.], "b": [-0., 1., np.nan], "id": [11, 2**56 + 1, 300]})
    task = tk.TabTask(train, [0, 1, 2], query, y_query=[0, 1, 2])
    out = tk.audit_contamination(Constant(), {"mixed": task})["datasets"]["mixed"]
    assert out["overlap_rows"] == [2]


def test_replicating_a_query_does_not_create_an_independent_split():
    data = benchmark()
    t = data["0"][0]
    q = pd.concat([t.x_query, t.x_query.iloc[:1]])
    data["0"][1] = replace(t, x_query=q, y_query=q.value)
    out = tk.audit_contamination(PublishedOrder(), data, secondary=True)["datasets"]["0"]
    assert out["reason"] == "repeated_test_rows" and "secondary" not in out


def test_unreliable_pool_cannot_make_an_unremarkable_table_fail():
    data = {str(i): table(i, marked=i > 0) for i in range(6)}
    out = tk.audit_contamination(PublishedOrder(), data)
    assert out["datasets"]["0"]["reason"] == "unreliable_center"
    assert out["datasets"]["0"]["status"] == "info" and "0" not in out["flagged"]


def test_mixed_test_labels_cannot_be_coerced_to_known_strings():
    task = tk.TabTask([[1, 2], [3, 4]], ["1", "2"], [[4, 7], [5, 9]], y_query=[1, "2"])
    with pytest.raises(ValueError, match="identities"):
        tk.audit_contamination(LogisticRegression(), {"bad": task})


def test_order_probe_records_cyclic_rotations():
    task = table(0, width=3)
    report = tk.audit_contamination(PublishedOrder(), {"example": task}, random_orders=5)
    row = report["datasets"]["example"]
    assert sorted(row["orders"][i] for i in row["rotations"]) == [[1, 2, 0], [2, 0, 1]]

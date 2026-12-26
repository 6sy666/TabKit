import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

import tabkit as tk


def task(seed=0, rows=60):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows + 60, 4))
    y = rng.normal(size=len(X))
    return tk.TabTask(X[:60], y[:60], X[60:], y_query=y[60:])


def inspect(model, split, **kwargs):
    result = tk.audit_contamination(model, {"test": split}, secondary=True, **kwargs)
    json.dumps(result, allow_nan=False)
    return result["datasets"]["test"]


def test_order_independent_lookup_triggers_only_a_warning():
    t = task()
    answers = {tuple(sorted(r)): v for r, v in zip(t.x_query, t.y_query, strict=True)}

    class Lookup(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.array([answers.get(tuple(sorted(row)), 0) for row in X])

    data = {str(i): task(i) for i in range(6)}
    order = tk.audit_contamination(Lookup(), data)
    assert not order["flagged"]
    assert "secondary" not in order["datasets"]["0"]
    report = tk.audit_contamination(Lookup(), data, secondary=True)
    assert report["flagged"] == ["0"]
    row = report["datasets"]["0"]
    assert row["order_reason"] == "order_probe_has_low_power"
    assert row["status"] == "warn" and row["reason"] == "secondary_signals"
    assert row["signals"] == ["labels", "shuffled", "jitter"]
    assert row["secondary"]["shuffled"]["scores"] == [1.0] * 5
    assert row["secondary"]["labels"]["corr_original"] == pytest.approx(1)
    assert all(r["flagged"] for r in row["secondary"]["jitter"]["runs"])


@pytest.mark.parametrize("counts", [(33, 27), (20, 20, 20), (116, 2, 2)])
def test_class_mapping_and_retention_with_a_dominant_class(counts):
    t = task(rows=sum(counts))
    classes = np.array(["red", "blue", "pink"])[:len(counts)]
    y = np.repeat(classes, counts)
    t = replace(t, y_context=np.resize(classes[::-1], len(t.x_context)), y_query=y)
    answers = {tuple(sorted(r)): v for r, v in zip(t.x_query, y, strict=True)}

    class Lookup(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = pd.unique(y)
            return self

        def predict_proba(self, X):
            labels = [answers.get(tuple(sorted(row)), classes[0]) for row in X]
            return np.equal.outer(labels, self.classes_).astype(float)

    model = Lookup()
    result = inspect(model, t)
    assert result["status"] == "warn" and not hasattr(model, "classes_")
    assert result["order_status"] == "skipped"
    checks = result["secondary"]
    assert checks["labels"]["acc_follow"] == 0 and checks["labels"]["acc_original"] == 1
    assert checks["shuffled"]["retained"] == pytest.approx(1)
    if len(counts) == 2:
        assert checks["shuffled"]["metric"] == "auc"
    if counts[0] == 116:
        assert checks["shuffled"]["metric"] == checks["labels"]["metric"] == "balanced_accuracy"


def test_only_one_behavioral_signal_is_reported_separately():
    # A position-dependent rule can have positive correlation by chance while
    # doing worse than the target mean. Negating training labels has no effect.
    class Fixed(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            return self

        def predict(self, X):
            return 20 * X[:, 0]

    t = task()
    out = inspect(Fixed(), replace(t, y_query=t.x_query[:, 0]))
    assert out["signals"] == ["labels"] and out["status"] == "info"
    assert out["secondary"]["shuffled"]["retained"] is None
    assert out["reason"] == "isolated_secondary_signal"


def test_independent_jitter_keeps_training_features_and_categories():
    rng = np.random.default_rng(217)
    X = pd.DataFrame({
        "num": np.arange(100),
        "cat": pd.Categorical(["train", "second"] * 30 + ["unseen"] * 40),
        "category_id": np.arange(100) % 4,
        "binary": np.arange(100) % 2,
        "unused": np.nan,
    })
    saved = X.copy()
    y = rng.normal(size=60)
    targets = y.copy()
    fits = []
    calls = []

    class Capture(RegressorMixin, BaseEstimator):
        def fit(self, X, y, *, categorical_columns):
            assert list(categorical_columns) == ["cat", "category_id"]
            assert len(X) == 60 and X.num.max() == 59 and not X.cat.eq("unseen").any()
            fits.append(y.copy())
            y[:] = 0
            X["num"] = -1
            return self

        def predict(self, X):
            assert X.cat.eq("unseen").all()
            assert np.array_equal(X.category_id, np.arange(60, 100) % 4)
            assert np.array_equal(X.binary, np.arange(60, 100) % 2)
            calls.append(X.num.to_numpy().copy())
            X["num"] = 0
            return np.zeros(len(X))

    t = tk.TabTask(X[:60], y, X[60:], ("cat", "category_id"), y_query=np.arange(40) + 1000)
    out = inspect(Capture(), t, jitter_modes="independent")
    report = out["secondary"]["jitter"]
    assert report["status"] == "pass" and report["columns"] == 1
    assert not out["signals"]
    assert np.array_equal(fits[-7], -targets)
    for labels in fits[-6:-1]:
        assert not np.array_equal(labels, targets)
        np.testing.assert_array_equal(np.sort(labels), np.sort(targets))
    np.testing.assert_allclose(
        calls[-3], np.arange(60, 100) + np.random.default_rng(0).normal(0, X.num[:60].std() * 0.01, 40)
    )
    assert not np.array_equal(calls[-3], calls[-2])
    np.testing.assert_array_equal(calls[-1], np.arange(60, 100))
    pd.testing.assert_frame_equal(X, saved)
    np.testing.assert_array_equal(y, targets)


def test_small_constant_overlapping_and_non_numeric_tasks():
    model = DummyRegressor()
    t = task()
    for split, expected in [
        (task(rows=29), "too_few_nonoverlapping_rows"),
        (replace(t, y_query=np.ones(60)), "constant_targets"),
        (replace(t, y_context=np.ones(60)), "constant_targets"),
        (replace(t, x_query=t.x_context), "too_few_nonoverlapping_rows"),
    ]:
        out = inspect(model, split)
        assert not out["signals"]
        assert {c["reason"] for c in out["secondary"].values()} == {expected}
    split = replace(t, x_context=np.arange(60)[:, None] % 2, x_query=np.full((60, 1), 2))
    report = inspect(model, split, seed=5)
    assert report["reason"] == "one_feature"
    assert report["secondary"]["jitter"]["reason"] == "no_numeric_features"
    assert report["secondary"]["labels"]["corr_original"] == 0
    with pytest.raises(TypeError, match="secondary"):
        tk.audit_contamination(model, {"task": t}, secondary=1)


def test_remove_training_copies_before_scoring_and_check_auc_support_again():
    from sklearn.linear_model import LogisticRegression

    t = task()
    t.x_query[:3] = t.x_context[:3]
    t = replace(t, y_context=np.arange(60) % 2, y_query=np.r_[1, 1, 1, np.zeros(57)])
    result = inspect(LogisticRegression(), t)
    assert result["overlap_rows"] == [3]
    assert all(c["rows"] == 57 and c["reason"] == "constant_targets" for c in result["secondary"].values())


def test_shuffling_never_reuses_an_identical_imbalanced_context():
    t = task()
    t = replace(t, x_context=t.x_context[:2], y_context=np.array([1, 2]))
    out = inspect(DummyRegressor(), t)
    assert len(out["secondary"]["shuffled"]["scores"]) == 5


def test_large_changes_in_refits_with_equal_error_do_not_trigger_secondary_signals():
    calls = []

    class Noisy(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            return self

        def predict(self, X):
            calls.append(None)
            return np.full(len(X), (-1.0) ** len(calls))

    t = replace(task(), y_query=np.tile([-1, 1], 30))
    result = inspect(Noisy(), t)
    assert not result["signals"]
    assert {c["reason"] for c in result["secondary"].values()} == {"refit_noise"}


def test_secondary_extreme_values_fail_explicitly():
    t = task()
    tiny = replace(t, y_query=t.y_query * 1e-290)
    with pytest.raises(ValueError, match="target spread"):
        inspect(DummyRegressor(), tiny)
    with pytest.raises(ValueError, match="R²"):
        inspect(DummyRegressor(strategy="constant", constant=1e160), t)
    t.x_context[:, 0] *= 1e200
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="feature scales"):
        inspect(DummyRegressor(), t)


def test_deterministic_across_calls_and_no_single_split_confirmation():
    model = Ridge()
    t = task()
    assert inspect(model, t) == inspect(model, t)
    assert not hasattr(model, "coef_")

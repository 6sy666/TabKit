"""Behavioral controls for the three feature perturbations."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

import tabkit as tk
from tabkit._audit_jitter import _group_shift


def table():
    rng = np.random.default_rng(19)
    levels = np.arange(120) % 6
    frame = pd.DataFrame({"level": levels, "reading": rng.normal(size=120)})
    values = rng.normal(size=6)[levels]
    return tk.TabTask(frame[:72], values[:72], frame[72:], y_query=values[72:])


def audit(split, estimator=None, **kwargs):
    if estimator is None:
        estimator = DummyRegressor()
    result = tk.audit_contamination(estimator, {"example": split}, secondary=True, **kwargs)
    json.dumps(result, allow_nan=False)
    return result["datasets"]["example"]


def jitter(split, **kwargs):
    return audit(split, **kwargs)["secondary"]["jitter"]


def test_exact_matches_learned_from_training_only_are_an_isolated_signal():
    class GroupMean(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            self.means_ = pd.Series(y).groupby(X.level).mean()
            return self

        def predict(self, X):
            return X.level.map(self.means_).fillna(0).to_numpy()

    outcome = audit(table(), GroupMean(), jitter_scale=1e-5)
    result = outcome["secondary"]["jitter"]
    assert result["scale"] == 1e-5
    assert result["warnings"] == ["independent"]
    assert result["modes"]["group_preserving"]["status"] == "pass"
    assert result["modes"]["continuous_only"]["columns"] == 1
    assert result["modes"]["continuous_only"]["status"] == "pass"
    assert result["runs"] == result["modes"]["independent"]["runs"]
    assert outcome["signals"] == ["jitter"] and outcome["status"] == "info"


def test_multiple_jitter_warnings_are_never_multiple_votes():
    t = table()
    known = dict(zip(t.x_query.reading, t.y_query, strict=True))

    class AdaptiveLookup(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            self.factor_ = np.sign(y @ t.y_context) if np.array_equal(abs(y), abs(t.y_context)) else 0
            return self

        def predict(self, X):
            return self.factor_ * X.reading.map(known).fillna(0).to_numpy()

    report = audit(t, AdaptiveLookup())
    assert report["secondary"]["jitter"]["warnings"] == [
        "independent", "group_preserving", "continuous_only",
    ]
    assert report["status"] == "info" and report["signals"] == ["jitter"]


def test_group_offsets_are_pointwise_and_use_the_training_scale():
    seen = []
    t = table()
    train = t.x_context.copy()
    query = t.x_query.copy()
    train["level"] = train.level.astype("Float64")
    query["level"] = query.level.astype("Float64")
    train.loc[0, "level"] = pd.NA
    query.iloc[:4, 0] = [-0.0, 0.0, 99, 99]
    query.iloc[-1, 0] = pd.NA
    source = replace(t, x_context=train, x_query=query)

    class Trace(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            self.train_ = X.copy()
            self.labels_ = y.copy()
            return self

        def predict(self, X):
            seen.append((self.train_, self.labels_, X.copy()))
            return np.zeros(len(X))

    def run(split):
        seen.clear()
        check = jitter(split, estimator=Trace(), jitter_modes="group_preserving", seed=123)
        assert check["status"] == "pass"
        # Ignore the clean controls and the preceding order and label checks.
        return [(a, y, b) for a, y, b in seen if a.level.nunique() == 6 and a.level.min() != 0]

    draws = run(source)
    assert len(draws) == 2
    for a, y, b in draws:
        np.testing.assert_array_equal(y, t.y_context)
        assert pd.isna(a.level.iloc[0]) and pd.isna(b.level.iloc[-1])
        assert b.level.iloc[0] == b.level.iloc[1] == a.level.iloc[6]
        assert b.level.iloc[2] == b.level.iloc[3] != 99
        assert a.level.nunique() == 6 and b.level.nunique() == 7
        assert len(a) == len(train) and len(b) == len(query)
    assert not draws[0][0].equals(draws[1][0])
    # A changed, reshuffled query batch cannot change training offsets.
    order = np.random.default_rng(2).permutation(len(query))[:38]
    smaller = replace(source, x_query=query.iloc[order], y_query=-t.y_query[order])
    for (a, _, b), (aa, _, bb) in zip(draws, run(smaller), strict=True):
        pd.testing.assert_frame_equal(a, aa)
        pd.testing.assert_frame_equal(b.iloc[order].reset_index(drop=True), bb)


def test_shared_noise_scale_and_signed_zero():
    x = pd.Series(np.r_[np.arange(1, 10001), 0.0, -0.0, np.nan])
    y = _group_shift(x, np.uint64(9281), 0.25)
    z = _group_shift(x, np.uint64(9281), 0.5)
    assert y[-3] == y[-2] and np.isnan(y[-1])
    assert np.std(y[:-1] - x[:-1]) == pytest.approx(0.25, abs=0.01)
    np.testing.assert_allclose(z - x, 2 * (y - x), atol=1e-10)


def test_group_reference_refits_on_both_perturbed_training_sets(monkeypatch):
    t = table()
    train = []
    original = HistGradientBoostingRegressor.fit

    def trace(self, X, y, **kwargs):
        np.testing.assert_array_equal(y, t.y_context)
        train.append(X.copy())
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(HistGradientBoostingRegressor, "fit", trace)
    result = jitter(t, jitter_modes="group_preserving")
    assert len(train) == 3 and len(result["runs"]) == 2
    np.testing.assert_array_equal(train[0], t.x_context)
    for shifted in train[1:]:
        assert np.all(shifted != train[0])
        assert len(np.unique(shifted[:, 0])) == 6


def test_continuous_only_uses_training_metadata_and_matches_independent_noise():
    t = table()
    before = t.x_query.copy()
    train = t.x_context.assign(
        timestamp=t.x_context.reading, integer_id=np.arange(72, dtype=float),
        discrete=t.x_context.level / 7, constant=2, flag=True,
    )
    query = t.x_query.assign(
        timestamp=t.x_query.reading, integer_id=np.arange(48, dtype=float),
        discrete=t.x_query.reading, constant=1, flag=False,
    )
    recorded = []

    class Trace(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            return self

        def predict(self, X):
            recorded.append(X.copy())
            return np.zeros(len(X))

    t = replace(t, x_context=train, x_query=query)
    check = jitter(t, estimator=Trace(), jitter_modes=["independent", "continuous_only"])
    assert check["modes"]["independent"]["columns"] == 5
    assert check["modes"]["continuous_only"]["columns"] == 1
    for left, right in zip(recorded[-7:-5], recorded[-3:-1], strict=True):
        pd.testing.assert_series_equal(left.reading, right.reading)
        assert not np.array_equal(right.reading, before.reading)
        pd.testing.assert_frame_equal(
            right.drop(columns="reading"), query.drop(columns="reading").reset_index(drop=True)
        )
    reversed_modes = jitter(t, estimator=Trace(), jitter_modes=["continuous_only", "independent"])
    assert reversed_modes["modes"] == check["modes"]


def test_array_override_integer_measurements_and_empty_selection():
    t = table()
    t = replace(t, x_context=t.x_context.to_numpy(), x_query=t.x_query.to_numpy())
    check = jitter(t, jitter_modes="continuous_only", continuous_columns={"example": [0, 1]})
    assert check["columns"] == 2
    check = jitter(t, jitter_modes="continuous_only", continuous_columns={"example": []})
    assert check["status"] == "skipped" and check["reason"] == "no_continuous_features"


def test_modes_skip_non_numeric_missing_and_unrepresentable_perturbations():
    t = table()
    missing = t.x_query.copy()
    missing["reading"] = np.nan
    result = jitter(replace(t, x_query=missing))
    assert result["modes"]["continuous_only"]["reason"] == "no_query_change"
    assert result["modes"]["independent"]["status"] == "pass"
    large = t.x_context.assign(level=t.x_context.level + 2**59)
    result = jitter(replace(t, x_context=large))
    assert result["modes"]["independent"]["reason"] == "unsafe_integer_conversion"
    assert result["modes"]["group_preserving"]["reason"] == "unsafe_integer_conversion"
    assert result["modes"]["continuous_only"]["status"] == "pass"
    tiny = jitter(t, jitter_modes="continuous_only", jitter_scale=1e-100)
    assert tiny["status"] == "skipped" and tiny["reason"] == "no_query_change"


def test_non_finite_queries_and_shift_overflow_are_rejected():
    t = table()
    bad = t.x_query.assign(reading=np.inf)
    with pytest.raises(ValueError, match="finite or missing"):
        jitter(replace(t, x_query=bad))
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="non-finite features"):
        jitter(t, jitter_modes="independent", jitter_scale=1e308)


def test_each_mode_respects_declared_categories_and_excludes_training_copies():
    t = table()
    train = t.x_context.assign(code=pd.Categorical(t.x_context.level))
    query = t.x_query.assign(code=pd.Categorical(t.x_query.level))
    query.iloc[:6] = train.iloc[:6].to_numpy()
    original = query.copy()

    class Categories(RegressorMixin, BaseEstimator):
        def fit(self, X, y, *, categorical_columns):
            assert categorical_columns == ["level", "code"]
            np.testing.assert_array_equal(X.level, train.level)
            np.testing.assert_array_equal(X.code, train.code)
            X["level"] = 0
            return self

        def predict(self, X):
            np.testing.assert_array_equal(X.level, original.level)
            np.testing.assert_array_equal(X.code, original.code)
            X["level"] = 0
            return np.zeros(len(X))

    t = replace(t, x_context=train, x_query=query, categorical_columns=("level", "code"))
    result = jitter(t, estimator=Categories())
    assert result["rows"] == 42 and not result["warnings"]
    assert all(m["columns"] == 1 for m in result["modes"].values())
    pd.testing.assert_frame_equal(query, original)
    with pytest.raises(ValueError, match="continuous_columns"):
        jitter(t, estimator=Categories(), continuous_columns={"example": ["level"]})


def test_group_collisions_and_prediction_drift_are_not_passes(monkeypatch):
    class Moving(RegressorMixin, BaseEstimator):
        def fit(self, X, y):
            self.counter_ = 0
            return self

        def predict(self, X):
            self.counter_ += 1
            return np.full(len(X), float(self.counter_))

    t = table()
    result = jitter(t, estimator=Moving(), jitter_modes="independent")
    assert result["reason"] == "refit_noise" and result["warnings"] == []
    monkeypatch.setattr("tabkit._audit_jitter._group_shift", lambda x, key, scale: x.to_numpy() * 0)
    result = jitter(t, jitter_modes="group_preserving")
    assert result["reason"] == "value_collision" and result["status"] == "skipped"


@pytest.mark.parametrize("modes", ["", "bad", [], ["independent"] * 2, ["bad"], [None], True])
def test_invalid_modes(modes):
    with pytest.raises(ValueError, match="jitter_modes"):
        jitter(table(), jitter_modes=modes)


@pytest.mark.parametrize("scale", [np.nan, np.inf, 0, -0.1, True, "0.1"])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match="jitter_scale"):
        jitter(table(), jitter_scale=scale)


@pytest.mark.parametrize("override", [
    ["reading"], {"unknown": []}, {"example": "level"},
    {"example": ["missing"]}, {"example": ["level", "level"]},
])
def test_invalid_continuous_columns(override):
    with pytest.raises(ValueError, match="continuous_columns"):
        jitter(table(), continuous_columns=override)


def test_explicit_jitter_options_require_the_corresponding_check():
    with pytest.raises(ValueError, match="secondary"):
        tk.audit_contamination(DummyRegressor(), {"example": table()}, jitter_modes="independent")
    with pytest.raises(ValueError, match="continuous_columns"):
        jitter(table(), jitter_modes="independent", continuous_columns={"example": []})

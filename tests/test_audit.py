import json
from contextlib import contextmanager, nullcontext

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tabkit as tk


def test_end_to_end_label_probe_with_named_outputs():
    X = pd.DataFrame({"value": [0, 1, 2, 3]}, index=[12, 3, 7, 1])
    y = pd.Series(["N", "Y", "N", "Y"], index=X.index, dtype="category")
    seen = []

    def evaluate(labels):
        assert labels.index.equals(X.index) and labels.dtype == y.dtype
        seen.append(labels.copy())
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit([[-2], [-1], [2], [3]], ["N", "N", "Y", "Y"])
        p = pd.DataFrame(model.predict_proba(X.values), columns=model.classes_, index=X.index)
        labels.iloc[0] = "Y"
        return p if len(seen) % 2 else p.iloc[:, ::-1]

    result = tk.audit_test_label_leakage(evaluate, y, repeats=3, change_marginal=False)
    assert result["status"] == "pass"
    assert len(seen) == 9 and seen[0].equals(y) and seen[-1].equals(y)
    assert all(sorted(v) == sorted(y) and not v.equals(y) for v in seen[2:-1])
    assert all(v["changed_labels"] >= 2 for v in result["checks"].values())
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("kind", ["regression", "binary", "multiclass", "prediction"])
def test_detects_test_labels_in_evaluation_path(kind):
    y = np.arange(15) % (2 if kind == "binary" else 3)
    classes = np.unique(y)

    def pipeline(labels):
        if kind == "regression":
            # A target that leaked into the input table before preprocessing.
            return (np.arange(len(y)) + labels) / 100
        p = np.eye(len(classes))[labels]
        if kind == "prediction":
            return tk.ClassificationPrediction(p, classes)
        return p

    kwargs = {} if kind in ("regression", "prediction") else dict(classes=classes)
    result = tk.audit_test_label_leakage(pipeline, y, seed=8, **kwargs)
    assert result["status"] == "fail" and result["noise"]["peak"] == 0
    assert result == tk.audit_test_label_leakage(pipeline, y, seed=8, **kwargs)


def test_constant_labels_skip_and_rare_labels_always_move():
    assert tk.audit_test_label_leakage(lambda _: None, [4, 4])["status"] == "skipped"
    y = np.zeros(500)
    y[-1] = 1
    result = tk.audit_test_label_leakage(lambda t: t, y, repeats=12)
    assert result["status"] == "fail"
    assert all(c["changed_labels"] == 2 for k, c in result["checks"].items() if k.startswith("shuffle"))


def test_frequency_leakage_needs_non_permutation_control():
    y = pd.Series(["a"] * 11 + ["b"], dtype="category")

    def uses_frequency(labels):
        return np.full(len(y), (labels == "b").mean())

    result = tk.audit_test_label_leakage(uses_frequency, y)
    assert result["status"] == "fail" and result["checks"]["marginal"]["confirmed"]
    assert tk.audit_test_label_leakage(uses_frequency, y, change_marginal=False)["status"] == "pass"


def test_indexed_targets_with_native_class_predictions():
    y = pd.Series(["x", "y", "x"], index=[9, 10, 14])

    def evaluate(labels):
        return tk.ClassificationPrediction(np.eye(2)[(labels == "y").astype(int)], ["x", "y"])

    assert tk.audit_test_label_leakage(evaluate, y)["status"] == "fail"


def test_sparse_effect_is_visible_below_mean_floor():
    y = np.arange(200)
    result = tk.audit_test_label_leakage(
        lambda t: np.r_[float(t[0] != 0), np.zeros(199)], y, atol=0.01
    )
    assert result["status"] == "warn"


def test_identical_runs_that_drift_are_inconclusive():
    calls = []

    def stateful(labels):
        calls.append(None)
        return np.arange(len(labels)) + len(calls)

    result = tk.audit_test_label_leakage(stateful, [0, 1, 0])
    assert result["status"] == "unstable"


@pytest.mark.parametrize("invalid", [
    lambda y: 1.0,
    lambda y: np.array([1.0, np.nan]),
    lambda y: np.ma.array([0, 1], mask=[False, True]),
    lambda y: pd.Series([0, 1], index=[2, 1]),
    lambda y: pd.DataFrame([[0.2, 0.1], [1, 0]], index=[1, 2]),
    lambda y: pd.DataFrame([[0.2, 0.8], [1, 0]], columns=[0, 0], index=[1, 2]),
    lambda y: np.eye(2),
])
def test_invalid_output_never_passes(invalid):
    with pytest.raises(ValueError):
        tk.audit_test_label_leakage(invalid, pd.Series([0, 1], index=[1, 2]))


@pytest.mark.parametrize("invalid", [
    [1, None], [1, np.inf], [1, "1"], np.ma.array([1, 2], mask=[0, 1]),
    pd.Series([0, 1], index=[1, 1]),
])
def test_invalid_test_labels(invalid):
    with pytest.raises(ValueError):
        tk.audit_test_label_leakage(lambda y: y, invalid)


@pytest.mark.parametrize("options", [{"atol": -1}, {"repeats": False}, {"seed": -1}])
def test_invalid_probe_configuration(options):
    with pytest.raises(ValueError):
        tk.audit_test_label_leakage(lambda y: y, [0, 1], **options)


class BatchModel(RegressorMixin, BaseEstimator):
    def __init__(self, mode="point"):
        self.mode = mode
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        values = np.asarray(X)[:, 0]
        if self.mode == "mean":
            return values - values.mean()
        if self.mode == "offset":
            return values + self.calls
        if self.mode == "mixed":
            return values + (len(X) > 12)
        if self.mode == "order":
            return np.arange(len(X))
        return values


@pytest.mark.parametrize("mode, status", [
    ("point", "pass"), ("mean", "fail"), ("mixed", "fail"), ("order", "fail"), ("offset", "unstable")
])
def test_batch_probes(mode, status):
    result = tk.audit_batch_independence(BatchModel(mode), np.arange(24).reshape(12, 2))
    assert result["status"] == status
    assert set(result["checks"]) == {
        "half", "other_half", "tenth", "reversed", "decoys", "appended", "same_size", "single_rows"
    }
    if mode == "mixed":
        assert [k for k, v in result["checks"].items() if v["confirmed"]] == ["decoys", "appended"]
    json.dumps(result, allow_nan=False)


def test_batch_decoys_preserve_schema_and_alignment():
    seen = []

    class Classifier:
        classes_ = np.array(["a", "b"])

        def predict_proba(self, X):
            assert isinstance(X.color.dtype, pd.CategoricalDtype)
            assert X.integer.dtype == "Int64"
            if len(X) > 6:
                seen.append(X.copy())
            p = X.value.copy()
            X["value"] = 0
            return pd.DataFrame({"b": p, "a": 1 - p})

    X = pd.DataFrame({
        "value": np.arange(6) / 6,
        "color": pd.Categorical(["red", "green", None] * 2),
        "integer": pd.array([1, 2, None] * 2, dtype="Int64"),
    })
    saved = X.copy()
    result = tk.audit_batch_independence(Classifier(), X, singles=99)
    pd.testing.assert_frame_equal(X, saved)
    assert result["status"] == "pass" and result["checks"]["single_rows"]["rows"] == len(X)
    assert len(seen) == 4
    pd.testing.assert_frame_equal(seen[0], seen[1])
    pd.testing.assert_frame_equal(seen[2].iloc[:6], saved)
    assert sorted(seen[0].value) == sorted(list(X.value) * 2)


def test_batch_independence_classifier_and_regressor():
    X = np.arange(8)[:, None]
    for model in (LinearRegression(), LogisticRegression()):
        model.fit(X, np.arange(8) // 4)
        assert tk.audit_batch_independence(model, X)["status"] == "pass"


def test_batch_respects_time_and_support_boundaries():
    assert tk.audit_batch_independence(None, None, temporal=True)["status"] == "skipped"
    frame = pd.DataFrame({"time": [1, 2]})
    assert tk.audit_batch_independence(None, frame)["reason"] == "timestamp_detected"
    assert tk.audit_batch_independence(None, [[1]])["status"] == "skipped"
    with pytest.raises(ValueError, match="support"):
        tk.audit_batch_independence(None, tk.TabTensor.from_pandas(frame, support_rows=1))
    with pytest.raises(ValueError, match="masked"):
        tk.audit_batch_independence(None, np.ma.array([[1], [2]], mask=[[0], [1]]))
    with pytest.raises(ValueError, match="singles"):
        tk.audit_batch_independence(None, frame, singles=0)
    with pytest.raises(TypeError):
        tk.audit_batch_independence(None, frame, temporal=0)


def test_native_fitted_predictor(tiny_classifier):
    X = np.random.default_rng(12).normal(size=(19, 3))
    tiny_classifier.fit(X[:12], [0, 1] * 6)
    report = tk.audit_batch_independence(tiny_classifier, X[12:], singles=2)
    assert report["status"] == "pass"


def test_classifier_with_only_hard_labels():
    class Hard:
        classes_ = ["no", "yes"]

        def predict(self, X):
            return np.where(X[:, 0] > 2, "yes", "no")

    classifier = Hard()
    X = np.arange(8)[:, None]
    assert tk.audit_batch_independence(classifier, X)["status"] == "pass"
    labels = classifier.predict(X)
    result = tk.audit_test_label_leakage(lambda t: t, labels, classes=classifier.classes_)
    assert result["status"] == "fail" and result["unchanged_labels"] == 0
    with pytest.raises(ValueError, match="fitted class"):
        tk.audit_test_label_leakage(lambda t: ["?"] * len(t), labels, classes=classifier.classes_)


def test_refuse_bad_callback_inputs_and_changing_output_shape():
    with pytest.raises(TypeError):
        tk.audit_test_label_leakage(None, [0, 1])
    with pytest.raises(TypeError):
        tk.audit_test_label_leakage(lambda t: t, [0, 1], change_marginal=1)
    with pytest.raises(ValueError, match="distinct"):
        tk.audit_test_label_leakage(lambda t: t, [0, 1], classes=[0, 0])
    with pytest.raises(ValueError, match="masked"):
        tk.audit_test_label_leakage(
            lambda t: tk.ClassificationPrediction(np.ma.masked_all((2, 2)), [0, 1]), [0, 1]
        )
    outputs = iter([np.eye(2), np.array([0, 1])])
    with pytest.raises(ValueError, match="same shape"):
        tk.audit_test_label_leakage(lambda t: next(outputs), [0, 1], classes=[0, 1])
    outputs = iter([np.array([0, 1e-300]), np.array([0, 1e300])])
    with pytest.raises(ValueError, match="distance"):
        tk.audit_test_label_leakage(lambda t: next(outputs), [0, 1])


def test_local_change_on_appending_decoys_cannot_hide_in_sample_average():
    class Local:
        def predict(self, X):
            scores = np.zeros(len(X))
            scores[0] = float(len(X) > 150)
            return scores

    result = tk.audit_batch_independence(Local(), np.arange(150)[:, None])
    assert result["checks"]["appended"]["flagged"]
    assert result["status"] == "warn"


@pytest.mark.parametrize("counts", [[2, 2], [5, 1], [1, 3, 27], [3, 3, 4], [1, 1, 1]])
def test_randomized_probe_touches_every_target(counts):
    labels = np.repeat(np.arange(len(counts)), counts)
    for seed in range(4):
        result = tk.audit_test_label_leakage(lambda t: t, labels, repeats=1, seed=seed)
        assert result["unchanged_labels"] == 0 and result["status"] == "fail"


@pytest.mark.parametrize("kind", ["hard", "point", "one_hot"])
def test_exact_answers_alone_cannot_disambiguate_a_perfect_model_and_a_cache(kind):
    truth = np.arange(18) % 3
    output = np.eye(3)[truth] if kind == "one_hot" else truth
    classes = None if kind == "point" else [0, 1, 2]
    result = tk.audit_test_label_leakage(lambda _: output, truth, classes=classes)
    assert result["status"] == "info" and result["reason"] == "exact_label_match"
    assert result["source_checks"] == 0 and not result["source_mismatches"]


def test_unobserved_answer_cache_and_scoped_replacement(tmp_path):
    truth = pd.Series(["red", "blue"] * 5, index=np.arange(10)[::-1])
    path = tmp_path / "targets.csv"
    truth.to_csv(path)

    def read():
        return pd.read_csv(path, index_col=0).iloc[:, 0]

    @contextmanager
    def replace_cache(labels):
        previous = path.read_bytes()
        try:
            labels.to_csv(path)
            yield read()
        finally:
            path.write_bytes(previous)

    def cached(_):
        return (read() == "red").astype(float) * 0.1

    assert tk.audit_test_label_leakage(cached, truth)["status"] == "pass"
    stale = tk.audit_test_label_leakage(cached, truth, label_source=lambda _: nullcontext(read()))
    assert stale["status"] == "inconclusive" and stale["source_mismatches"] == 8
    assert stale["reason"] == "label_source_mismatch"
    result = tk.audit_test_label_leakage(cached, truth, label_source=replace_cache)
    assert result["status"] == "fail" and result["source_checks"] == 11
    assert result["source_mismatches"] == 0
    assert read().equals(truth)
    assert "red" not in json.dumps(result, allow_nan=False)

    def broken(labels):
        if not labels.equals(truth):
            raise RuntimeError("prediction failed")
        return np.zeros(len(labels))

    with pytest.raises(RuntimeError, match="prediction failed"):
        tk.audit_test_label_leakage(broken, truth, label_source=replace_cache)
    assert read().equals(truth)


def test_source_restore_does_not_overwrite_output_views():
    y = np.arange(30)
    cache = y.copy()

    @contextmanager
    def source(labels):
        cache[:] = labels
        try:
            yield cache
        finally:
            cache[:] = y

    result = tk.audit_test_label_leakage(lambda _: cache[:], y, label_source=source)
    assert result["status"] == "fail"
    np.testing.assert_array_equal(cache, y)
    clean = tk.audit_test_label_leakage(lambda _: y * 2, y, label_source=source)
    assert clean["status"] == "pass" and clean["source_checks"] == 11


def test_label_source_validation_and_index_checks():
    with pytest.raises(TypeError, match="label_source"):
        tk.audit_test_label_leakage(lambda t: t, [1, 2], label_source=True)
    with pytest.raises(ValueError, match="index"):
        tk.audit_test_label_leakage(
            lambda t: t, pd.Series([0, 1]), label_source=lambda t: nullcontext(t[::-1])
        )


@pytest.mark.parametrize("context", ["all_rows", "past_rows"])
def test_batch_skip_when_context_is_permitted(context):
    out = tk.audit_batch_independence(None, None, grouping_context=context)
    assert out["status"] == "skipped" and out["reason"] == "context_permitted"
    with pytest.raises(ValueError, match="grouping_context"):
        tk.audit_batch_independence(None, None, grouping_context="unsupported")


@pytest.mark.parametrize("n", [2, 3, 7, 10, 11, 111])
def test_batch_no_singletons_mode(n):
    class Minimum:
        def predict(self, X):
            if len(X) < 2:
                raise ValueError("batch too small")
            return X[:, 0]

    X = np.arange(n)[:, None]
    result = tk.audit_batch_independence(Minimum(), X, singles=None)
    assert not result["single_rows"] and "single_rows" not in result["checks"]
    assert result["status"] == "pass"
    with pytest.raises(ValueError, match="batch too small"):
        tk.audit_batch_independence(Minimum(), X)


@pytest.mark.parametrize("mode", ["other_half", "single_rows", "same_size"])
def test_batch_dependence_can_be_local_to_one_contrast(mode):
    class Local:
        def predict(self, X):
            x = X[:, 0]
            if mode == "other_half":
                return (x % 2) * (len(x) == 20)
            if mode == "single_rows":
                return (x == 0).astype(float) * 0.02 * (len(x) == 1)
            return np.full(len(x), float(len(x) == 40 and x.mean() < 12))

    report = tk.audit_batch_independence(Local(), np.arange(40)[:, None])
    assert report["status"] == "fail"
    assert [key for key, val in report["checks"].items() if val["confirmed"]] == [mode]


def test_hard_classifier_cannot_change_or_duplicate_classes():
    class Hard:
        classes_ = np.array([0, 1])

        def predict(self, X):
            self.classes_[:] = [1, 0]
            return np.zeros(len(X))

    with pytest.raises(ValueError, match="changed"):
        tk.audit_batch_independence(Hard(), [[0], [1]])
    with pytest.raises(ValueError, match="distinct"):
        hard = Hard()
        hard.classes_ = [0, 0]
        tk.audit_batch_independence(hard, [[0], [1]])

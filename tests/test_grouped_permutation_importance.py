import numpy as np
import pandas as pd
import pytest

from tabkit.explain import grouped_permutation_importance


def _negative_mse(estimator, X, y):
    return -np.mean((estimator.predict(X) - y) ** 2)


class SumRegressor:
    def predict(self, X):
        return np.asarray(X)[:, :2].sum(axis=1)


def test_correlated_columns_share_permutations_and_unused_columns_score_zero():
    values = np.array([-3, 1, -1, 5, 2])
    X = np.column_stack([values, values, values[::-1]])
    y = 2 * values
    model = SumRegressor()
    groups = {"unused": [2], "correlated": [0, 1], "overlap": [1]}
    result = grouped_permutation_importance(
        model, X, y, groups=groups, scoring=_negative_mse, n_repeats=4, random_state=9
    )

    rng = np.random.RandomState(9)
    single = np.array(
        [np.mean((values - rng.permutation(values)) ** 2) for _ in range(4)]
    )
    expected = np.stack([np.zeros(4), 4 * single, single])
    assert result.group_names == ("unused", "correlated", "overlap")
    assert result.baseline_score == 0
    np.testing.assert_allclose(result.importances, expected)
    np.testing.assert_allclose(result.importances_mean, expected.mean(axis=1))
    np.testing.assert_allclose(result.importances_std, expected.std(axis=1))
    np.testing.assert_array_equal(X, np.column_stack([values, values, values[::-1]]))
    np.testing.assert_array_equal(y, 2 * values)


def test_dataframe_supports_full_multiindex_labels_and_not_numeric_positions():
    cols = pd.MultiIndex.from_tuples([("source", "x"), ("source", "y")])
    X = pd.DataFrame(np.arange(8).reshape(4, 2), columns=cols)
    result = grouped_permutation_importance(
        SumRegressor(),
        X,
        X.sum(axis=1),
        groups={"a group": [("source", "x"), ("source", "y")]},
        scoring=_negative_mse,
        n_repeats=1,
        random_state=0,
    )
    assert result.importances_mean[0] > 0
    for columns, message in [([0], "column label"), (["source"], "exactly one column")]:
        with pytest.raises(ValueError, match=message):
            grouped_permutation_importance(
                SumRegressor(), X, X.sum(axis=1), groups={"bad": columns}, scoring=_negative_mse
            )


def test_one_row_and_one_repeat_with_read_only_array():
    X = np.array([[1.0, 2.0]])
    X.flags.writeable = False
    result = grouped_permutation_importance(
        SumRegressor(),
        X,
        [3],
        groups={"a": [np.int64(0)]},
        scoring=_negative_mse,
        n_repeats=np.int64(1),
        random_state=0,
    )
    assert result.importances.shape == (1, 1)
    assert result.importances_mean[0] == result.importances_std[0] == 0


def test_negative_importance_on_integer_labeled_columns():
    # Select column -2 by label. Permuting it corrects both predictions.
    X = pd.DataFrame([[0, 1], [1, 0]], columns=[5, -2])

    def score(estimator, features, y):
        return -np.mean((features[-2].to_numpy() - y) ** 2)

    result = grouped_permutation_importance(
        None, X, [0, 1], groups={"misleading": [-2]}, scoring=score, n_repeats=1, random_state=0,
    )
    assert result.baseline_score == -1
    np.testing.assert_array_equal(result.importances, [[-1]])


def test_seed_and_random_state_are_reproducible():
    X = np.arange(60).reshape(20, 3)
    y = X[:, :2].sum(axis=1)
    options = {
        "groups": {"a": (0,), "b": (1,)},
        "scoring": _negative_mse,
        "n_repeats": 8,
    }

    def estimate(seed):
        return grouped_permutation_importance(
            SumRegressor(), X, y, random_state=seed, **options
        ).importances

    first = estimate(4)
    np.testing.assert_array_equal(first, estimate(np.random.RandomState(4)))
    assert not np.array_equal(first, estimate(5))


@pytest.mark.parametrize(
    "X, y, message",
    [
        ([1, 2], [0, 1], "nonempty two-dimensional"),
        (np.empty((0, 2)), [], "nonempty two-dimensional"),
        (np.empty((2, 0)), [0, 1], "nonempty two-dimensional"),
        ([[0], [1]], None, "held-out targets"),
        ([[0], [1]], [0], "inconsistent"),
    ],
)
def test_invalid_held_out_table(X, y, message):
    with pytest.raises(ValueError, match=message):
        grouped_permutation_importance(None, X, y, groups={"a": [0]}, scoring=_negative_mse)


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ([], "at least one column"),
        ("integer", "sequence"),
        (0, "sequence"),
        ([0, 0], "distinct"),
        ([1], "zero-based"),
        ([-1], "zero-based"),
        ([0.0], "zero-based"),
        ([False], "zero-based"),
        ([np.bool_(False)], "zero-based"),
    ],
)
def test_all_array_groups_are_validated_before_scoring(columns, message):
    def score(*args):
        pytest.fail("scoring was called before validating all groups")

    error = TypeError if message == "sequence" else ValueError
    with pytest.raises(error, match=message):
        grouped_permutation_importance(
            None, [[1]], [0], groups={"valid": [0], "invalid": columns}, scoring=score
        )


@pytest.mark.parametrize(
    ("columns", "selected", "message"),
    [
        (["a", "a"], ["a"], "unique column labels"),
        (["a", "b"], ["missing"], "present in X"),
        (["a", "b"], ["a", "a"], "distinct columns"),
        (["a", "b"], [["a"]], "column label"),
    ],
)
def test_invalid_frame_group_columns(columns, selected, message):
    X = pd.DataFrame([[0, 1]], columns=columns)
    with pytest.raises(ValueError, match=message):
        grouped_permutation_importance(
            None, X, [0], groups={"a": selected}, scoring=_negative_mse
        )


@pytest.mark.parametrize(
    "override, error, message",
    [
        ({"groups": {}}, ValueError, "groups must map"),
        ({"groups": [("a", [0])]}, ValueError, "groups must map"),
        ({"n_repeats": 0}, ValueError, "positive integer"),
        ({"n_repeats": True}, ValueError, "positive integer"),
        ({"n_repeats": 1.0}, ValueError, "positive integer"),
        ({"scoring": "accuracy"}, TypeError, "callable"),
        ({"random_state": "invalid"}, ValueError, "seed"),
    ],
)
def test_invalid_options(override, error, message):
    options = {"groups": {"a": [0]}, "scoring": _negative_mse}
    with pytest.raises(error, match=message):
        grouped_permutation_importance(None, [[1]], [0], **(options | override))


@pytest.mark.parametrize(
    "scores,reason",
    [
        ((np.nan,), "finite real scalar"),
        (([1],), "finite real scalar"),
        ((1j,), "finite real scalar"),
        ((1.0, np.inf), "finite real scalar"),
        ((1e308, -1e308), "score drop is too large"),
    ],
)
def test_invalid_scores_and_overflow(scores, reason):
    scores = iter(scores)
    with pytest.raises(ValueError, match=reason):
        grouped_permutation_importance(
            None, [[1]], [0], groups={"a": [0]}, scoring=lambda *args: next(scores)
        )


@pytest.mark.parametrize(
    "target_kind, index", [("series", ["second", "first"]), ("frame", ["first", "different"])]
)
def test_labeled_targets_with_different_index_are_rejected(target_kind, index):
    X = pd.DataFrame({"feature": [1, 2]}, index=["first", "second"])
    y = pd.Series([2, 1], index=index, name="target")
    if target_kind == "frame":
        y = y.to_frame()

    def score(*args):
        pytest.fail("misaligned labeled inputs must be rejected before scoring")

    with pytest.raises(ValueError, match="same index"):
        grouped_permutation_importance(
            None, X, y, groups={"feature": ["feature"]}, scoring=score
        )


@pytest.mark.parametrize("string_dtype", ["string[python]", "string[pyarrow]"])
def test_overlapping_groups_preserve_multiindex_rows_and_mixed_extension_dtypes(
    string_dtype,
):
    if string_dtype == "string[pyarrow]":
        pytest.importorskip("pyarrow")
    index = pd.MultiIndex.from_tuples(
        [("b", 1), ("a", 1), ("b", 1), ("c", 2)], names=["site", "record"]
    )
    X = pd.DataFrame(
        {
            "count": pd.array([4, None, 8, 12], dtype="Int64"),
            "group": pd.Categorical(["a", None, "b", "a"], categories=["b", "a"], ordered=True),
            "time": pd.date_range("2025-10-24", periods=4, tz="Europe/Paris"),
            "flag": pd.array([True, None, False, True], dtype="boolean"),
            "text": pd.array(["a", "b", None, "b"], dtype=string_dtype),
            "sparse": pd.arrays.SparseArray([0, 4, 0, -1], fill_value=0),
        },
        index=index,
    )
    original = X.copy(deep=True)
    y = pd.DataFrame({"first": [2, 1, 0, 4], "second": [0, 0, 1, 1]}, index=index)
    groups = {"left": ["time", "flag", "sparse"], "right": ["flag", "text", "count", "group"]}
    rng = np.random.RandomState(17)
    orders = [rng.permutation(len(X)) for _ in range(3)]
    expected = iter(
        [((), np.arange(len(X)))]
        + [(columns, order) for columns in groups.values() for order in orders]
    )

    def score(_, supplied, targets):
        columns, order = next(expected)
        assert targets is y
        pd.testing.assert_index_equal(supplied.index, index)
        pd.testing.assert_index_equal(supplied.columns, original.columns)
        for column in original:
            source = original[column]
            series = source.iloc[order].set_axis(index) if column in columns else source
            pd.testing.assert_series_equal(supplied[column], series)
        return 1.0

    result = grouped_permutation_importance(
        None, X, y, groups={k: iter(v) for k, v in groups.items()}, scoring=score,
        n_repeats=3, random_state=17,
    )
    assert next(expected, None) is None
    assert not result.importances.any()
    pd.testing.assert_frame_equal(X, original)


def test_summary_preserves_large_and_nearly_equal_drops():
    hi = np.float64(1e308)
    lo = np.nextafter(hi, 0)
    scores = iter([0, -hi, hi, -lo, -hi])
    result = grouped_permutation_importance(
        None, [[1, 2]], [0], groups={"opposite": [0], "close": [1]},
        scoring=lambda *args: next(scores), n_repeats=2,
    )
    np.testing.assert_array_equal(result.importances, [[hi, -hi], [lo, hi]])
    assert result.importances_mean[0] == 0
    assert result.importances_std[0] == hi
    assert result.importances_std[1] == pytest.approx((hi - lo) / 2)


def test_mean_preserves_small_drop_between_opposite_large_drops():
    scores = iter([0, -1e16, -1, 1e16])
    result = grouped_permutation_importance(
        None, [[1]], [0], groups={"a": [0]}, scoring=lambda *args: next(scores), n_repeats=3,
    )
    assert result.importances_mean[0] == pytest.approx(1 / 3)


@pytest.mark.parametrize("task, name", [("classification", "Kumo-Small"), ("regression", "TabFM")])
def test_catalog_models_score_held_out_permutations(task, name, tiny_weights):
    from sklearn.metrics import log_loss
    import tabkit as tk

    values = np.random.default_rng(53).normal(size=42)
    X = pd.DataFrame({"value": values, "segment": np.resize(["a", "b"], len(values))})
    if task == "classification":
        y = np.resize(["pine", "elm", "ash"], len(X))

        def score(model, features, target):
            return -log_loss(target, model.predict_proba(features), labels=model.classes_)
    else:
        y = values**2
        score = _negative_mse

    estimator = tk.AutoModel.from_name(
        name, task=task, device="cpu", weights=tiny_weights, num_estimators=1
    ).fit(X.iloc[:30], y[:30])
    query = X.iloc[30:, ::-1].copy()
    query.iloc[0] = ["unseen", np.nan]
    query.iloc[1, 0] = None
    target = pd.Series(y[30:], index=query.index)
    result = grouped_permutation_importance(
        estimator, query, target, groups={"mixed": ["value", "segment"]},
        scoring=score, n_repeats=1, random_state=11,
    )
    shuffled = query.sample(frac=1, random_state=11).set_axis(query.index)
    baseline = score(estimator, query, target)
    assert result.baseline_score == pytest.approx(baseline)
    np.testing.assert_allclose(result.importances, [[baseline - score(estimator, shuffled, target)]])
    assert result.importances[0, 0] != 0

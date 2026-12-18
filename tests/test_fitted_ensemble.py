import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from tiny_models import Member

import tabkit as tk
from tabkit.ensemble import FittedClassifierEnsemble, FittedRegressorEnsemble


def test_classifier_aligns_columns_and_skips_zero_weight_members():
    first = Member([[0.2, 0.3, 0.5], [0.8, 0.1, 0.1]], ["oak", "elm", "ash"])
    second = Member([[0.2, 0.1, 0.7], [0.4, 0.2, 0.4]], ["ash", "oak", "elm"])
    weights = np.array([0.0, 1.0, 3.0])
    model = FittedClassifierEnsemble([None, first, second], weights=weights)
    X = pd.DataFrame({"a": [1, 2]}, index=[5, 5])
    np.testing.assert_array_equal(model.classes_, ["oak", "elm", "ash"])
    np.testing.assert_allclose(
        model.predict_proba(X), [[0.125, 0.6, 0.275], [0.35, 0.325, 0.325]]
    )
    assert first.calls == second.calls == 1
    np.testing.assert_array_equal(model.predict(X), ["elm", "oak"])
    np.testing.assert_array_equal(weights, [0, 1, 3])
    np.testing.assert_array_equal(second.values[0], [0.2, 0.1, 0.7])


def test_classifier_ties_use_first_order_and_preserve_label_type():
    a = Member([[1, 0]], [3, 2])
    b = Member([[1, 0]], [2, 3])
    model = FittedClassifierEnsemble([a, b])
    assert model.predict([[0]]).tolist() == [3]
    b.classes_[:] = [3, 2]
    with pytest.raises(ValueError, match="order changed"):
        model.predict([[0]])


def test_half_precision_probability_roundoff_is_normalized():
    model = FittedClassifierEnsemble(
        [Member(np.full((1, 3), 1 / 3, dtype=np.float16), [0, 1, 2])]
    )
    np.testing.assert_allclose(model.predict_proba([[1]]), [[1 / 3] * 3])


@pytest.mark.parametrize("weights", [None, [1e308, 1e308], [1e-300, 1e-300]])
def test_regression_weight_scaling_and_generators(weights):
    models = [Member([1, -2]), Member([4, 3])]
    model = FittedRegressorEnsemble(iter(models), weights=weights)
    np.testing.assert_allclose(model.predict([[0], [1]]), [2.5, 0.5])
    assert all(m.calls == 1 for m in models)


def test_regression_skips_zero_weights_and_preserves_inputs():
    member = Member(np.array([3, -4]))
    member.values.flags.writeable = False
    model = FittedRegressorEnsemble([member, None], weights=[7, 0])
    np.testing.assert_array_equal(model.predict([[0], [1]]), member.values)


def test_empty_queries():
    clf = FittedClassifierEnsemble([Member(np.empty((0, 2)), [0, 1])])
    assert clf.predict_proba([]).shape == (0, 2)
    assert clf.predict([]).shape == (0,)
    assert FittedRegressorEnsemble([Member([])]).predict([]).shape == (0,)


@pytest.mark.parametrize(
    "cls,weights",
    [
        (FittedClassifierEnsemble, [1]),
        (FittedClassifierEnsemble, [0, 0]),
        (FittedClassifierEnsemble, [-1, 1]),
        (FittedRegressorEnsemble, [np.nan, 1]),
        (FittedRegressorEnsemble, [[1, 1]]),
        (FittedRegressorEnsemble, [1j, 1]),
    ],
)
def test_invalid_weights(cls, weights):
    with pytest.raises(ValueError, match="weight|Weight"):
        cls([None, None], weights=weights)


@pytest.mark.parametrize("cls", [FittedClassifierEnsemble, FittedRegressorEnsemble])
def test_missing_members_and_prediction_methods(cls):
    with pytest.raises(ValueError, match="weight"):
        cls([])
    with pytest.raises(TypeError, match="predict"):
        cls([object()])


@pytest.mark.parametrize(
    "labels", [[1, 2, 3], [1, 3], [1, 1], [1, np.nan], [], [[1], [2]]]
)
def test_invalid_or_incompatible_classes(labels):
    with pytest.raises(ValueError, match="label"):
        FittedClassifierEnsemble([Member([], [1, 2]), Member([], labels)])


@pytest.mark.parametrize("values,reason", [
    ([[1]], "fitted class"),
    ([[0, 1], [1, 0]], "per row"),
    ([0.5, 0.5], "per row"),
    ([[0.2, 0.9]], "sum to 1"),
    ([[-0.1, 1.1]], "in .*0, 1"),
    ([[np.nan, 0]], "finite"),
    ([[1j, 1]], "real numbers"),
    ([["0", "1"]], "real numbers"),
])
def test_invalid_probabilities(values, reason):
    model = FittedClassifierEnsemble([Member(values, ["b", "a"])])
    with pytest.raises(ValueError, match=reason):
        model.predict_proba([[1]])


@pytest.mark.parametrize("values", [[[1]], [0, 1], [np.inf]])
def test_invalid_points(values):
    with pytest.raises(ValueError):
        FittedRegressorEnsemble([Member(values)]).predict([[0]])


@pytest.mark.parametrize("task,ensemble", [
    ("classification", FittedClassifierEnsemble),
    ("regression", FittedRegressorEnsemble),
])
def test_wrong_task_and_unfitted_members(task, ensemble):
    from sklearn.dummy import DummyClassifier, DummyRegressor

    other = "regression" if task == "classification" else "classification"
    with pytest.raises(ValueError, match=task):
        ensemble([tk.TabEstimator(task=other)])
    sklearn_model = DummyClassifier() if task == "classification" else DummyRegressor()
    for member in (tk.TabEstimator(task=task), sklearn_model):
        with pytest.raises(NotFittedError):
            ensemble([member])
    if task == "classification":
        with pytest.raises(ValueError, match="classifier"):
            FittedRegressorEnsemble([sklearn_model.fit([[0], [1]], [0, 1])])


def test_read_only_probabilities_work_with_conformal_prediction():
    from tabkit.uncertainty import ConformalClassifier

    X = np.zeros((4, 1))
    y = ["b", "a", "b", "a"]
    members = [
        Member(np.array([[0.9, 0.1], [0.1, 0.9]] * 2), ["b", "a"]),
        Member(np.array([[0.2, 0.8], [0.8, 0.2]] * 2), ["a", "b"]),
    ]
    for member in members:
        member.values.flags.writeable = False
    model = FittedClassifierEnsemble(members)
    calibrated = ConformalClassifier(model, coverage=0.75).calibrate(X, y)
    assert [labels.tolist() for labels in calibrated.predict_sets(X.copy())] == [
        [label] for label in y
    ]


def test_dataframe_probabilities_follow_class_labels():
    X = pd.DataFrame({"x": [3, 4]}, index=[9, 9])
    a = Member([[0.1, 0.9], [0.8, 0.2]], ["b", "a"])
    b = Member(pd.DataFrame({"b": [0.3, 0.6], "a": [0.7, 0.4]}, index=X.index), ["a", "b"])
    clf = FittedClassifierEnsemble([a, b])
    np.testing.assert_allclose(clf.predict_proba(X), [[0.2, 0.8], [0.7, 0.3]])
    for columns in [["b", "b"], ["b", "unknown"], ["b", "a", "extra"]]:
        b.values = pd.DataFrame(
            np.zeros((2, len(columns))), columns=columns, index=X.index
        )
        with pytest.raises(ValueError, match="column"):
            clf.predict_proba(X)


def test_boolean_probability_columns_are_labels():
    a = Member(pd.DataFrame({False: [0.2], True: [0.8]}), [True, False])
    np.testing.assert_allclose(
        FittedClassifierEnsemble([a]).predict_proba([[0]]), [[0.8, 0.2]]
    )


def test_pandas_predictions_must_preserve_query_row_order():
    X = pd.DataFrame({"x": [3, 4]}, index=[7, 2])
    a = Member(pd.DataFrame([[1, 0], [0, 1]], index=[2, 7]), [0, 1])
    b = Member(pd.Series([3, 5], index=[2, 7]))
    for model in [FittedClassifierEnsemble([a]), FittedRegressorEnsemble([b])]:
        with pytest.raises(ValueError, match="index"):
            model.predict(X)
    b.values = b.values.loc[X.index]
    np.testing.assert_array_equal(FittedRegressorEnsemble([b]).predict(X), [5, 3])


def test_changed_ensemble_labels_cannot_silently_relabel_predictions():
    clf = FittedClassifierEnsemble([Member([[0, 1]], [1, 2])])
    clf.classes_ = np.array([2, 1])
    with pytest.raises(ValueError, match="order changed"):
        clf.predict([[0]])


def test_unrepresentable_weights_do_not_silently_drop_members():
    with pytest.raises(ValueError, match="weight"):
        FittedRegressorEnsemble(
            [Member([1]), Member([2])], weights=[1e-300, 1e300]
        )


def test_regression_extreme_points_do_not_return_infinity():
    largest = np.finfo(np.float64).max
    reg = FittedRegressorEnsemble([Member([largest, -largest])] * 11)
    np.testing.assert_allclose(reg.predict([[0], [1]]), [largest, -largest])

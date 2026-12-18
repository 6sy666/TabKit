import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from tiny_models import Member, mixed_table

import tabkit as tk
from tabkit.uncertainty import (
    ConformalClassifier,
    ConformalRegressor,
    interval_metrics,
    prediction_set_metrics,
)


class PointRegressor:
    def predict(self, X):
        return np.asarray(X)[:, 0]


class QuantileRegressor:
    def predict_distribution(self, X, *, levels):
        assert levels == pytest.approx((0.25, 0.75))
        bounds = np.asarray(X)
        return tk.RegressionPrediction((bounds * 0.5).sum(axis=1), bounds, levels)


class ProbabilityClassifier:
    classes_ = np.array(["z", "a", "m"])

    def predict_proba(self, X):
        return np.asarray(X)


@pytest.mark.parametrize("coverage", [0, 1, np.nan, None])
def test_invalid_coverage(coverage):
    with pytest.raises(ValueError, match="coverage"):
        ConformalRegressor(PointRegressor(), coverage=coverage)


def test_invalid_method():
    with pytest.raises(ValueError, match="method"):
        ConformalRegressor(PointRegressor(), method="auto")


def test_uncalibrated_predictions():
    with pytest.raises(NotFittedError, match="calibrate"):
        ConformalRegressor(PointRegressor()).predict_interval([[5]])
    calibrated = ConformalClassifier(ProbabilityClassifier())
    for predict in (calibrated.predict_mask, calibrated.predict_sets):
        with pytest.raises(NotFittedError, match="calibrate"):
            predict([[1, 0, 0]])


def test_residual_order_statistic_and_recalibration():
    reg = ConformalRegressor(PointRegressor(), coverage=0.6)
    X = np.array([[10.0], [20.0], [30.0], [40.0]])
    # Residuals are [8, 3, 0, 1]. The third smallest is 3.
    assert reg.calibrate(X, pd.Series([2, 23, 30, 39])) is reg
    query = np.array([[5.0], [7.0]])
    np.testing.assert_allclose(reg.predict_interval(query), [[2, 8], [4, 10]])
    assert reg.predict_interval(query[:0]).shape == (0, 2)
    reg.calibrate(X, X[:, 0])
    np.testing.assert_array_equal(reg.predict_interval(query), [[5, 5], [7, 7]])


def test_minimum_size_for_finite_interval():
    reg = ConformalRegressor(PointRegressor(), coverage=0.9)
    X = np.zeros((9, 1))
    y = np.arange(9)
    with pytest.raises(ValueError, match="Too few calibration rows"):
        reg.calibrate(X[:8], y[:8])
    with pytest.raises(NotFittedError, match="calibrate"):
        reg.predict_interval([[0]])
    reg.calibrate(X, y)
    np.testing.assert_allclose(reg.predict_interval([[0]]), [[-8, 8]])
    with pytest.raises(ValueError, match="Too few calibration rows"):
        reg.calibrate(X[:8], y[:8])
    np.testing.assert_allclose(reg.predict_interval([[0]]), [[-8, 8]])


@pytest.mark.parametrize(
    ("targets", "correction"), [([8, 2, -1, 3, 12], 2), ([1, 4, 2, 3, 5], 0)]
)
def test_quantile_intervals_allow_asymmetric_variable_width(targets, correction):
    reg = ConformalRegressor(QuantileRegressor(), coverage=0.5, method="quantile")
    X = np.array([[0, 3], [1, 5], [1, 3], [2, 8], [1, 10]])
    # The first target row contains residual scores [5, 0, 2, 0, 2].
    reg.calibrate(X, targets)
    query = np.array([[1, 3], [7, 15]])
    np.testing.assert_allclose(
        reg.predict_interval(query), query + [-correction, correction]
    )


# Shared target and bound checks are covered by test_uncertainty_metrics.
@pytest.mark.parametrize("y", [[1 + 1j], [1, 2]])
def test_invalid_regression_calibration_targets(y):
    with pytest.raises(ValueError, match="[Tt]arget"):
        ConformalRegressor(PointRegressor(), coverage=0.5).calibrate([[0]], y)


@pytest.mark.parametrize("point", [[[0]], [np.inf]])
def test_invalid_point_predictions(point):
    with pytest.raises(ValueError, match="[Pp]oint prediction"):
        ConformalRegressor(Member(point), coverage=0.5).calibrate([[0]], [0])


def test_reversed_quantile_bounds():
    reg = ConformalRegressor(QuantileRegressor(), coverage=0.5, method="quantile")
    with pytest.raises(ValueError, match="[Bb]ounds"):
        reg.calibrate([[2, 1]], [1])


def test_nonfinite_score_and_interval_are_rejected():
    reg = ConformalRegressor(PointRegressor(), coverage=0.5)
    with pytest.raises(ValueError, match="selected calibration score"):
        reg.calibrate([[-1e308]], [1e308])
    reg.calibrate([[0]], [1e308])
    with pytest.raises(ValueError, match="Interval bounds"):
        reg.predict_interval([[1e308]])


def test_multiclass_sets_use_class_order_and_include_ties():
    classifier = ProbabilityClassifier()
    calibrated = ConformalClassifier(classifier, coverage=0.6)
    X = np.array([[0.5, 0.25, 0.25], [0.25, 0.75, 0], [0, 0.5, 0.5], [1, 0, 0]])
    # True-label scores are [0.75, 0.25, 0.5, 0]; rank 3 gives a cutoff of 0.5.
    assert calibrated.calibrate(X, pd.Series(["a", "a", "m", "z"])) is calibrated
    query = np.array([[0.5, 0, 0.5], [0.375, 0.375, 0.25], [0, 1, 0]])
    mask = calibrated.predict_mask(query)
    assert mask.dtype == bool
    assert mask.tolist() == [[True, False, True], [False, False, False], [False, True, False]]
    assert [row.tolist() for row in calibrated.predict_sets(query)] == [["z", "m"], [], ["a"]]
    assert calibrated.predict_mask(query[:0]).shape == (0, 3)
    assert calibrated.predict_sets(query[:0]) == []
    exposed_classes = calibrated.classes_
    exposed_classes[0] = "changed"
    assert calibrated.classes_.tolist() == ["z", "a", "m"]


def test_small_classification_calibration_returns_full_set_even_for_zero_probability():
    clf = ProbabilityClassifier()
    clf.classes_ = [1, 5]
    calibrated = ConformalClassifier(clf)
    calibrated.calibrate([[0, 1]], [5])
    assert [row.tolist() for row in calibrated.predict_sets([[1, 0], [0, 1]])] == [[1, 5]] * 2


def test_mixed_scalar_label_types_are_not_coerced():
    clf = ProbabilityClassifier()
    clf.classes_ = [1, "1"]
    calibrated = ConformalClassifier(clf, coverage=0.5).calibrate(
        [[1, 0], [0, 1], [0, 1]], [1, "1", "1"]
    )
    assert [row.tolist() for row in calibrated.predict_sets([[1, 0], [0, 1]])] == [[1], ["1"]]


@pytest.mark.parametrize("labels", [[pd.NA], ["unknown"], ["a", "z"]])
def test_invalid_calibration_labels(labels):
    with pytest.raises(ValueError, match="[Ll]abel"):
        ConformalClassifier(ProbabilityClassifier()).calibrate([[0, 1, 0]], labels)


@pytest.mark.parametrize("classes", [["a"], ["a", "a"], ["a", None]])
def test_invalid_class_metadata(classes):
    clf = ProbabilityClassifier()
    clf.classes_ = classes
    with pytest.raises(ValueError, match="[Cc]lass"):
        ConformalClassifier(clf).calibrate([[0, 1, 0]], ["a"])


def test_classifier_must_be_fitted():
    with pytest.raises(NotFittedError, match="Fit the classifier"):
        ConformalClassifier(object()).calibrate([[0, 1, 0]], ["a"])


def test_validate_probabilities_at_calibration_and_prediction():
    calibrated = ConformalClassifier(ProbabilityClassifier(), coverage=0.5)
    with pytest.raises(ValueError, match="per row and fitted class"):
        calibrated.calibrate([[0.5, 0.5]], ["z"])
    calibrated.calibrate(np.array([[1, 0, 0]], dtype=object), ["z"])
    with pytest.raises(ValueError, match="sum to 1"):
        calibrated.predict_sets([[0.3, 0.3, 0.3]])


def test_classification_recalibrates_and_rejects_changed_class_order():
    clf = ProbabilityClassifier()
    calibrated = ConformalClassifier(clf, coverage=0.5)
    calibrated.calibrate([[1, 0, 0]], ["z"])
    assert calibrated.predict_sets([[0.5, 0.5, 0]])[0].size == 0
    calibrated.calibrate([[0.5, 0.5, 0]], ["z"])
    assert calibrated.predict_sets([[0.5, 0.5, 0]])[0].tolist() == ["z", "a"]
    clf.classes_ = clf.classes_[::-1]
    with pytest.raises(NotFittedError, match="class order changed"):
        calibrated.predict_mask([[0.5, 0.5, 0]])


@pytest.mark.parametrize("coverage", [1e-20, np.nextafter(1.0, 0.0)])
def test_quantile_coverage_requires_representable_endpoints(coverage):
    with pytest.raises(ValueError, match="quantile levels"):
        ConformalRegressor(QuantileRegressor(), coverage=coverage, method="quantile")


def test_classification_distinguishes_small_positive_probabilities():
    calibrated = ConformalClassifier(ProbabilityClassifier(), coverage=0.5)
    calibrated.calibrate([[1, 1e-20, 0]], ["a"])
    assert calibrated.predict_sets([[1, 1e-21, 1e-19]])[0].tolist() == ["z", "m"]


def test_exchangeable_ranks_give_expected_empirical_coverage():
    X = np.zeros((10, 1))
    y = np.arange(10)
    covered = []
    for index in range(len(X)):
        calibration = np.arange(len(X)) != index
        reg = ConformalRegressor(PointRegressor(), coverage=0.63)
        reg.calibrate(X[calibration], y[calibration])
        lower, upper = reg.predict_interval(X[index : index + 1])[0]
        covered.append(lower <= y[index] <= upper)
    assert sum(covered) == 7


def test_residual_rank_at_decimal_coverage_boundary():
    reg = ConformalRegressor(PointRegressor(), coverage=0.07)
    reg.calibrate(np.zeros((99, 1)), np.arange(1, 100))
    lower, upper = reg.predict_interval([[0]])[0]
    assert lower == pytest.approx(-7)
    assert upper == pytest.approx(7)


@pytest.mark.parametrize(
    ("coverage", "includes_first_class"),
    [(1 / 3, False), (np.nextafter(1 / 3, 1.0), True)],
)
def test_classifier_rank_on_either_side_of_coverage_boundary(coverage, includes_first_class):
    classifier = ConformalClassifier(ProbabilityClassifier(), coverage=coverage)
    classifier.calibrate([[0.75, 0.25, 0], [0.25, 0.75, 0]], ["z", "z"])
    assert classifier.predict_mask([[0.5, 0.5, 0]])[0, 0] == includes_first_class


@pytest.mark.parametrize(
    "method, base, target",
    [
        ("residual", [1.0], 0.3),
        ("residual", [-1.0], -0.3),
        ("residual", [1e16], -1.0),
        ("residual", [-1e16], 1.0),
        ("quantile", [1.0, 2.0], 0.3),
        ("quantile", [-2.0, -1.0], -0.3),
    ],
)
def test_intervals_include_scores_tied_at_cutoff(method, base, target):
    model = PointRegressor() if method == "residual" else QuantileRegressor()
    reg = ConformalRegressor(model, coverage=0.5, method=method)
    reg.calibrate([base], [target])
    lower, upper = reg.predict_interval([base])[0]
    assert lower <= target <= upper


@pytest.mark.parametrize(
    ("method", "model", "X", "query"),
    [
        ("residual", PointRegressor(), [[0.0], [0.0], [-1e308]], [[0.0]]),
        ("quantile", QuantileRegressor(), [[0.0, 0.0], [0.0, 0.0], [-1e308, -1e308]], [[0.0, 0.0]]),
    ],
)
def test_finite_regression_cutoff_ignores_overflowing_tail_score(method, model, X, query):
    reg = ConformalRegressor(model, coverage=0.5, method=method)
    reg.calibrate(X, [1.0, 2.0, 1e308])
    np.testing.assert_allclose(reg.predict_interval(query), [[-2, 2]])


def test_largest_finite_correction_does_not_overflow_from_padding():
    maximum = np.finfo(np.float64).max
    reg = ConformalRegressor(PointRegressor(), coverage=0.5).calibrate([[0.0]], [maximum])
    np.testing.assert_array_equal(reg.predict_interval([[0.0]]), [[-maximum, maximum]])


def test_float16_probability_rows_allow_rounding_at_source_precision():
    X = np.array([[0.1, 0.3, 0.6]], dtype=np.float16)
    assert abs(X[0].astype(np.float64).sum() - 1) > 1e-5
    classifier = ConformalClassifier(ProbabilityClassifier(), coverage=0.5)
    classifier.calibrate(X, ["m"])
    assert classifier.predict_sets(X)[0].tolist() == ["m"]

    with pytest.raises(ValueError, match="each row must sum to 1"):
        classifier.predict_mask(np.array([[0.1, 0.2, 0.6]], dtype=np.float16))


def _base_intervals(model, query, method):
    if method == "residual":
        return np.repeat(model.predict(query)[:, None], 2, axis=1)
    levels = ((1 - 0.8) / 2, 0.9)
    return model.predict_distribution(query, levels=levels).interval(*levels)


@pytest.mark.parametrize("name,method", [
    ("Kumo-Small", "classification"),
    ("Kumo-Small", "quantile"),
    ("TabFM", "residual"),
])
def test_calibration_tracks_the_fitted_estimator(name, method, tiny_weights):
    classification = method == "classification"
    task = "classification" if classification else "regression"
    X, y, _ = mixed_table(task)
    train, cal, test = X.iloc[:16], X.iloc[16:25], X.iloc[25:, ::-1]
    labels, truth = y[16:25], y[25:]
    model = tk.AutoModel.from_name(
        name, task=task, weights=tiny_weights, device="cpu", num_estimators=1
    )
    if classification:
        rule = ConformalClassifier(model, coverage=0.8)
        predict = rule.predict_sets
    else:
        rule = ConformalRegressor(model, coverage=0.8, method=method)
        predict = rule.predict_interval
    with pytest.raises(NotFittedError, match="Fit"):
        rule.calibrate(cal, labels)
    model.fit(train, y[:16])
    rule.calibrate(cal, labels)

    # Nine calibration rows give rank eight at 80% coverage.
    if classification:
        cols = pd.Index(model.classes_).get_indexer(labels)
        cutoff = sorted(model.predict_proba(cal)[np.arange(len(cal)), cols], reverse=True)[7]
        mask = model.predict_proba(test) >= cutoff
        np.testing.assert_array_equal(rule.predict_mask(test), mask)
        assert prediction_set_metrics(truth, predict(test)).mean_size == mask.sum(axis=1).mean()
    else:
        if method == "residual":
            with pytest.raises(ValueError, match="predict_distribution"):
                ConformalRegressor(model, method="quantile").calibrate(cal, labels)
        lo, hi = _base_intervals(model, cal, method).astype(float).T
        correction = sorted(np.maximum(0, np.maximum(lo - labels, labels - hi)))[7]
        result = predict(test)
        expected = _base_intervals(model, test, method) + [-correction, correction]
        np.testing.assert_allclose(result, expected)
        assert interval_metrics(truth, result).mean_width >= 0

    assert len(predict(test.iloc[:0])) == 0
    model.fit(train, y[:16])
    with pytest.raises(NotFittedError, match="refit"):
        predict(test)
    rule.calibrate(cal, labels)
    assert len(predict(test)) == len(test)


def test_calibration_rejects_estimators_for_the_other_task():
    regress = ConformalRegressor(tk.TabEstimator(task="classification"))
    classify = ConformalClassifier(tk.TabEstimator(task="regression"))
    with pytest.raises(ValueError, match="regression estimator"):
        regress.calibrate([[1.0]], [2.0])
    with pytest.raises(ValueError, match="classification estimator"):
        classify.calibrate([[1.0]], ["a"])

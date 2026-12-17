import numpy as np
import pytest

from tabkit.uncertainty import (
    ConformalClassifier,
    IntervalMetrics,
    PredictionSetMetrics,
    interval_metrics,
    prediction_set_metrics,
)


def test_interval_metrics_include_endpoints_and_degenerate_bounds():
    report = interval_metrics([0, 2, 4, 8], [[0, 1], [1, 2], [4, 4], [2, 5]])
    assert report == IntervalMetrics(coverage=0.75, mean_width=1.25)


@pytest.mark.parametrize("width", [1e308, np.nextafter(0.0, 1.0), 0.0])
def test_interval_metrics_preserve_extreme_constant_widths(width):
    assert interval_metrics([0, 0], [[0, width], [0, width]]).mean_width == width


@pytest.mark.parametrize(
    ("y", "bounds", "message"),
    [
        ([], [], "nonempty"),
        ([[1]], [[1, 2]], "one-dimensional"),
        ([np.nan], [[1, 2]], "finite"),
        ([1], [[1, 2], [3, 4]], "per row"),
        ([1], [1, 2], "per row"),
        ([1], [[2, 1]], "Lower interval bounds"),
        ([1], [[1, np.inf]], "finite"),
        ([1], [[-1e308, 1e308]], "Interval widths"),
    ],
)
def test_invalid_interval_metrics_inputs(y, bounds, message):
    with pytest.raises(ValueError, match=message):
        interval_metrics(y, bounds)


def test_prediction_set_metrics_include_empty_singleton_and_unknown_test_labels():
    rows = iter([[], ["a"], ["a", "b"], ["a"]])
    report = prediction_set_metrics(["a", "a", "b", "unseen"], rows)
    assert report == PredictionSetMetrics(
        coverage=0.5, mean_size=1, empty_rate=0.25, singleton_rate=0.5
    )


@pytest.mark.parametrize(
    ("y", "sets", "message"),
    [
        ([], [], "one-dimensional"),
        ([None], [[]], "non-missing"),
        (["a", "b"], [["a"]], "per label"),
        (["a"], ["a"], "collection"),
        (["a"], [None], "collection"),
        (["a"], None, "iterable"),
        (["a"], [["a", "a"]], "distinct"),
        (["a"], [[None]], "non-missing"),
        (["a"], [[{"label": "a"}]], "hashable"),
        (["a"], [[[1], [2]]], "one-dimensional"),
    ],
)
def test_invalid_prediction_set_metrics_inputs(y, sets, message):
    with pytest.raises(ValueError, match=message):
        prediction_set_metrics(y, sets)


def test_metrics_accept_tuple_labels_from_prediction_sets():
    class Classifier:
        classes_ = np.empty(2, dtype=object)
        classes_[:] = [("group", 1), ("group", 2)]

        def predict_proba(self, X):
            return np.asarray(X)

    X = [[1, 0], [0, 1]]
    y = Classifier.classes_.copy()
    model = ConformalClassifier(Classifier(), coverage=0.5).calibrate(X, y)
    report = prediction_set_metrics(y, model.predict_sets(X))
    assert report == PredictionSetMetrics(coverage=1, mean_size=1, empty_rate=0, singleton_rate=1)

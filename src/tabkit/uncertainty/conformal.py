"""Split conformal intervals and label sets for fitted estimators."""

import math

import numpy as np
from sklearn.exceptions import NotFittedError

from ..estimator import TabEstimator
from ..task import class_probabilities
from ._validation import finite_array, interval_bounds, label_vector, targets


def _coverage(value):
    try:
        coverage = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("coverage must be strictly between 0 and 1.") from error
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1.")
    return coverage


def _cutoff(scores, coverage, *, maximum=None):
    # Find the first attainable coverage at least as large as the request.
    # Comparing on the coverage scale avoids rounding across an integer rank.
    count = len(scores) + 1
    rank = math.floor(count * coverage)
    if rank / count < coverage:
        rank += 1
    if rank < count:
        return float(np.partition(scores, rank - 1)[rank - 1])
    if maximum is None:
        raise ValueError("Too few calibration rows for a finite interval at this coverage.")
    return maximum


def _fitted_schema(model, task):
    if isinstance(model, TabEstimator):
        if model.task != task:
            raise ValueError(f"Expected a TabKit {task} estimator.")
        if model.backend_ is None:
            raise NotFittedError("Fit the estimator before calibrating.")
        # Every successful TabEstimator.fit assigns a new schema. Keeping just the
        # schema lets refits release their previous backend and inference cache.
        return model.schema_
    return None


def _check_schema(model, schema):
    if schema is not None and model.schema_ is not schema:
        raise NotFittedError("The estimator was refit. Calibrate again.")


class ConformalRegressor:
    """Calibrate intervals for an already fitted regressor on held-out rows.

    The residual method uses point predictions. The quantile method widens
    equal-tailed intervals from predict_distribution in the original target
    scale. The marginal coverage guarantee assumes exchangeable calibration
    and future scores from the same fixed estimator and row-wise scoring rule.
    Recalibrate after refitting the regressor.
    """

    def __init__(self, regressor, *, coverage=0.9, method="residual"):
        if method not in ("residual", "quantile"):
            raise ValueError("method must be 'residual' or 'quantile'.")
        self._regressor = regressor
        self._coverage = _coverage(coverage)
        self._method = method
        tail = (1 - self._coverage) / 2
        self._levels = (tail, 1 - tail)
        if method == "quantile" and not 0 < tail < 1 - tail < 1:
            raise ValueError("coverage must yield two distinct interior quantile levels.")
        self._calibration = None

    def _bounds(self, X):
        if self._method == "residual":
            point = finite_array(self._regressor.predict(X), "Point predictions")
            if point.shape != (len(X),):
                raise ValueError("Expected one point prediction per row.")
            return np.column_stack((point, point))
        predict = getattr(self._regressor, "predict_distribution", None)
        if not callable(predict) or not getattr(
            self._regressor, "supports_distribution", True
        ):
            raise ValueError("The quantile method requires predict_distribution support.")
        distribution = predict(X, levels=self._levels)
        return interval_bounds(distribution.interval(*self._levels), len(X))

    def calibrate(self, X, y):
        """Store the finite-sample correction from an independent labeled table."""
        schema = _fitted_schema(self._regressor, "regression")
        labels = targets(y, "Calibration targets")
        if len(labels) != len(X):
            raise ValueError("Expected one calibration target per row.")
        bounds = self._bounds(X)
        with np.errstate(over="ignore"):
            scores = np.maximum(
                0, np.maximum(bounds[:, 0] - labels, labels - bounds[:, 1])
            )
        correction = _cutoff(scores, self._coverage)
        if not math.isfinite(correction):
            raise ValueError("The selected calibration score is too large for a finite interval.")
        _check_schema(self._regressor, schema)
        self._calibration = (schema, correction)
        return self

    def predict_interval(self, X):
        """Return an (n_rows, 2) array with lower and upper bounds."""
        if self._calibration is None:
            raise NotFittedError("Call calibrate before predicting intervals.")
        schema, correction = self._calibration
        _check_schema(self._regressor, schema)
        base = self._bounds(X)
        with np.errstate(over="ignore", under="ignore"):
            bounds = base + [-correction, correction]
            interval_bounds(bounds, len(X))
            if correction:
                # A rounded subtraction can tie the cutoff even when the exact
                # distance is slightly larger. Pad the score before inverting it.
                padded = np.nextafter(correction, np.inf)
                limit = np.finfo(bounds.dtype).max
                bounds = np.clip(base + [-padded, padded], -limit, limit)
        _check_schema(self._regressor, schema)
        return bounds


class ConformalClassifier:
    """Calibrate label sets for an already fitted probabilistic classifier.

    Ranks classes by the score 1 - p(class). The marginal coverage guarantee
    assumes exchangeable scores from the same fixed estimator and row-wise
    scoring rule, with future labels among the fitted classes. Recalibrate
    after refitting the classifier.
    """

    def __init__(self, classifier, *, coverage=0.9):
        self._classifier = classifier
        self._coverage = _coverage(coverage)
        self._calibration = None

    def _classes(self):
        classes = getattr(self._classifier, "classes_", None)
        if classes is None:
            raise NotFittedError("Fit the classifier before calibrating.")
        classes = label_vector(classes, "Fitted classes")
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise ValueError("Expected at least two distinct fitted classes.")
        return classes

    def _scores(self, X, classes):
        raw = np.asarray(self._classifier.predict_proba(X))
        # Keep accepting numeric object arrays from external estimators.
        if raw.dtype.kind not in "iuf" or raw.dtype.itemsize > 8:
            raw = finite_array(raw, "Probabilities")
        # Negating gives the same score order and preserves tiny probabilities.
        return -class_probabilities(raw, len(classes), rows=len(X))

    def calibrate(self, X, y):
        """Store the finite-sample cutoff from an independent labeled table."""
        schema = _fitted_schema(self._classifier, "classification")
        classes = self._classes().copy()
        labels = label_vector(y, "Calibration labels")
        if len(labels) != len(X):
            raise ValueError("Expected one calibration label per row.")

        columns = {label: index for index, label in enumerate(classes)}
        try:
            indices = [columns[label] for label in labels]
        except KeyError as error:
            raise ValueError("Calibration labels must belong to the fitted classes.") from error

        scores = self._scores(X, classes)[np.arange(len(labels)), indices]
        cutoff = _cutoff(scores, self._coverage, maximum=0.0)
        _check_schema(self._classifier, schema)
        self._calibration = (schema, classes, cutoff)
        return self

    def _calibrated(self):
        if self._calibration is None:
            raise NotFittedError("Call calibrate before predicting label sets.")
        schema, classes, cutoff = self._calibration
        _check_schema(self._classifier, schema)
        if not np.array_equal(classes, self._classes()):
            raise NotFittedError("The fitted class order changed. Calibrate again.")
        return schema, classes, cutoff

    @property
    def classes_(self):
        """Class labels in prediction-mask column order."""
        return self._calibrated()[1].copy()

    def _prediction_mask(self, X):
        schema, classes, cutoff = self._calibrated()
        mask = self._scores(X, classes) <= cutoff
        _check_schema(self._classifier, schema)
        return classes, mask

    def predict_mask(self, X):
        """Return a Boolean inclusion mask with columns ordered as classes_."""
        return self._prediction_mask(X)[1]

    def predict_sets(self, X):
        """Return the original class labels included for each row."""
        classes, mask = self._prediction_mask(X)
        return [classes[row] for row in mask]

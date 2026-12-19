"""Independent targets sharing frozen parameter storage where supported."""

# MultiOutputClassifier follows scikit-learn's interface and the multi-output
# example in TabPFN Extensions. See docs/extensions/multioutput.md#references.

from contextlib import ExitStack
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from .context import PreparedContext
from .estimator import TabEstimator
from .modeling_outputs import fitted_tensor_output
from .selection import _check_support
from .task import (
    ClassificationPrediction,
    TabSchema,
    class_probabilities,
    classification_labels,
    regression_targets,
)


def _columns(X, y, *, classification=False):
    if isinstance(y, pd.DataFrame):
        if not y.columns.is_unique:
            raise ValueError("Target names must be unique")
        names = tuple(y.columns)
        targets = y
    else:
        # Preserve label types across columns of a heterogeneous list of rows.
        if classification and isinstance(y, (list, tuple)):
            y = np.asarray(y, dtype=object)
        targets = y if torch.is_tensor(y) else np.asarray(y)
        names = None
    if targets.ndim != 2 or targets.shape[0] != len(X) or not all(targets.shape):
        raise ValueError("Expected targets of shape [rows, outputs]")
    columns = [
        targets.iloc[:, i] if names else targets[:, i] for i in range(targets.shape[1])
    ]
    return names or tuple(range(len(columns))), columns


class _MultiOutput(BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        return tags

    def _fit_contexts(self, X, names, contexts):
        # A failed refit leaves a previously fitted set of contexts usable.
        with ExitStack() as stack:
            fitted = tuple(stack.enter_context(context) for context in contexts)
            n_features = X.shape[1] if hasattr(X, "shape") else np.shape(X)[1]
            self.clear()
            self.contexts_ = fitted
            self.n_features_in_ = n_features
            self.n_outputs_ = len(fitted)
            self.target_names_ = names
            stack.pop_all()
        return self

    def clear(self):
        for context in self.__dict__.pop("contexts_", ()):
            context.close()
        for name in ("n_features_in_", "n_outputs_", "target_names_", "classes_"):
            self.__dict__.pop(name, None)
        return self


class MultiOutputRegressor(RegressorMixin, _MultiOutput):
    """Fit one independent context per target using the same estimator template."""

    def fit(self, X, y, *, categorical_columns=None):
        if not isinstance(self.estimator, TabEstimator) or self.estimator.task != "regression":
            raise ValueError("Provide a TabKit regressor")
        _check_support(X, y)
        names, columns = _columns(X, y)
        for column in columns:
            regression_targets(column, len(X))
        return self._fit_contexts(X, names, (
            self.estimator.prepare_context(X, column, categorical_columns=categorical_columns)
            for column in columns
        ))

    def predict(self, X):
        check_is_fitted(self, "contexts_")
        return np.column_stack([context.predict_point(X) for context in self.contexts_])

    def predict_distribution(self, X, **options):
        """Return one marginal regression prediction per target, in target order."""
        check_is_fitted(self, "contexts_")
        if not self.estimator.supports_distribution:
            raise ValueError("This regressor has no predictive distribution")
        return tuple(context.predict(X, **options) for context in self.contexts_)

    def predict_tensor(self, X):
        """Stack differentiable point predictions in target order."""
        check_is_fitted(self, "contexts_")
        scores = [context.predict_tensor(X).scores.reshape(-1) for context in self.contexts_]
        return fitted_tensor_output(torch.stack(scores, dim=1), classes=None)


class _ConstantTarget:
    def __init__(self, schema, classes):
        self.schema = schema
        self.classes = classes.copy()

    def predict(self, X):
        self.schema.align(X, preserve_tensor=True)
        return ClassificationPrediction(np.ones((len(X), 1)), self.classes.copy())


class _FittedClassifier:
    def __init__(self, model, classes):
        from .ensemble.fitted import FittedClassifierEnsemble
        from .ensemble.oof import _class_order

        self.model = FittedClassifierEnsemble([model])
        self.order = _class_order(self.model, classes)

    def predict(self, X):
        probabilities = self.model.predict_proba(deepcopy(X))
        return ClassificationPrediction(probabilities[:, self.order], self.model.classes_[self.order])


class MultiOutputClassifier(ClassifierMixin, _MultiOutput):
    """Fit one independent classifier per target, including binary label indicators."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        return tags

    def set_params(self, **params):
        if params:
            self.clear()
        return super().set_params(**params)

    def _prepare(self, X, column, classes, categorical_columns):
        if len(classes) == 1:
            schema, _ = TabSchema.fit(X, categorical_columns, preserve_tensor=True)
            state = _ConstantTarget(schema, classes)
        elif isinstance(self.estimator, TabEstimator):
            return self.estimator.prepare_context(X, column, categorical_columns=categorical_columns)
        else:
            from .ensemble.oof import _fit

            model = _fit(self.estimator, X, column, categorical_columns, groups=None)
            state = _FittedClassifier(model, classes)
        return PreparedContext(state, kind="fitted_estimator", rows=len(X))

    def fit(self, X, y, *, categorical_columns=None):
        from .ensemble._validation import _estimator_kind

        if _estimator_kind(self.estimator) not in (None, "classifier") or not (
            callable(getattr(self.estimator, "fit", None))
            and callable(getattr(self.estimator, "predict_proba", None))
        ):
            raise ValueError("Provide a classifier with fit and predict_proba")
        _check_support(X, y)
        if X is y or (
            isinstance(X, pd.DataFrame) and isinstance(y, pd.DataFrame)
            and any(X[name].equals(y[name]) for name in X.columns.intersection(y.columns))
        ):
            raise ValueError("Keep target columns out of the feature table")
        names, columns = _columns(X, y, classification=True)
        labels = []
        for column in columns:
            values = classification_labels(column, len(X))
            if values.dtype == object:
                inferred = pd.Series(values).infer_objects().to_numpy()
                if not np.array_equal(inferred.astype(object), values):
                    raise ValueError("Label coercion would change class identities")
                values = inferred
            if values.dtype.kind == "f" and not np.isfinite(values).all():
                raise ValueError("Expected finite class labels")
            check_classification_targets(values)
            labels.append(values.copy())
        classes = [np.unique(values) for values in labels]
        if categorical_columns is not None:
            categorical_columns = tuple(categorical_columns)
        self._fit_contexts(X, names, (
            self._prepare(X, column, order, categorical_columns)
            for column, order in zip(labels, classes)
        ))
        self.classes_ = classes
        return self

    def predict_distribution(self, X):
        """Return one categorical distribution per target in fitted column order."""
        check_is_fitted(self, "contexts_")
        predictions = []
        for context, classes in zip(self.contexts_, self.classes_, strict=True):
            prediction = context.predict(X)
            if not np.array_equal(prediction.classes, classes):
                raise ValueError("The fitted class order changed. Refit the classifier.")
            class_probabilities(prediction.probabilities, len(classes), rows=len(X))
            predictions.append(prediction)
        return tuple(predictions)

    def predict_proba(self, X):
        """Return a list of probability matrices with columns ordered as classes_[i]."""
        return [prediction.probabilities for prediction in self.predict_distribution(X)]

    def predict(self, X):
        labels = [prediction.labels for prediction in self.predict_distribution(X)]
        if len({column.dtype.kind for column in labels}) > 1:
            labels = [column.astype(object) for column in labels]
        return np.column_stack(labels)

    def score(self, X, y, sample_weight=None):
        """Fraction of rows on which all targets are correct."""
        from .ensemble._validation import _check_rows, _normalize_weights

        check_is_fitted(self, "contexts_")
        _check_rows(X, y)
        if sample_weight is not None:
            _check_rows(X, sample_weight)
            sample_weight = _normalize_weights(sample_weight, len(X))
        names, columns = _columns(X, y, classification=True)
        if len(columns) != self.n_outputs_ or (
            isinstance(y, pd.DataFrame) and names != self.target_names_
        ):
            raise ValueError("Expected the fitted target columns in order")
        predictions = self.predict(X)
        matches = [
            predictions[:, i] == classification_labels(column, len(X))
            for i, column in enumerate(columns)
        ]
        return float(np.average(np.all(matches, axis=0), weights=sample_weight))

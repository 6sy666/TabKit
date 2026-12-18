"""Independent numerical targets sharing the release's frozen parameter storage."""

from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from .estimator import TabEstimator
from .modeling_outputs import fitted_tensor_output
from .task import regression_targets


class MultiOutputRegressor(RegressorMixin, BaseEstimator):
    """Fit one independent context per target using the same estimator template."""

    def __init__(self, estimator):
        self.estimator = estimator

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        return tags

    def fit(self, X, y, *, categorical_columns=None):
        if not isinstance(self.estimator, TabEstimator) or self.estimator.task != "regression":
            raise ValueError("Provide a TabKit regressor")
        if isinstance(y, pd.DataFrame):
            if not y.columns.is_unique:
                raise ValueError("Target names must be unique")
            if hasattr(X, "index") and isinstance(X.index, pd.Index) and not X.index.equals(y.index):
                raise ValueError("Target index must match X in order")
            names = tuple(y.columns)
            targets = y
        else:
            targets = y if torch.is_tensor(y) else np.asarray(y)
            names = None
        if targets.ndim != 2 or targets.shape[0] != len(X) or not targets.shape[1]:
            raise ValueError("Expected targets of shape [rows, outputs]")
        columns = [
            targets.iloc[:, i] if names else targets[:, i] for i in range(targets.shape[1])
        ]
        for column in columns:
            regression_targets(column, len(X))
        # A failed refit leaves a previously fitted set of contexts usable.
        with ExitStack() as stack:
            contexts = tuple(
                stack.enter_context(self.estimator.prepare_context(
                    X, column, categorical_columns=categorical_columns
                ))
                for column in columns
            )
            self.clear()
            self.contexts_ = contexts
            self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else np.shape(X)[1]
            self.n_outputs_ = len(columns)
            self.target_names_ = names or tuple(range(self.n_outputs_))
            stack.pop_all()
        return self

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

    def clear(self):
        for context in self.__dict__.pop("contexts_", ()):
            context.close()
        for name in ("n_features_in_", "n_outputs_", "target_names_"):
            self.__dict__.pop(name, None)
        return self

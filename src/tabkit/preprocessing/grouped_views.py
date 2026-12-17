# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
from __future__ import annotations

import random
from typing import List, Optional

import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin

from .ensemble import IndexShuffler, grouped_batches, grouped_member_views
from .sklearn import (
    PreprocessingPipeline as PreprocessingPipeline,
)
from .sklearn import (
    UniqueFeatureFilter,
    validate_data,
)
from .transforms import fit_array_views


class Shuffler(IndexShuffler):
    def shuffle(self, n_estimators):
        # Existing TabICL callers restart their seeded sequence on each call.
        self.rng_ = random.Random(self.random_state)
        return super().shuffle(n_estimators)


class EnsembleGenerator(TransformerMixin, BaseEstimator):
    """Generate ensemble variants for robust tabular prediction with TabICL."""

    def __init__(
        self,
        classification: bool,
        n_estimators: int,
        norm_methods: str | List[str] | None = None,
        feat_shuffle_method: str = "latin",
        class_shuffle_method: str = "shift",
        outlier_threshold: float = 4.0,
        random_state: Optional[int] = None,
        preprocessing=None,
        merge_views=False,
        power_device=None,
    ):
        self.merge_views = merge_views
        self.power_device = power_device
        self.preprocessing = preprocessing
        self.classification = classification
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method

        assert class_shuffle_method in ["none", "shift", "random", "latin"], (
            "Invalid class shuffle method."
        )
        self.class_shuffle_method = class_shuffle_method

        self.outlier_threshold = outlier_threshold
        self.random_state = random_state

    def fit(self, X, y):
        """Create ensemble configurations and fit preprocessing pipelines."""
        if isinstance(X, torch.Tensor):
            if X.ndim != 2 or X.shape[0] != len(y) or not X.shape[1]:
                raise ValueError("Expected a feature matrix with one row per target")
        else:
            validate_data(self, X, y)

        if self.norm_methods is None:
            self.norm_methods_ = ["none", "power"]
        else:
            if isinstance(self.norm_methods, str):
                self.norm_methods_ = [self.norm_methods]
            else:
                self.norm_methods_ = self.norm_methods

        # Filter unique features
        self.unique_filter_ = UniqueFeatureFilter()
        X = self.unique_filter_.fit_transform(X)

        self.y_ = y

        # override n_features_in_ to account for unique feature filtering
        self.n_features_in_ = X.shape[1]
        if self.classification:
            self.n_classes_ = len(np.unique(y))

        self.rng_ = random.Random(self.random_state)
        self.ensemble_configs_, self.feature_shuffles_, y_patterns = (
            self._generate_ensemble()
        )

        if self.classification:
            self.class_shuffles_ = y_patterns

        # Fit preprocessing pipelines
        self.preprocessors_ = fit_array_views(
            X,
            self.ensemble_configs_,
            self.preprocessing,
            self.random_state,
            release_pipeline=lambda method: PreprocessingPipeline(
                normalization_method=method,
                outlier_threshold=self.outlier_threshold,
                random_state=self.random_state,
                power_device=self.power_device,
            ),
        )
        return self

    def _generate_ensemble(self):
        return grouped_member_views(
            n_features=self.n_features_in_,
            n_classes=self.n_classes_ if self.classification else None,
            feature_shuffle=self.feat_shuffle_method,
            class_shuffle=self.class_shuffle_method,
            seed=self.random_state,
            rng=self.rng_,
            transforms=self.norm_methods_,
            count=self.n_estimators,
            preprocessing=self.preprocessing,
            # The released recipe visits transforms in Python set iteration order.
            method_order=set,
        )

    def batches(self, query, *, mode, batch_size, feature_mask=None):
        """Fit and prediction share the same bounded groups, including across views."""
        keep = None
        if query is not None:
            query = self.unique_filter_.transform(query)
        if feature_mask is not None:
            # A masked column is absent from both the support and the query view.
            keep = ~feature_mask[self.unique_filter_.features_to_keep_]
            if not np.any(keep):
                raise ValueError(
                    "No observed query features remain after filtering constant support columns"
                )
            query = np.where(keep, query, 0.0)

        yield from grouped_batches(
            self.ensemble_configs_, self.preprocessors_, query,
            None if mode == "test" else self.y_, batch_size,
            query_only=mode == "test", merge_views=self.merge_views, keep=keep,
        )

    def release_support(self):
        """The fitted feature maps suffice for queries once a KV cache exists."""
        self.y_ = None
        for processor in self.preprocessors_.values():
            processor.X_transformed_ = None

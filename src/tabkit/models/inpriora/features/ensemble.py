# Adapted from Inpriora (dde547d), Copyright 2026 Ant Group. See ../NOTICE.
# Accepts the library numerical preprocessing configuration.
"""Ensemble view construction."""

from __future__ import annotations

import os
import random
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ....preprocessing.ensemble import fitted_rows, grouped_member_views, member_arrays, support_query_rows
from ....preprocessing.transforms import fit_array_views
from .pipeline import FEATURE_NORMALIZERS, FeaturePipeline, UniqueFeatureFilter
from .rank import RankReference
from .validation import check_features

class EnsembleBuilder(BaseEstimator, TransformerMixin):
    """Build normalized and shuffled views of a training table."""

    def __init__(
        self,
        classification: bool,
        n_estimators: int = 8,
        norm_methods: Optional[List[str]] = None,
        feature_shuffle: str = "latin",
        class_shuffle: str = "shift",
        outlier_threshold: float = 4.0,
        random_seed: Optional[int] = 0,
        yeojohnson_device: Optional[str] = None,
        preprocessing=None,
    ) -> None:
        self.preprocessing = preprocessing
        self.classification = classification
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feature_shuffle = feature_shuffle
        self.class_shuffle = class_shuffle
        self.outlier_threshold = outlier_threshold
        self.random_seed = random_seed
        self.yeojohnson_device = yeojohnson_device

    def _resolve_norm_methods(self) -> List[str]:
        if self.preprocessing is not None:
            return list(self.preprocessing.transforms)
        if self.norm_methods is None:
            methods = ["none", "power"] if self.classification else ["none"]
        elif isinstance(self.norm_methods, str):
            methods = [self.norm_methods]
        else:
            methods = list(self.norm_methods)
        for method in methods:
            if method not in FEATURE_NORMALIZERS:
                raise ValueError(f"Unsupported normalization method {method!r}.")
        return methods

    def fit(self, X, y):
        """Fit preprocessing pipelines and generate ensemble configurations."""
        X = check_features(X)
        y = np.asarray(y)
        self.norm_methods_ = self._resolve_norm_methods()

        self.unique_filter_ = UniqueFeatureFilter()
        X = self.unique_filter_.fit_transform(X)
        self.X_ = X
        self.y_ = y
        self.n_features_in_ = X.shape[1]
        self.rank_reference_ = RankReference.fit(X)
        self.train_rank_ = self._rank(X, True)
        if self.classification:
            self.n_classes_ = len(np.unique(y))

        self.rng_ = random.Random(self.random_seed)
        (
            self.ensemble_configs_,
            self.feature_shuffles_,
            self.class_shuffles_,
        ) = self._generate()

        self.preprocessors_ = fit_array_views(
            X,
            self.ensemble_configs_,
            self.preprocessing,
            self.random_seed,
            release_pipeline=lambda method: FeaturePipeline(
                normalization_method=method,
                outlier_threshold=self.outlier_threshold,
                random_state=self.random_seed,
                yeojohnson_device=self.yeojohnson_device,
            ),
        )
        return self

    def _generate(self):
        return grouped_member_views(
            n_features=self.n_features_in_,
            n_classes=self.n_classes_ if self.classification else None,
            feature_shuffle=self.feature_shuffle,
            class_shuffle=self.class_shuffle,
            seed=self.random_seed,
            rng=self.rng_,
            transforms=self.norm_methods_,
            count=self.n_estimators,
            preprocessing=self.preprocessing,
        )

    @property
    def n_estimators_actual(self) -> int:
        return sum(len(configs) for configs in self.ensemble_configs_.values())

    def transform(
        self,
        X=None,
        mode: str = "both",
        return_ranks: bool = True,
    ) -> Dict[str, Tuple[np.ndarray, ...]]:
        """Return per-normalization ensemble views.

        Parameters
        ----------
        X : array-like, optional
            Test features. Required for ``mode`` in ``("both", "test")``.
        mode : {"both", "train", "test"}, default="both"
            Which views to return.
        return_ranks : bool, default=True
            Include the per-cell rank channel.
        """
        check_is_fitted(self, "ensemble_configs_")
        if mode not in ("both", "train", "test"):
            raise ValueError(f"Unknown transform mode {mode!r}.")

        query = None
        ranks = self.train_rank_ if return_ranks and mode != "test" else None
        if mode != "train":
            if X is None:
                raise ValueError(f"X is required when mode={mode!r}.")
            query = self.unique_filter_.transform(X)
            ranks = support_query_rows(ranks, self._rank(query, return_ranks))

        data = OrderedDict()
        for method, configs in self.ensemble_configs_.items():
            values = fitted_rows(self.preprocessors_[method], query, query_only=mode == "test")
            shuffles, patterns = zip(*configs, strict=True)
            arrays = member_arrays(
                values,
                shuffles,
                targets=None if mode == "test" else self.y_,
                class_orders=patterns if self.classification else None,
                ranks=ranks,
            )
            data[method] = tuple(value for value in arrays if value is not None)
        return data

    def _rank(self, X, return_ranks: bool):
        if not return_ranks:
            return None
        if isinstance(X, torch.Tensor):
            return self.rank_reference_.transform_tensor(X).float()
        use_torch = (
            self.yeojohnson_device is not None
            and torch.cuda.is_available()
            and os.environ.get("INPRIORA_TORCH_PREPROCESS", "1").lower()
            not in ("0", "false", "no", "off")
        )
        if use_torch:
            values = torch.as_tensor(X, device=self.yeojohnson_device)
            ranks = self.rank_reference_.transform_tensor(values).cpu().numpy()
        else:
            ranks = self.rank_reference_.transform(X)
        return np.asarray(ranks, dtype=np.float32)

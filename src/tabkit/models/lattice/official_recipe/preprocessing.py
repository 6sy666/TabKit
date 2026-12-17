# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License; see NOTICE and
# src/lattice/_model/LICENSE.

from __future__ import annotations

import random
import itertools
from collections import OrderedDict
from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ....preprocessing.ensemble import grouped_batches
from ....preprocessing.grouped_views import Shuffler
from ....preprocessing.sklearn import (
    CustomStandardScaler as CustomStandardScaler,
    OutlierRemover as OutlierRemover,
    PreprocessingPipeline as _PreprocessingPipeline,
    RTDLQuantileTransformer as RTDLQuantileTransformer,
    TransformToNumerical as _TransformToNumerical,
    UniqueFeatureFilter as _UniqueFeatureFilter,
)
from ....preprocessing.validation import validate_data


class TransformToNumerical(_TransformToNumerical):
    """Keep the release's dtype selection and empty-column handling."""

    categorical_dtypes = ("string", "object", "category", "boolean")

    def __init__(self, verbose=False, categorical_indices=None):
        super().__init__(
            verbose, categorical_indices=categorical_indices, keep_empty_features=False
        )


class UniqueFeatureFilter(_UniqueFeatureFilter):
    # The legacy Lattice recipe handles an empty feature block downstream.
    keep_one = False


class PreprocessingPipeline(_PreprocessingPipeline):
    promote_float16 = False


def global_shuffle_pairs(widths, n_classes, feat_method, class_method, random_state):
    """Allocate permutation pairs globally, without replacement until exhausted.

    SVD views have a different width and therefore a separate valid permutation
    space. Preprocessing branches of the same width share one allocation pool.
    """
    rng = random.Random(random_state)
    labels = (
        Shuffler(n_classes, class_method, random_state=random_state).shuffle(len(widths))
        if n_classes else [None]
    )
    labels = list(dict.fromkeys(None if p is None else tuple(p) for p in labels))
    result = [None] * len(widths)
    for width in dict.fromkeys(widths):
        positions = [i for i, value in enumerate(widths) if value == width]
        features = Shuffler(width, feat_method, random_state=random_state).shuffle(len(positions))
        features = list(dict.fromkeys(tuple(p) for p in features))
        capacity = len(features) * len(labels)
        selected = []
        while len(selected) < len(positions):
            selected.extend(rng.sample(range(capacity), min(capacity, len(positions) - len(selected))))
        for position, index in zip(positions, selected):
            result[position] = (list(features[index // len(labels)]), labels[index % len(labels)])
    return result


class EnsembleGenerator(TransformerMixin, BaseEstimator):
    """Generate ensemble variants for robust tabular prediction with LatticeModel.

    This class creates diverse data variants through:

    1. Applying different normalization techniques.
    2. Permuting feature orders to exploit position-invariance in transformer
       architectures.
    3. For classification: Shuffling class labels to prevent overfitting to
       specific class index patterns.

    Parameters
    ----------
    classification : bool
        Whether to generate ensembles for classification tasks.

    n_estimators : int
        Number of ensemble variants to generate.

    norm_methods : str or list[str] or None, default=None
        Normalization methods to apply:
        - ``'none'``: No normalization.
        - ``'power'``: Yeo-Johnson power transform.
        - ``'quantile'``: Transform feature distribution to approximately
          Gaussian, using the empirical quantiles.
        - ``'quantile_rtdl'``: Version of the quantile transform used
          typically in papers by the RTDL group.
        - ``'robust'``: Scale using median and quantiles.
        If set to None, ``['none', 'power']`` will be applied.

    feat_shuffle_method : str, default='latin'
        Feature permutation strategy:
        - ``'none'``: No shuffling and preserve original feature order.
        - ``'shift'``: Circular shifting.
        - ``'random'``: Random permutation.
        - ``'latin'``: Latin square patterns.

    class_shuffle_method : str, default='shift'
        Class label permutation strategy for classification tasks
        (``classification=True``):
        - ``'none'``: No shuffling and preserve original class labels.
        - ``'shift'``: Circular shifting.
        - ``'random'``: Random permutation.
        - ``'latin'``: Latin square patterns.

    outlier_threshold : float, default=4.0
        Z-score threshold for outlier detection and clipping. Values with
        :math:`|z| > \text{threshold}` are considered outliers.

    random_state : int or None, default=None
        Seed for reproducible ensemble generation.

    ensemble_mode : {"global", "legacy"}, default="legacy"
        Allocate permutation pairs globally before assigning preprocessing, or
        preserve the historical cross-branch reuse policy.

    Attributes
    ----------
    n_features_in_ : int
        Number of input features after filtering.

    n_classes_ : int
        Number of unique target classes for classification.

    unique_filter_ : UniqueFeatureFilter
        Filter that removes features with only one unique value.

    preprocessors_ : dict
        Maps normalization methods to fitted preprocessing pipelines.

    ensemble_configs_ : OrderedDict
        Generated ensemble configurations, organized by normalization method.
        Keys are normalization methods and values are lists of
        ``(X_shuffle, y_pattern)`` tuples, where ``y_pattern`` is a class
        shuffle for classification or ``None`` for regression.

    feature_shuffles_ : OrderedDict
        Maps normalization methods to lists of feature index permutations.

    class_shuffles_ : OrderedDict
        Maps normalization methods to lists of class index permutations for
        classification.

    X_ : ndarray
        Training feature data after filtering.

    y_ : ndarray
        Training target values.
    """

    def __init__(
        self,
        classification: bool,
        n_estimators: int,
        norm_methods: str | List[str] | None = None,
        feat_shuffle_method: str = "latin",
        class_shuffle_method: str = "shift",
        outlier_threshold: float = 4.0,
        random_state: Optional[int] = None,
        ensemble_mode: str = "legacy",
    ):
        self.classification = classification
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method

        assert class_shuffle_method in ["none", "shift", "random", "latin"], "Invalid class shuffle method."
        self.class_shuffle_method = class_shuffle_method

        self.outlier_threshold = outlier_threshold
        self.random_state = random_state
        self.ensemble_mode = ensemble_mode

    def fit(self, X, y):
        """Create ensemble configurations and fit preprocessing pipelines.

        This method:

        1. Removes features with only one unique value.
        2. Generates diverse ensemble configurations.
        3. Fits preprocessing pipelines for each normalization method.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training feature data.

        y : array-like of shape (n_samples,)
            Training target values.

        Returns
        -------
        self : EnsembleGenerator
            Fitted generator.
        """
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

        self.X_ = X
        self.y_ = y

        # override n_features_in_ to account for unique feature filtering
        self.n_features_in_ = X.shape[1]
        if self.classification:
            self.n_classes_ = len(np.unique(y))

        self.rng_ = random.Random(self.random_state)
        self.ensemble_configs_, self.feature_shuffles_, y_patterns = self._generate_ensemble()

        if self.classification:
            self.class_shuffles_ = y_patterns

        # Fit preprocessing pipelines
        self.preprocessors_ = {}
        for norm_method in self.ensemble_configs_:
            if norm_method not in self.preprocessors_:
                preprocessor = PreprocessingPipeline(
                    normalization_method=norm_method,
                    outlier_threshold=self.outlier_threshold,
                    random_state=self.random_state,
                )
                preprocessor.fit(X)
                self.preprocessors_[norm_method] = preprocessor

        return self

    def _generate_ensemble(self):
        """Create diverse ensemble configurations grouped by normalization method.

        Returns
        -------
        ensemble_configs : OrderedDict
            Maps normalization methods to shuffle configs.

        X_shuffle_dict : OrderedDict
            Maps normalization methods to lists of feature shuffle patterns.

        y_pattern_dict : OrderedDict
            Maps normalization methods to lists of class shuffles for
            classification or ``None`` patterns for regression.
        """

        if self.ensemble_mode not in ("global", "legacy"):
            raise ValueError("ensemble_mode must be 'global' or 'legacy'.")
        if self.ensemble_mode == "global":
            pairs = global_shuffle_pairs(
                [self.n_features_in_] * self.n_estimators,
                self.n_classes_ if self.classification else 0,
                self.feat_shuffle_method, self.class_shuffle_method, self.random_state,
            )
            configs = OrderedDict()
            for i, pair in enumerate(pairs):
                method = self.norm_methods_[i % len(self.norm_methods_)]
                configs.setdefault(method, []).append(pair)
            return (
                configs,
                OrderedDict((key, [p for p, _ in values]) for key, values in configs.items()),
                OrderedDict((key, [p for _, p in values]) for key, values in configs.items()),
            )

        # Generate feature shuffle patterns
        feat_shuffler = Shuffler(
            n_elements=self.n_features_in_, method=self.feat_shuffle_method, random_state=self.random_state
        )
        X_shuffles = feat_shuffler.shuffle(self.n_estimators)

        if self.classification:
            # For classification, generate class shuffle patterns
            class_shuffler = Shuffler(
                n_elements=self.n_classes_, method=self.class_shuffle_method, random_state=self.random_state
            )
            y_patterns = class_shuffler.shuffle(self.n_estimators)
        else:
            y_patterns = [None]

        # Create configurations combining feature and target patterns
        shuffle_configs = list(itertools.product(X_shuffles, y_patterns))
        self.rng_.shuffle(shuffle_configs)

        shuffle_norm_configs = list(itertools.product(shuffle_configs, self.norm_methods_))
        shuffle_norm_configs = shuffle_norm_configs[: self.n_estimators]

        # Reorganize configs so that those with the same normalization method are grouped together
        used_methods = list(set([config[1] for config in shuffle_norm_configs]))

        ensemble_configs = OrderedDict()
        X_shuffle_dict = OrderedDict()
        y_pattern_dict = OrderedDict()

        for method in used_methods:
            shuffle_configs = [config[0] for config in shuffle_norm_configs if config[1] == method]
            X_shuffle_dict[method] = [config[0] for config in shuffle_configs]
            y_pattern_dict[method] = [config[1] for config in shuffle_configs]
            ensemble_configs[method] = shuffle_configs

        return ensemble_configs, X_shuffle_dict, y_pattern_dict

    def transform(self, X=None, mode="both", feature_mask=None):
        """Create ensemble data variants for in-context learning.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features) or None
            Test input data. Required when mode is ``'both'`` or ``'test'``.
            Can be ``None`` when mode is ``'train'``.

        mode : str, default='both'
            Controls what data is returned:

            - ``'both'``: Combines training and test data. Returns
              ``OrderedDict`` mapping normalization methods to
              ``(X_ensemble[n_variants, n_train+n_test, n_features], y_ensemble[n_variants, n_train])``.
            - ``'train'``: Returns only preprocessed and shuffled training
              data. Returns ``OrderedDict`` mapping normalization methods to
              ``(X_train_ensemble[n_variants, n_train, n_features], y_ensemble[n_variants, n_train])``.
            - ``'test'``: Returns only preprocessed and shuffled test data.
              Returns ``OrderedDict`` mapping normalization methods to
              ``(X_test_ensemble[n_variants, n_test, n_features],)``.

        feature_mask : ndarray of shape (n_original_features,) or None, default=None
            Boolean mask where ``True`` indicates masked (all-NaN) columns in
            the *original* feature space (before ``UniqueFeatureFilter``).  When
            provided, masked columns are dropped from both preprocessed training
            and test data, and feature shuffles are remapped to the reduced
            ``[0, K)`` space.  A transient ``masked_feature_shuffles_``
            attribute is stored for the caller to retrieve the remapped shuffles.

        Returns
        -------
        OrderedDict
            Dictionary mapping normalization methods to data tuples.
        """

        check_is_fitted(self, ["ensemble_configs_"])
        assert mode in ("both", "train", "test"), f"Invalid mode: {mode}"

        query = None
        if mode != "train":
            if X is None:
                raise ValueError("Query data is required in test and both modes")
            query = self.unique_filter_.transform(X)
        keep = None
        if feature_mask is not None:
            keep = ~feature_mask[self.unique_filter_.features_to_keep_]
            self.masked_feature_shuffles_ = OrderedDict()
            if query is not None:
                query = np.where(keep, np.asarray(query, dtype=np.float64), 0.0)

        batches = grouped_batches(
            self.ensemble_configs_, self.preprocessors_, query,
            None if mode == "test" else self.y_, batch_size=None,
            query_only=mode == "test", keep=keep,
        )
        data = OrderedDict()
        for method, (_, xs, ys, orders, _) in zip(self.ensemble_configs_, batches, strict=True):
            if keep is not None:
                self.masked_feature_shuffles_[method] = list(orders)
            data[method] = (xs,) if mode == "test" else (xs, ys)
        return data

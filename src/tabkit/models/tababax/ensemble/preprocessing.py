# This file is based on TabICL v2 and has been modified by TabAbax.
# https://github.com/soda-inria/tabicl
#
# Original copyright:
# Copyright (c) 2025, Soda team @ Inria
#
# TabAbax modifications:
# Copyright (c) 2026 TabAbax
#
# The original TabICL-derived portions remain under BSD-3-Clause.
# See NOTICE and LICENSES/BSD-3-Clause.txt.

"""TabAbax uses grouped TabICL views with optional per-member support rows."""

from collections import OrderedDict

import numpy as np
from sklearn.utils.validation import check_is_fitted

from ....preprocessing.column_ops import gather_columns
from ....preprocessing.ensemble import support_query_rows
from ....preprocessing.grouped_views import EnsembleGenerator as GroupedViews
from ....preprocessing.sklearn import TransformToNumerical as OrdinalEncoder


class TransformToNumerical(OrdinalEncoder):
    categorical_dtypes = ("string", "object", "category", "boolean")


class EnsembleGenerator(GroupedViews):
    """Expose one array per transform in release order, including sampled contexts."""

    def transform(self, X=None, mode="both"):
        check_is_fitted(self, ["ensemble_configs_"])
        if mode not in ("train", "test", "both"):
            raise ValueError(f"Invalid mode: {mode}")
        if mode != "train" and X is None:
            raise ValueError("X is required when mode is 'test' or 'both'")
        index = getattr(self, "_context_row_index", None)
        if index is not None and mode != "test":
            return self._sampled(X, mode, np.asarray(index, dtype=np.int64))

        query = None if mode == "train" else X
        batches = self.batches(query, mode=mode, batch_size=None)
        return OrderedDict(
            (method, (xs,) if mode == "test" else (xs, ys))
            for method, (_, xs, ys, _, _) in zip(
                self.ensemble_configs_, batches, strict=True
            )
        )

    def _sampled(self, X, mode, index):
        query = self.unique_filter_.transform(X) if mode == "both" else None
        data = OrderedDict()
        member = 0
        for method, configs in self.ensemble_configs_.items():
            processor = self.preprocessors_[method]
            test = processor.transform(query) if query is not None else None
            features, targets = [], []
            for order, pattern in configs:
                rows = index[member % len(index)]
                member += 1
                values = support_query_rows(processor.X_transformed_[rows], test)
                features.append(gather_columns(values, order, order="F"))
                target = self.y_[rows]
                if self.classification:
                    target = np.asarray(pattern)[target.astype(int)]
                targets.append(target)
            data[method] = (np.stack(features), np.stack(targets))
        return data

# Adapted from MIT-licensed TabSwift and TabArena; see NOTICE.
"""Numerical transforms and feature permutations for the released TabSwift recipe."""

from __future__ import annotations

import numpy as np

from ...preprocessing.sklearn import (
    PreprocessingPipeline as _PreprocessingPipeline,
    UniqueFeatureFilter as _UniqueFeatureFilter,
)


class UniqueFeatureFilter(_UniqueFeatureFilter):
    keep_one = False


class PreprocessingPipeline(_PreprocessingPipeline):
    """TabSwift bounds the normalized values before fitting the outlier remover."""

    finite_bound = float(np.finfo(np.float32).max) / 4
    promote_float16 = False

#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Plot partial dependence and individual conditional expectations."""

from sklearn.inspection import PartialDependenceDisplay


def partial_dependence_plots(
    estimator,
    X,
    features,
    *,
    grid_resolution=20,
    kind="average",
    target_class=None,
    ax=None,
    **options,
):
    """Plot partial dependence or ICE using the fitted prediction interface."""
    classifier = callable(getattr(estimator, "predict_proba", None))
    if classifier and target_class is not None:
        labels = estimator.classes_
        if target_class not in labels or (
            len(labels) == 2 and target_class != labels[1]
        ):
            raise ValueError("Choose a fitted label. Binary plots use classes_[1].")
    return PartialDependenceDisplay.from_estimator(
        estimator,
        X,
        features=features,
        grid_resolution=grid_resolution,
        kind=kind,
        target=target_class,
        response_method="predict_proba" if classifier else "auto",
        method="brute",
        ax=ax,
        **options,
    )

#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0
# SPDX-License-Identifier: Apache-2.0
# Adapted for TabKit from https://github.com/PriorLabs/tabpfn-extensions
# See THIRD_PARTY_LICENSES.md#prediction-extensions for the revision and modifications.
"""Read training-row attention from a fitted TabPFN 3.5 decoder."""

from numbers import Integral

import numpy as np
from sklearn.exceptions import NotFittedError

from ..uncertainty._validation import label_vector


def _weights(values):
    weights = np.asarray(values)
    if (
        weights.ndim != 2
        or not all(weights.shape)
        or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError(
            "Expected nonnegative decoder weights summing to one per query."
        )
    return weights


def get_decoder_readout(estimator, X, *, average_over_estimators=True):
    """Return attention mass per query and the corresponding fit row positions."""
    if not isinstance(average_over_estimators, bool):
        raise TypeError("average_over_estimators must be Boolean.")
    if not len(X):
        raise ValueError("Provide at least one query.")
    read = getattr(estimator, "get_attention_readout", None)
    if read is None:
        raise NotFittedError("Provide a fitted native classifier.")
    weights, indices = read(X, layer="decoder", average_over_estimators=average_over_estimators)
    for member in weights if not average_over_estimators else (weights,):
        _weights(member)
    return weights, indices


def class_vote(weights, y_train, classes=None):
    """Sum a two-dimensional readout by aligned training labels."""
    weights = _weights(weights)
    y = label_vector(y_train, "Training labels")
    labels = np.unique(y_train) if classes is None else label_vector(classes, "Classes")
    if (
        len(y) != weights.shape[1]
        or len(set(labels)) != len(labels)
        or set(labels) != set(y)
    ):
        raise ValueError("Training labels and classes must match the readout.")
    return np.stack([weights[:, y == label].sum(1) for label in labels], axis=1), labels


def plot_decoder_readout(
    weights, queries, train_features, test_features, y_train, *, top_k=20
):
    """Plot training-row votes and query positions in a two-dimensional projection."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    weights = _weights(weights)
    train, test = np.asarray(train_features), np.asarray(test_features)
    _, classes = class_vote(weights, y_train)
    if (
        train.ndim != 2
        or test.ndim != 2
        or train.shape[1] != test.shape[1]
        or weights.shape != (len(test), len(train))
        or min(train.shape) < 2
    ):
        raise ValueError(
            "Supply aligned tables with at least two features and two training rows."
        )
    if (
        not len(queries)
        or any(
            isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(test)
            for i in queries
        )
        or isinstance(top_k, bool)
        or not isinstance(top_k, Integral)
        or top_k < 1
    ):
        raise ValueError("Invalid queries or top_k.")
    projection = PCA(n_components=2, svd_solver="full").fit(train)
    support, query = projection.transform(train), projection.transform(test)
    fig, axes = plt.subplots(
        1,
        len(queries),
        squeeze=False,
        figsize=(4 * len(queries), 4),
        layout="constrained",
    )
    for ax, i in zip(axes[0], queries, strict=True):
        chosen = np.argsort(-weights[i])[:top_k]
        for label in classes:
            rows = chosen[np.asarray(y_train)[chosen] == label]
            ax.scatter(
                *support[rows].T,
                s=15 + 600 * weights[i, rows],
                label=str(label),
                alpha=0.7,
            )
        ax.scatter(*query[i], marker="*", s=150, color="black", label="Query")
        ax.set_title(f"Query {i}")
        ax.legend()
    return fig

"""Optional SMOTE within a fixed classification context budget."""

# Uses imbalanced-learn's SMOTE, SMOTENC and SMOTEN implementations.
# See docs/extensions/imbalanced-classification.md#references for the source.

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..tab_tensor import TabTensor
from ..task import TabSchema


def smote_plan(rows, ids, seed):
    """Reserve slots for missing examples, preferring real rows for any remainder."""
    selected = ids[rows]
    counts = np.bincount(selected)
    share, extra = divmod(len(rows), len(counts))
    goal = np.full_like(counts, share)
    # When only one class has spare examples, other classes can still
    # receive remainder slots through synthesis.
    goal[np.argsort(counts <= share, kind="stable")[:extra]] += 1
    missing = np.flatnonzero(counts < goal)
    if not len(missing):
        return rows, {}, None
    if counts[missing].min() < 2:
        raise ValueError("SMOTE needs at least two real examples per oversampled class.")

    rng = np.random.default_rng(seed)
    keep = np.ones(len(rows), dtype=bool)
    for label in np.flatnonzero(counts > goal):
        positions = np.flatnonzero(selected == label)
        drop = rng.choice(positions, counts[label] - goal[label], replace=False)
        keep[drop] = False
    strategy = {int(i): int(goal[i]) for i in missing}
    return rows[keep], strategy, int(rng.integers(2**32))


def smote_sample(X, ids, categorical_columns, strategy, seed, k_neighbors):
    """Fit the neighbor representation only on retained real rows."""
    try:
        from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC
    except ImportError as error:
        raise ImportError("For SMOTE, install 'tfmkit[smote]'.") from error

    schema, frame = TabSchema.fit(X, categorical_columns, preserve_tensor=True)
    if isinstance(frame, TabTensor):
        frame = frame.to_pandas()
    if frame.isna().any().any():
        raise ValueError("Impute missing features within each training fold before SMOTE.")

    # Positional codes keep mixed column names and categorical dtypes out of
    # the neighbor search. Float inputs prevent truncating interpolated values.
    data = np.empty(frame.shape, dtype=float)
    levels = {}
    numeric = []
    for i, name in enumerate(schema.columns):
        if name in schema.categorical:
            data[:, i], levels[i] = pd.factorize(frame[name])
        else:
            numeric.append(i)
            data[:, i] = frame[name].to_numpy(dtype=float)
    if numeric:
        if not np.isfinite(data[:, numeric]).all():
            raise ValueError("SMOTE requires finite numeric features.")
        scaler = StandardScaler()
        data[:, numeric] = scaler.fit_transform(data[:, numeric])

    k = min(k_neighbors, min(np.bincount(ids)[list(strategy)]) - 1)
    options = dict(sampling_strategy=strategy, random_state=seed, k_neighbors=int(k))
    if not levels:
        sampler = SMOTE(**options)
    elif not numeric:
        sampler = SMOTEN(**options)
    else:
        sampler = SMOTENC(categorical_features=list(levels), **options)
    augmented, labels = sampler.fit_resample(data, ids)
    synthetic = augmented[len(ids):]
    if numeric:
        synthetic[:, numeric] = scaler.inverse_transform(synthetic[:, numeric])
    if not np.isfinite(synthetic).all():
        raise ValueError("SMOTE produced non-finite features.")
    extra = pd.DataFrame(synthetic, columns=frame.columns)
    for i, values in levels.items():
        extra[schema.columns[i]] = values.take(synthetic[:, i].astype(np.intp))
    result = pd.concat([frame, extra], ignore_index=True)
    return (result if schema.named else result.to_numpy()), labels

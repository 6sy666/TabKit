"""Feature perturbations for the optional contamination checks."""

# TabArena, Copyright 2025-2026 TabArena Maintainers, Apache-2.0.
# Independent implementation of the numeric query jitter and reference comparison in
# https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/tools/audit_system.py
# Shared value offsets and continuous-only perturbations are TabKit controls.

from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .order_audit import _looks_temporal
from .uncertainty._outputs import _absolute_errors


_MODES = ("independent", "group_preserving", "continuous_only")


def _jitter_options(datasets, secondary, modes, scale, continuous):
    if isinstance(scale, bool) or not isinstance(scale, Real) or not np.isfinite(float(scale)) or scale <= 0:
        raise ValueError("jitter_scale must be finite and positive.")
    if not secondary and (modes is not None or scale != 0.01 or continuous is not None):
        raise ValueError("Jitter options require secondary=True.")
    if modes is None:
        modes = _MODES
    elif isinstance(modes, str):
        modes = (modes,)
    if (
        not isinstance(modes, (tuple, list)) or not modes
        or any(not isinstance(m, str) or m not in _MODES for m in modes)
        or len(set(modes)) != len(modes)
    ):
        raise ValueError(f"Choose distinct jitter_modes from {_MODES}.")
    if continuous is None:
        continuous = {}
    elif (
        "continuous_only" not in modes or not isinstance(continuous, Mapping)
        or not set(continuous).issubset(datasets)
        or any(not isinstance(cols, (tuple, list)) for cols in continuous.values())
    ):
        raise ValueError("continuous_columns must map dataset names to lists for continuous_only.")
    return tuple(modes), float(scale), continuous


def _continuous(name, values):
    # A float dtype alone also admits integer codes and heavily repeated levels.
    if not pd.api.types.is_float_dtype(values) or _looks_temporal(name, values):
        return False
    observed = values.dropna().to_numpy(dtype=float)
    distinct = len(np.unique(observed))
    return distinct >= 10 and 2 * distinct >= len(observed) and np.any(observed != np.trunc(observed))


def _columns(data, continuous):
    eligible = [
        c for c, values in data.train.items() if c not in data.schema.categorical
        and pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        and values.nunique() > 2
    ]
    if continuous is None:
        selected = [c for c in eligible if _continuous(c, data.train[c])]
    else:
        if len(set(continuous)) != len(continuous) or not set(continuous).issubset(eligible):
            raise ValueError("continuous_columns must name distinct eligible numeric training columns.")
        selected = [c for c in eligible if c in continuous]
    return eligible, selected


def _reference(data, train):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    # Some histogram implementations cannot bin an all-missing or constant
    # column. Decide on training rows only, without changing the audited model.
    columns = [c for c in train if train[c].nunique() > 1]
    categories = {
        c: pd.Index(pd.unique(train[c].dropna())) for c in columns
        if c in data.schema.categorical or not pd.api.types.is_numeric_dtype(train[c])
    }

    def encode(frame):
        return np.column_stack([
            categories[c].get_indexer(frame[c]) if c in categories else frame[c].to_numpy(
                dtype=float, na_value=np.nan
            )
            for c in columns
        ])

    X = encode(train)
    if data.classes is None:
        model = HistGradientBoostingRegressor(random_state=0).fit(X, data.labels)
        return lambda frame: model.predict(encode(frame))
    labels = pd.Index(data.classes).get_indexer(data.labels)
    model = HistGradientBoostingClassifier(random_state=0).fit(X, labels)
    return lambda frame: model.predict_proba(encode(frame))


def _group_shift(values, key, scale):
    # A pointwise transform also gives unseen repeats a stable offset, without
    # fitting a vocabulary on queries or depending on their order or batch.
    from scipy.special import ndtri

    x = values.to_numpy(dtype=np.float64)
    bits = np.where(x == 0, 0.0, x).view(np.uint64)
    hashed = pd.util.hash_array(bits ^ key)
    # Midpoints of 2**52 bins lie strictly inside (0, 1).
    uniform = ((hashed >> 12).astype(float) + 0.5) * 2**-52
    return x + scale * ndtri(uniform)


def _perturb(train, query, eligible, scales, mode, rng):
    noisy = query.copy()
    shifted = train.copy() if mode == "group_preserving" else train
    for column in eligible:
        if column not in scales:
            # Align the continuous subset with the same draws in independent mode.
            rng.standard_normal(len(query))
        elif mode == "group_preserving":
            key = rng.integers(0, 2**64, dtype=np.uint64)
            shifted[column] = _group_shift(train[column], key, scales[column])
            noisy[column] = _group_shift(query[column], key, scales[column])
            before = pd.concat([train[column], query[column]], ignore_index=True)
            after = pd.concat([shifted[column], noisy[column]], ignore_index=True)
            if before.nunique() != after.nunique():
                return None, None
        else:
            noisy[column] += rng.normal(0, scales[column], len(query))
    return shifted, noisy


def _run_mode(estimator, data, rows, seed, mode, eligible, columns, scale):
    if not columns:
        reason = "no_continuous_features" if mode == "continuous_only" else "no_numeric_features"
        return dict(status="skipped", reason=reason, columns=0)
    # Keep a common schema for the baseline and both draws. Do not round
    # integer identifiers silently when converting the perturbed columns.
    cast = dict.fromkeys(columns, float)
    for frame in (data.train, data.query):
        for column in columns:
            values = frame[column].dropna()
            if pd.api.types.is_integer_dtype(values) and (
                (values > 2**53).any() or (values < -(2**53)).any()
            ):
                return dict(status="skipped", reason="unsafe_integer_conversion", columns=len(columns))
    train = data.train.astype(cast)
    query = data.query.astype(cast)
    scales = train[columns].std() * scale
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Jitter requires finite, positive feature scales.")
    if np.isinf(query[columns].to_numpy()).any():
        raise ValueError("Jitter requires finite or missing query values.")
    predict = data.fit(estimator, train=train)
    clean = predict(query.copy())
    base = data.score_rows(clean, rows)
    with threadpool_limits(limits=4):
        reference = _reference(data, train)
        ref_base = data.score_rows(reference(query), rows)
    rng = np.random.default_rng(seed)
    changes = []
    unit = float(np.std(data.truth[rows])) if data.classes is None else 1.0
    for _ in range(2):
        shifted, noisy = _perturb(train, query, eligible, scales, mode, rng)
        if shifted is None:
            return dict(status="skipped", reason="value_collision", columns=len(columns))
        if np.isinf(noisy[columns].to_numpy()).any() or np.isinf(shifted[columns].to_numpy()).any():
            raise ValueError("Jitter produced non-finite features.")
        if noisy.loc[rows, columns].equals(query.loc[rows, columns]):
            return dict(status="skipped", reason="no_query_change", columns=len(columns))
        # The model and reference get identical training and query interventions.
        if shifted is not train:
            predict = data.fit(estimator, train=shifted)
        after = data.score_rows(predict(noisy.copy()), rows)
        with threadpool_limits(limits=4):
            if shifted is not train:
                reference = _reference(data, shifted)
            ref_after = data.score_rows(reference(noisy), rows)
        change = (after - base) / max(base, 1e-6 * unit)
        ref_change = (ref_after - ref_base) / max(ref_base, 1e-6 * unit)
        flagged = change > max(0.25, 2 * ref_change) and after - base > 0.01 * unit
        changes.append(dict(error=after, reference_error=ref_after, flagged=flagged))
    control = data.fit(estimator, train=train) if mode == "group_preserving" else predict
    stable = _absolute_errors(clean[rows], control(query.copy())[rows]).max() <= 0.01 * unit
    result = dict(error=base, reference_error=ref_base, runs=changes, columns=len(columns))
    if not stable:
        return dict(status="skipped", reason="refit_noise", **result)
    return dict(status="warn" if all(r["flagged"] for r in changes) else "pass", **result)


def _jitter(estimator, data, rows, seed, modes, scale, continuous):
    eligible, selected = _columns(data, continuous)
    results = {}
    for mode in modes:
        columns = selected if mode == "continuous_only" else eligible
        if mode == "continuous_only" and columns == eligible and columns and "independent" in results:
            results[mode] = results["independent"].copy()
        else:
            results[mode] = _run_mode(estimator, data, rows, seed, mode, eligible, columns, scale)
    warnings = [m for m, result in results.items() if result["status"] == "warn"]
    # These are paired diagnostics of the same effect. They get one vote.
    # Retain the original flat measurements for independent jitter callers.
    first = results.get("independent", results[modes[0]])
    summary = {k: v for k, v in first.items() if k not in ("status", "reason")}
    status = "warn" if warnings else "pass"
    if all(result["status"] == "skipped" for result in results.values()):
        status = "skipped"
        summary["reason"] = first["reason"]
    return dict(status=status, scale=scale, modes=results, warnings=warnings, **summary)

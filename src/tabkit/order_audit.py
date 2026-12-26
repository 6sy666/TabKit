"""Check prediction sensitivity to row and feature order on a fixed split."""

import re
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import has_fit_parameter

from . import __version__
from .ensemble._validation import _check_rows, _estimator_kind, _numbers
from .ensemble.fitted import FittedClassifierEnsemble
from .ensemble.oof import _class_order, _estimators, _fresh_clone, _targets
from .selection import _check_support
from .tab_tensor import TabTensor
from .task import TabSchema
from .uncertainty._outputs import _absolute_errors
from .uncertainty._validation import label_vector


_TIME_NAME = re.compile(
    r"(^|[^a-z])(date|time|datetime|timestamp|ts|year|month|epoch)([^a-z]|$)", re.I
)
_DATE = re.compile(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:$|[ T])")


def _looks_temporal(name, values):
    if _TIME_NAME.search(re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))):
        return True
    if values.dtype.kind in "Mm" or isinstance(values.dtype, pd.PeriodDtype):
        return True
    if pd.api.types.is_numeric_dtype(values.dtype):
        return False
    if pd.api.types.infer_dtype(values) in {"datetime", "datetime64", "date", "time"}:
        return True
    return bool(pd.Series(values, dtype="string").str.match(_DATE).any())


def _time_axis(frame):
    """Conservative hints only. Task metadata takes precedence over inference."""
    index = frame.index
    return any(_looks_temporal(name, values) for name, values in frame.items()) or any(
        _looks_temporal(name, index.get_level_values(i)) for i, name in enumerate(index.names)
    )


def _blocks(frame, groups):
    if groups is None:
        return [np.arange(len(frame))] if len(frame) > 1 else []
    _check_rows(frame, groups)
    labels = label_vector(groups, "Groups")
    if len(labels) != len(frame):
        raise ValueError("Provide one group per row.")
    codes = pd.factorize(labels)[0]
    ordered = np.argsort(codes, kind="stable")
    offsets = np.cumsum(np.bincount(codes))
    return [block for block in np.split(ordered, offsets[:-1]) if len(block) > 1]


def _shuffle(rng, positions, blocks, *, cover):
    order = positions.copy()
    for block in blocks:
        permuted = rng.permutation(block)
        if cover:
            # Move every eligible position once, including rare rows in small groups.
            order[permuted] = np.roll(permuted, 1)
            continue
        # Later draws allow multiple cycles and some fixed points.
        while np.array_equal(block, permuted):
            permuted = rng.permutation(block)
        order[block] = permuted
    return order


def _options(seed, repeats, atol, rtol=0.0):
    for name, value, minimum in (("repeats", repeats, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}.")
    for name, value in (("atol", atol), ("rtol", rtol)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")


def _kind(estimator):
    kind = _estimator_kind(estimator)
    if kind is None:
        return "classifier" if callable(getattr(estimator, "predict_proba", None)) else "regressor"
    if kind not in ("classifier", "regressor"):
        raise TypeError("Expected a classifier or regressor.")
    return kind


def _tables(X, y, X_query, categorical_columns):
    _check_support(X, y)
    if isinstance(X_query, TabTensor) and X_query.support_rows not in (None, 0):
        raise ValueError("Pass only query rows. The table contains support rows.")
    if any(np.ma.is_masked(value) for value in (X, y, X_query)):
        raise ValueError("Features and targets must not contain masked values.")
    schema, train = TabSchema.fit(X, categorical_columns)
    query = schema.align(X_query)
    if not len(query):
        raise ValueError("Provide at least one query row.")
    return schema, train, query


def _point_prediction(model, query):
    values = model.predict(query)
    _check_rows(query, values)
    if np.ma.is_masked(values) or np.shape(values) != (len(query),):
        raise ValueError("Expected one unmasked point prediction per query row.")
    return _numbers(values, "Predictions").astype(float)


def _fit_predictor(estimator, train, labels, classes, *, named, categorical, groups=None):
    model = _fresh_clone(estimator)
    # A cloned Pipeline can still reuse a fitted transform from its disk cache.
    for step in _estimators(model):
        if isinstance(step, Pipeline):
            step.memory = None
    kwargs = {}
    if groups is not None and has_fit_parameter(model, "groups"):
        kwargs["groups"] = groups.copy()
    if categorical is not None:
        if not has_fit_parameter(model, "categorical_columns"):
            raise TypeError("The estimator must accept categorical_columns in fit.")
        # Positional category flags must follow the feature, even after a permutation.
        kwargs["categorical_columns"] = (
            list(categorical) if named else train.columns.get_indexer(categorical).tolist()
        )
    if not named:
        train = train.to_numpy(copy=True)
    model.fit(train, labels, **kwargs)
    if classes is not None:
        checked = FittedClassifierEnsemble([model])
        order = _class_order(checked, classes)

    def predict(query):
        if not named:
            query = query.to_numpy(copy=True)
        if classes is not None:
            return checked.predict_proba(query)[:, order]
        return _point_prediction(model, query)

    return predict


def _compare(reference, prediction, atol, rtol):
    delta = _absolute_errors(reference, prediction)
    with np.errstate(over="ignore"):
        changed = delta > atol + rtol * np.abs(reference)
    flips = None
    if reference.ndim == 2:
        changed = changed.any(axis=1)
        flips = float(np.mean(reference.argmax(axis=1) != prediction.argmax(axis=1)))
    largest = float(delta.max())
    return dict(
        max_abs_change=largest,
        mean_abs_change=largest * float((delta / largest).mean()) if largest else 0.0,
        changed_fraction=float(changed.mean()),
        argmax_flip_fraction=flips,
        flagged=bool(changed.any() or flips),
    )


def audit_prediction_order(
    estimator, X, y, X_query, *, groups=None, query_groups=None, temporal=None,
    repeats=3, seed=0, atol=1e-6, rtol=1e-5, categorical_columns=None,
):
    """Refit a fresh estimator or feature pipeline on each ordering of a fixed split.

    Supply raw features and training targets only. Group IDs restrict permutations
    separately on each side. Set temporal=True for ordered tasks even when the
    timestamp has been removed. None checks common timestamp hints automatically.
    False explicitly declares exchangeability. The seed controls permutations only.

    Return a JSON-compatible report. A change on an unshuffled refit takes
    precedence over order sensitivity. See docs/extensions/prediction-order.md.
    """
    _options(seed, repeats, atol, rtol)
    if temporal is not None and not isinstance(temporal, (bool, np.bool_)):
        raise TypeError("temporal must be True, False or None.")
    report = dict(
        protocol="prediction-order-v3", tabkit=__version__, estimator=type(estimator).__name__,
        seed=int(seed), repeats=int(repeats), atol=float(atol), rtol=float(rtol),
        temporal=None if temporal is None else bool(temporal), checks={},
    )
    if temporal:
        return dict(report, status="skipped", reason="temporal_task")
    schema, train, query = _tables(X, y, X_query, categorical_columns)
    if temporal is None and (_time_axis(train) or _time_axis(query)):
        return dict(report, status="skipped", reason="timestamp_detected")

    kind = _kind(estimator)
    if not schema.named:
        # A positional table can still have indexed targets and groups.
        _check_rows(y, groups)
    labels = _targets(train if schema.named else X, y, kind == "classifier")
    classes = pd.unique(labels) if kind == "classifier" else None
    rows, queries, columns = map(np.arange, (len(train), len(query), train.shape[1]))
    blocks = {
        "train_rows": _blocks(train if schema.named else X, groups),
        "query_rows": _blocks(query if schema.named else X_query, query_groups),
        "columns": [columns] if len(columns) > 1 else [],
    }
    report.update(
        task=kind, train_rows=len(train), query_rows=len(query), columns=len(columns),
        grouped_train=groups is not None, grouped_query=query_groups is not None,
        train_missing_fraction=float(train.isna().to_numpy().mean()),
        query_missing_fraction=float(query.isna().to_numpy().mean()),
        skipped_axes=[name for name, parts in blocks.items() if not parts],
    )
    if not any(blocks.values()):
        return dict(report, status="skipped", reason="no_permutable_axis")

    def take(frame, index, features):
        # Keep row identity outside the pipeline, even with duplicate pandas indices.
        return frame.iloc[index, features].reset_index(drop=True)

    def predict(tr, te, features):
        fitted = _fit_predictor(
            estimator, take(train, tr, features), labels[tr], classes,
            named=schema.named, categorical=schema.categorical if categorical_columns is not None else None,
            groups=None if groups is None else np.asarray(groups, dtype=object)[tr],
        )
        values = fitted(take(query, te, features))
        restored = np.empty_like(values)
        restored[te] = values
        return restored

    rng = np.random.default_rng(seed)
    original = (rows, queries, columns)
    reference = predict(*original)

    def compare(order):
        return _compare(reference, predict(*order), float(atol), float(rtol))

    report["control"] = compare(original)
    checks = report["checks"]
    for repeat in range(repeats):
        shuffled = list(original)
        for i, (name, parts) in enumerate(blocks.items()):
            if parts:
                order = list(original)
                order[i] = shuffled[i] = _shuffle(rng, original[i], parts, cover=repeat == 0)
                checks.setdefault(name, []).append(compare(order))
        if sum(map(bool, blocks.values())) > 1:
            checks.setdefault("joint", []).append(compare(shuffled))
    report["final_control"] = compare(original)
    report["flagged_repeats"] = {
        axis: sum(run["flagged"] for run in runs) for axis, runs in checks.items()
    }
    report["flip_only"] = [
        axis for axis, runs in checks.items()
        if report["flagged_repeats"][axis] and not any(run["changed_fraction"] for run in runs)
    ]
    flagged = any(report["flagged_repeats"].values())
    report["status"] = "sensitive" if flagged else "stable"
    if report["control"]["flagged"] or report["final_control"]["flagged"]:
        report["status"] = "unstable"
    return report

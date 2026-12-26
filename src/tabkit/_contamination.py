"""Screen for an unusually strong advantage of the published feature order."""

# TabArena, Copyright 2025-2026 TabArena Maintainers, Apache-2.0.
# Column-order probe independently implemented for TabKit estimators.
# https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/tools/audit_contamination.py
# Caller-supplied raw splits, repeat controls and stricter confirmation. See THIRD_PARTY_LICENSES.md.

import zlib
from collections.abc import Mapping
from math import factorial
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import __version__
from .ensemble._validation import _check_rows
from .ensemble.oof import _targets
from .order_audit import _kind, _options, _predict, _tables
from .task import TabTask, query_label_ids
from .uncertainty._outputs import _absolute_errors


_WARN = 0.12
_LARGE = 0.25
_MIN_TABLES = 5


def _orders(width, count, seed, name):
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    original = list(range(width))
    orders = [original, original[::-1]]
    # Avoid an unbounded search on narrow inputs, or a factorial on wide ones.
    total = min(count + 2, factorial(width)) if width < 10 else count + 2
    while len(orders) < total:
        candidate = rng.permutation(width).tolist()
        if candidate not in orders:
            orders.append(candidate)
    return orders


def _measure(metric, truth, prediction):
    if metric == "rmse":
        errors = _absolute_errors(truth, prediction)
        largest = float(errors.max())
        return largest * float(np.sqrt(np.mean((errors / largest) ** 2))) if largest else 0.0
    if metric == "1-auc":
        return 1.0 - float(roc_auc_score(truth, prediction[:, 1]))
    true_class = prediction[np.arange(len(truth)), truth]
    return -float(np.log(np.maximum(true_class, np.finfo(float).eps)).mean())


def _prepare(task, classification):
    if not isinstance(task, TabTask) or task.y_query is None:
        raise ValueError("Supply TabTask splits with held-out labels in y_query.")
    schema, train, query = _tables(
        task.x_context, task.y_context, task.x_query, task.categorical_columns
    )
    _check_rows(task.x_query, task.y_query)
    if np.ma.is_masked(task.y_query):
        raise ValueError("Test labels must not be masked.")
    labels = _targets(task.x_context, task.y_context, classification)
    if classification:
        classes = pd.unique(labels)
        truth = query_label_ids(task.y_query, len(query), classes)
        metric = "1-auc" if len(classes) == 2 else "log_loss"
        if metric == "1-auc" and len(np.unique(truth)) < 2:
            raise ValueError("AUC needs both classes on each test split.")
        eps = 1e-3
    else:
        classes = None
        truth = _targets(task.x_query, task.y_query, False)
        metric = "rmse"
        spread = float(np.std(truth, ddof=1)) if len(truth) > 1 else 0.0
        if not np.isfinite(spread):
            raise ValueError("Target spread must be finite.")
        eps = max(1e-6 * (spread or 1.0), np.finfo(float).tiny)

    def error(estimator, order):
        # Evaluation labels stay outside every fit, transform and predict call.
        prediction = _predict(
            estimator, train.iloc[:, order].reset_index(drop=True), labels.copy(),
            query.iloc[:, order].reset_index(drop=True), classes, named=schema.named,
            categorical=schema.categorical if task.categorical_columns is not None else None,
        )
        return _measure(metric, truth, prediction)

    # Reordered copies of the same test set cannot count as independent confirmation.
    rows = pd.util.hash_pandas_object(query, index=False).to_numpy()
    identity = np.sort(rows).tobytes()
    overlap = int(np.isin(rows, pd.util.hash_pandas_object(train, index=False)).sum())
    return schema, metric, error, eps, identity, overlap


def _statistics(errors, floors):
    # Average each permutation's log error ratio over splits before taking its quartile.
    matrix = np.asarray(errors)
    logs = np.log(np.maximum(matrix, np.asarray(floors)[:, None]))
    differences = logs[:, 1:] - logs[:, :1]
    per_order = differences.mean(axis=0)
    first, others = matrix[:, :1], matrix[:, 1:]
    ranks = 1 + (others < first).sum(axis=1) + 0.5 * (others == first).sum(axis=1)
    return dict(
        d_mean=float(per_order.mean()), d_low=float(np.percentile(per_order, 25)),
        d_low_per_split=np.percentile(differences, 25, axis=1).tolist(),
        rank_p=float(ranks.mean() / matrix.shape[1]), spread=float(np.abs(per_order).max()),
    )


def _probe(estimator, name, splits, count, seed):
    classification = _kind(estimator) == "classifier"
    errors, controls, floors, overlaps = [], [], [], []
    seen = set()
    for task in splits:
        schema, metric, error, floor, identity, overlap = _prepare(task, classification)
        if not errors:
            if len(schema.columns) < 2:
                return dict(status="skipped", reason="one_feature"), None
            first = schema, metric
            orders = _orders(len(schema.columns), count, seed, name)
        elif (schema, metric) != first:
            raise ValueError("All splits of a dataset must share a schema and metric.")
        if identity in seen:
            return dict(status="skipped", reason="repeated_test_rows"), None
        seen.add(identity)
        baseline = error(estimator, orders[0])
        control = error(estimator, orders[0])
        controls.append(control)
        errors.append([baseline] + [error(estimator, order) for order in orders[1:]])
        floors.append(floor)
        overlaps.append(overlap)
    stats = _statistics(errors, floors)
    drift = np.abs(
        np.log(np.maximum(controls, floors)) - np.log(np.maximum(np.asarray(errors)[:, 0], floors))
    )
    report = dict(
        metric=metric, errors=errors, controls=controls, floors=floors, overlap_rows=overlaps,
        n_splits=len(errors), n_orders=len(orders), orders=orders,
        control_drift=float(drift.max()), **stats,
    )
    if report["control_drift"] > 0.03:
        report.update(status="unstable", reason="refit_noise")
    return report, seen


def _center(values):
    median = float(np.median(values))
    mad = max(0.03, 1.4826 * float(np.median(np.abs(np.asarray(values) - median))))
    return dict(median=median, mad=mad)


def _decision(stats, center, invariant, *, confirmed):
    z = (stats["d_mean"] - center["median"]) / center["mad"]
    stats["z"] = z
    suspect = stats["d_low"] >= _LARGE or (stats["d_mean"] >= _WARN and z >= 3)
    if center["median"] >= _WARN:
        return "warn", "unreliable_center"
    if (
        confirmed and stats["n_splits"] >= 3 and stats["rank_p"] <= 0.2 and z >= 3
        and stats["d_low"] >= _WARN and min(stats["d_low_per_split"]) > 0
        and not any(stats["overlap_rows"])
    ):
        return "fail", "confirmed_order_advantage"
    if suspect:
        return "warn", "order_advantage"
    if invariant:
        return "info", "order_probe_has_low_power"
    return "pass", "no_order_outlier"


def audit_contamination(estimator, datasets, *, seed=0, random_orders=3, confirm_orders=9):
    """Compare the original, reversed and random feature orders across datasets.

    Supply a mapping from dataset names to a TabTask or sequence of TabTask
    splits, each with y_query. Use one seeded estimator configuration and
    one task family. Choose a single member without feature shifts if possible.
    A failure warrants investigation. Passing cannot rule out contamination.
    """
    _options(seed, random_orders, 0)
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValueError("Supply a nonempty mapping of dataset names to splits.")
    if (
        isinstance(confirm_orders, bool) or not isinstance(confirm_orders, Integral)
        or not random_orders < confirm_orders <= 1000
    ):
        raise ValueError("Use more confirmation than screening orders, up to 1000.")
    screens, reports, splits, seen = {}, {}, {}, set()
    for name, tasks in datasets.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Use nonempty dataset names.")
        splits[name] = [tasks] if isinstance(tasks, TabTask) else list(tasks)
        if not splits[name]:
            raise ValueError("Supply at least one split per dataset.")
        screen, identities = _probe(estimator, name, splits[name][:1], random_orders, seed)
        reports[name] = screen
        if "status" in screen:
            continue
        if seen.intersection(identities):
            screen.update(status="skipped", reason="duplicate_dataset")
            continue
        seen.update(identities)
        screens[name] = screen

    pool = [s["d_mean"] for s in screens.values()]
    calibration = {}
    if len(pool) >= _MIN_TABLES:
        calibration["pooled"] = _center(pool)
        for metric in sorted({s["metric"] for s in screens.values()}):
            values = [s["d_mean"] for s in screens.values() if s["metric"] == metric]
            if len(values) >= _MIN_TABLES:
                calibration[metric] = _center(values)
    invariant = bool(pool and np.median([s["spread"] for s in screens.values()]) < 0.005)
    for name, screen in screens.items():
        if not calibration:
            screen.update(status="skipped", reason="insufficient_calibration")
            continue
        center = calibration.get(screen["metric"], calibration["pooled"])
        status, reason = _decision(screen, center, invariant, confirmed=False)
        if status == "warn" and reason == "order_advantage":
            result, _ = _probe(estimator, name, splits[name], confirm_orders, seed)
            result["screen"] = screen.copy()
            if "status" not in result:
                status, reason = _decision(result, center, invariant, confirmed=True)
                if status in ("pass", "info"):
                    status, reason = "info", "inconsistent_confirmation"
                result.update(status=status, reason=reason)
            reports[name] = result
        else:
            screen.update(status=status, reason=reason)
    return dict(
        protocol="column-contamination-v1", tabkit=__version__, seed=int(seed),
        estimator=type(estimator).__name__, calibration=calibration, datasets=reports,
        flagged=[k for k, r in reports.items() if r["status"] in ("warn", "fail")],
        skipped=[k for k, r in reports.items() if r["status"] in ("skipped", "unstable")],
    )

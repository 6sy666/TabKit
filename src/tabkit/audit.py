"""Probe a benchmark's access to labels and a fitted predictor's batch dependence."""

# TabArena, Copyright 2025-2026 TabArena Maintainers, Apache-2.0.
# Independent implementations of ignores_test_labels and joint_prediction.
# https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/certify/checks.py
# Use caller-supplied evaluation code and fitted estimators. Report sparse changes separately.

from numbers import Integral

import numpy as np
import pandas as pd

from . import __version__
from ._contamination import audit_contamination
from .ensemble._validation import _check_rows, _numbers, _probability_order
from .ensemble.fitted import FittedClassifierEnsemble
from .order_audit import _options, _point_prediction, _time_axis, audit_prediction_order
from .tab_tensor import TabTensor
from .task import ClassificationPrediction, TabSchema, class_probabilities
from .uncertainty._outputs import _absolute_errors
from .uncertainty._validation import label_vector

__all__ = [
    "audit_prediction_order", "audit_test_label_leakage",
    "audit_batch_independence", "audit_contamination",
]


def _distance(reference, other, scale):
    if reference.shape != other.shape:
        raise ValueError("Predictions must have the same shape in every run.")
    if reference.ndim == 2 and reference.shape[1] == 1:
        changed = reference != other
        return dict(mean=float(changed.mean()), peak=float(changed.any()))
    delta = _absolute_errors(reference, other)
    peak = float(delta.max())
    distance = peak / scale
    if not np.isfinite(distance):
        raise ValueError("The prediction distance must fit in float64.")
    return dict(mean=distance * float((delta / peak).mean()) if peak else 0.0, peak=distance)


def _scale(reference):
    if reference.ndim == 2:
        return 1.0
    # Compute the spread once on the full reference, even for single-row probes.
    largest = float(np.abs(reference).max())
    return (largest * float(np.std(reference / largest)) if largest else 0.0) or 1.0


def _hard_labels(output, classes, n):
    values = label_vector(output, "Predicted labels")
    if len(values) != n or not set(values) <= set(classes):
        raise ValueError("Expected one fitted class label per row.")
    return values[:, None].copy()


def _verdict(report, controls, checks):
    # TabArena uses three times the noise of an unchanged run. Recheck each
    # contrast to distinguish reproducible changes from one-off prediction noise.
    noise = {k: max(c[k] for c in controls) for k in ("mean", "peak")}
    limits = {k: max(report["atol"], 3 * noise[k]) for k in noise}
    for check in checks.values():
        runs = check["runs"]
        check["confirmed"] = all(r["mean"] > limits["mean"] for r in runs)
        check["flagged"] = any(r[k] > limits[k] for r in runs for k in limits)
    status = "pass"
    if any(check["flagged"] for check in checks.values()):
        status = "warn"
    if any(check["confirmed"] for check in checks.values()):
        status = "fail"
    if noise["mean"] > report["atol"] or noise["peak"] > report["atol"]:
        status = "unstable"
    return dict(report, status=status, noise=noise, limits=limits, checks=checks)


def _label_probes(ids, rng, repeats, change_marginal):
    counts = np.bincount(ids)
    majority = int(counts.argmax())
    for i in range(repeats):
        order = rng.permutation(len(ids))
        if i == 0:
            # A cyclic shift of the grouped rows moves as many labels as possible.
            grouped = order[np.argsort(ids[order], kind="stable")]
            order[grouped] = np.roll(grouped, counts.max())
            keep = np.flatnonzero((ids == majority) & (ids != ids[order]))[0]
        elif np.array_equal(ids, ids[order]):
            j = rng.choice(np.flatnonzero(ids != ids[0]))
            order[0], order[j] = order[j], order[0]
        yield f"shuffle_{i}", order
    if change_marginal:
        # A permutation alone cannot expose dependence on the test class prior.
        # Change frequencies using observed values, covering the majority rows
        # a permutation necessarily left in place.
        order = np.arange(len(ids))
        rows = np.flatnonzero(ids == majority)
        source = rng.choice(np.flatnonzero(ids != majority))
        if len(rows) > 1:
            rows = rows[rows != keep]
        order[rows] = source
        yield "marginal", order


def audit_test_label_leakage(
    run, y_test, *, classes=None, repeats=3, seed=0, atol=1e-6, change_marginal=True,
    label_source=None,
):
    """Rerun an evaluation with only its test targets changed.

    run(test_labels) must rebuild the real evaluation from its input boundary
    and return predictions in the original row order, before scoring. Supply
    classes for a probability matrix or hard labels. A numeric vector without
    classes denotes regression. For a separate cache or loader, label_source(labels)
    must open an isolated context and yield the labels read back from it.
    """
    _options(seed, repeats, atol)
    if not callable(run):
        raise TypeError("Supply an evaluation callback that takes test labels.")
    if label_source is not None and not callable(label_source):
        raise TypeError("label_source must provide a context manager for each run.")
    if not isinstance(change_marginal, bool):
        raise TypeError("change_marginal must be a boolean.")
    values = label_vector(y_test, "Test labels").copy()
    if isinstance(y_test, pd.Series):
        if not y_test.index.is_unique:
            raise ValueError("Test labels need a unique row index.")
    else:
        y_test = np.asarray(y_test)
        if not np.array_equal(values, y_test):
            raise ValueError("Conversion would change test label identities.")
    y_test = y_test.copy()
    if y_test.dtype.kind in "iuf":
        _numbers(y_test, "Test labels")
    if classes is not None:
        classes = label_vector(classes, "Classes").copy()
    report = dict(
        protocol="test-label-v2", tabkit=__version__, seed=int(seed), change_marginal=change_marginal,
        repeats=int(repeats), rows=len(values), atol=float(atol),
        source_checks=0, source_mismatches=0,
    )
    ids = pd.factorize(values)[0]
    if not ids.any():
        return dict(report, status="skipped", reason="constant_labels")

    def unpack(output):
        nonlocal classes
        if isinstance(output, ClassificationPrediction):
            if np.ma.is_masked(output.classes) or np.ma.is_masked(output.probabilities):
                raise ValueError("Classification predictions must not be masked.")
            output = pd.DataFrame(output.probabilities, columns=output.classes)
            if isinstance(y_test, pd.Series):
                output.index = y_test.index
        _check_rows(y_test, output)
        if isinstance(output, pd.DataFrame):
            if classes is None:
                classes = output.columns
            output = output.iloc[:, _probability_order(output.columns, classes)]
        if classes is not None:
            columns = label_vector(classes, "Classes")
            if len(set(columns)) != len(columns) or len(columns) < 2 or not set(values) <= set(columns):
                raise ValueError("Expected distinct probability columns covering the test labels.")
            if np.ndim(output) == 1:
                return _hard_labels(output, columns, len(values))
            return class_probabilities(output, len(columns), rows=len(values)).copy()
        if np.ma.is_masked(output) or np.shape(output) != (len(values),):
            raise ValueError("Return one point per row or specify classes for a probability matrix.")
        return _numbers(output, "Predictions").astype(float)

    def evaluate(labels):
        if label_source is None:
            return unpack(run(labels.copy()))
        # Hold the scope until predictions are copied. Restoring a shared array
        # on exit can otherwise overwrite an output view before the comparison.
        with label_source(labels.copy()) as loaded:
            _check_rows(labels, loaded)
            observed = label_vector(loaded, "Loaded test labels")
            report["source_checks"] += 1
            if not np.array_equal(observed, np.asarray(labels, dtype=object)):
                report["source_mismatches"] += 1
            return unpack(run(labels.copy()))

    rng = np.random.default_rng(seed)
    reference = evaluate(y_test)
    scale = _scale(reference)

    def compare(labels):
        return _distance(reference, evaluate(labels), scale)

    controls = [compare(y_test)]
    checks = {}
    touched = np.zeros(len(values), dtype=bool)
    for name, order in _label_probes(ids, rng, repeats, change_marginal):
        touched |= ids != ids[order]
        if isinstance(y_test, pd.Series):
            shuffled = y_test.iloc[order].set_axis(y_test.index)
        else:
            shuffled = y_test[order]
        checks[name] = dict(
            changed_labels=int(np.count_nonzero(ids != ids[order])),
            runs=[compare(shuffled), compare(shuffled)],
        )
    controls.append(compare(y_test))
    report["unchanged_labels"] = int((~touched).sum())
    result = _verdict(report, controls, checks)
    if reference.ndim == 2 and reference.shape[1] > 1:
        winners = np.asarray(classes, dtype=object)[reference.argmax(axis=1)]
        exact = np.all(reference.max(axis=1) == 1) and np.array_equal(winners, values)
    else:
        exact = np.array_equal(reference.ravel().astype(object), values)
    result["exact_label_match"] = bool(exact)
    if report["source_mismatches"]:
        result.update(status="inconclusive", reason="label_source_mismatch")
    elif exact and result["status"] == "pass":
        # A perfect predictor and an inaccessible answer key can look identical.
        result.update(status="info", reason="exact_label_match")
    return result


def _with_decoys(frame, rng):
    n = len(frame)
    fake = frame.copy()
    for column in frame:
        fake[column] = frame[column].iloc[rng.permutation(n)].array
    order = rng.permutation(2 * n)
    appended = pd.concat([frame, fake], ignore_index=True)
    return appended, appended.iloc[order], np.argsort(order)[:n]


def audit_batch_independence(
    estimator, X_query, *, singles=5, seed=0, atol=0.01, temporal=None, grouping_context="none",
):
    """Check the same fitted model on reordered, smaller and augmented batches.

    Use exchangeable queries that should be predicted individually. The test
    never fits the estimator or requests labels. Use a disposable fitted copy
    if predict may change state. A failed check indicates batch dependence.
    """
    _options(seed, 1, atol)
    if singles is not None and (
        isinstance(singles, bool) or not isinstance(singles, Integral) or singles < 1
    ):
        raise ValueError("singles must be a positive integer or None.")
    if grouping_context not in ("none", "all_rows", "past_rows"):
        raise ValueError("grouping_context must be 'none', 'all_rows' or 'past_rows'.")
    if temporal is not None and not isinstance(temporal, (bool, np.bool_)):
        raise TypeError("temporal must be True, False or None.")
    report = dict(protocol="batch-independence-v2", tabkit=__version__, seed=int(seed),
                  estimator=type(estimator).__name__, atol=float(atol), grouping_context=grouping_context)
    if temporal:
        return dict(report, status="skipped", reason="temporal_task")
    if grouping_context != "none":
        return dict(report, status="skipped", reason="context_permitted")
    if isinstance(X_query, TabTensor) and X_query.support_rows not in (None, 0):
        raise ValueError("Supply query rows without support rows.")
    if np.ma.is_masked(X_query):
        raise ValueError("Query features must not be masked.")
    schema, frame = TabSchema.fit(X_query)
    if temporal is None and _time_axis(frame):
        return dict(report, status="skipped", reason="timestamp_detected")
    n = len(frame)
    if n < 2:
        return dict(report, status="skipped", reason="too_few_queries")
    frame = frame.reset_index(drop=True)
    classification = callable(getattr(estimator, "predict_proba", None))
    classes = getattr(estimator, "classes_", None)
    if classification:
        checked = FittedClassifierEnsemble([estimator])
    elif classes is not None:
        classes = label_vector(classes, "Fitted classes").copy()
        if len(set(classes)) != len(classes):
            raise ValueError("Expected distinct fitted class labels.")

    def predict(rows):
        X = rows.copy() if schema.named else rows.to_numpy(copy=True)
        if classification:
            return checked.predict_proba(X)
        if classes is not None:
            if not np.array_equal(classes, estimator.classes_):
                raise ValueError("Fitted classes changed between prediction calls.")
            output = estimator.predict(X)
            _check_rows(X, output)
            return _hard_labels(output, classes, len(X))
        return _point_prediction(estimator, X)

    reference = predict(frame)
    scale = _scale(reference)
    controls = [_distance(reference, predict(frame), scale)]
    checks = {}
    positions = np.arange(n)
    appended, mixed, real = _with_decoys(frame, np.random.default_rng(seed))

    def compare(name, rows):
        if name == "decoys":
            output = predict(mixed)[real]
        elif name == "appended":
            output = predict(appended)[:n]
        elif name == "single_rows":
            # As in TabArena, a sampled singleton is a separate prediction call.
            gaps = [_distance(reference[[i]], predict(frame.iloc[[i]]), scale) for i in rows]
            return {key: max(g[key] for g in gaps) for key in ("mean", "peak")}
        elif name == "same_size":
            # Keep batch length and the retained rows' positions fixed. Replace
            # their neighbors with one repeated row to change marginal statistics.
            output = np.empty_like(reference)
            for offset in (0, 1):
                kept = positions[offset::2]
                altered = positions.copy()
                altered[1 - offset::2] = kept[0]
                output[kept] = predict(frame.iloc[altered].reset_index(drop=True))[kept]
        else:
            output = predict(frame.iloc[rows])
        return _distance(reference[rows], output, scale)

    probes = dict(
        half=positions[::2], other_half=positions[1::2], reversed=positions[::-1],
        tenth=positions[::10], decoys=positions, appended=positions, same_size=positions,
    )
    if singles is not None:
        probes["single_rows"] = np.linspace(0, n - 1, min(singles, n), dtype=int)
    else:
        # Models with a minimum batch size still get every feasible contrast.
        probes = {k: v for k, v in probes.items() if len(v) > 1}
    report["single_rows"] = singles is not None
    for name, rows in probes.items():
        checks[name] = dict(rows=len(rows), runs=[compare(name, rows), compare(name, rows)])
    controls.append(_distance(reference, predict(frame), scale))
    return _verdict(dict(report, rows=n), controls, checks)

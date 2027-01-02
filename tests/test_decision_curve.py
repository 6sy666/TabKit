"""Decision curve analysis: exact net benefit, baselines and input contracts."""

import numpy as np
import pandas as pd
import pytest

from tabkit.decisions import DecisionCurve, decision_curve


def _brute(y, p, thresholds, harm):
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    rows = []
    for t in np.unique(thresholds):
        treated = p >= t
        tp = int(np.count_nonzero(treated & (y == 1)))
        fp = int(np.count_nonzero(treated & (y == 0)))
        cost = t / (1 - t) if harm is None else harm
        prev = float((y == 1).mean())
        rows.append(
            (
                t,
                (tp - cost * fp) / n,
                prev - cost * (1 - prev),
                tp,
                fp,
                int(treated.sum()),
                cost,
            )
        )
    return rows


def test_exact_fixed_harm_and_threshold_equivalent_cost():
    y = np.array([0, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.8, 0.6, 0.2, 0.9, 0.4])
    grid = (0.2, 0.5, 0.8)

    fixed = decision_curve(y, p, thresholds=grid, harm=1.0)
    assert isinstance(fixed, DecisionCurve)
    np.testing.assert_allclose(fixed.thresholds, grid)
    np.testing.assert_allclose(fixed.net_benefit, [1 / 6, 0.5, 1 / 3])
    np.testing.assert_allclose(fixed.treat_all, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(fixed.treat_none, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(fixed.true_positives, [3, 3, 2])
    np.testing.assert_array_equal(fixed.false_positives, [2, 0, 0])
    np.testing.assert_array_equal(fixed.interventions, [5, 3, 2])
    np.testing.assert_allclose(fixed.harm, [1.0, 1.0, 1.0])
    assert fixed.sample_count == 6 and fixed.prevalence == 0.5
    assert fixed.positive_label == 1

    standard = decision_curve(y, p, thresholds=grid)
    np.testing.assert_allclose(standard.net_benefit, [5 / 12, 0.5, 1 / 3])
    np.testing.assert_allclose(standard.harm, [0.25, 1.0, 4.0])
    np.testing.assert_allclose(standard.treat_all, [0.375, 0.0, -1.5])


def test_default_thresholds_work_with_both_harm_modes():
    y = np.array([0, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.8, 0.6, 0.2, 0.9, 0.4])

    standard = decision_curve(y, p)
    assert standard.thresholds[0] == 0.0
    assert standard.thresholds[-1] == pytest.approx(0.95)
    assert len(standard.thresholds) == 20
    np.testing.assert_allclose(
        standard.harm, standard.thresholds / (1 - standard.thresholds)
    )
    for i, row in enumerate(_brute(y, p, standard.thresholds, None)):
        assert standard.net_benefit[i] == pytest.approx(row[1])
        assert standard.treat_all[i] == pytest.approx(row[2])

    fixed = decision_curve(y, p, harm=1.0)
    assert fixed.thresholds[0] == 0.0
    assert fixed.thresholds[-1] == 1.0
    assert len(fixed.thresholds) == 21
    for i, row in enumerate(_brute(y, p, fixed.thresholds, 1.0)):
        assert fixed.net_benefit[i] == pytest.approx(row[1])
    with pytest.raises(ValueError, match="strictly below 1"):
        decision_curve(y, p, thresholds=(0.5, 1.0))


@pytest.mark.parametrize("seed", range(12))
def test_random_inputs_match_brute_force(seed):
    rng = np.random.default_rng(700 + seed)
    y = rng.integers(0, 2, size=int(rng.integers(3, 40)))
    p = rng.uniform(size=len(y))
    harm = None if seed % 2 else float(rng.uniform(0, 3))
    grid = np.r_[0.0, rng.uniform(size=5)]
    if harm is not None:
        grid = np.r_[grid, 1.0]
    kwargs = {} if harm is None else {"harm": harm}
    curve = decision_curve(y, p, thresholds=grid, **kwargs)
    expected = _brute(y, p, grid, harm)
    for i, row in enumerate(expected):
        assert curve.thresholds[i] == row[0]
        assert curve.net_benefit[i] == pytest.approx(row[1])
        assert curve.treat_all[i] == pytest.approx(row[2])
        assert curve.true_positives[i] == row[3]
        assert curve.false_positives[i] == row[4]
        assert curve.interventions[i] == row[5]
        assert curve.harm[i] == pytest.approx(row[6])
    np.testing.assert_allclose(curve.treat_none, 0.0)


def test_single_class_rejected_and_extreme_cutoffs_and_ties():
    with pytest.raises(ValueError, match="two target classes"):
        decision_curve([1, 1, 1], [0.2, 0.5, 0.8], harm=0.5)
    with pytest.raises(ValueError, match="two target classes"):
        decision_curve([0, 0, 0], [0.2, 0.5, 0.8], harm=2.0)

    y = np.array([0] * 9 + [1])
    p = np.array([0.1] * 9 + [0.9])
    curve = decision_curve(y, p, thresholds=(0.0, 0.5, 1.0), harm=0.5)
    np.testing.assert_allclose(curve.net_benefit, [-0.35, 0.1, 0.0])
    np.testing.assert_allclose(curve.treat_all, [-0.35, -0.35, -0.35])
    assert curve.prevalence == 0.1

    tied = decision_curve([0, 1], [0.5, 0.5], thresholds=(0.5,), harm=0.0)
    np.testing.assert_array_equal(tied.interventions, [2])
    np.testing.assert_allclose(tied.net_benefit, [0.5])
    dedup = decision_curve([0, 1], [0.2, 0.8], thresholds=(0.8, 0.2, 0.8), harm=1.0)
    np.testing.assert_allclose(dedup.thresholds, [0.2, 0.8])


def test_indexed_inputs_custom_positive_label_and_no_mutation():
    y = pd.Series(["no", "yes", "yes", "no"], index=list("wxyz"))
    p = pd.Series([0.1, 0.8, 0.6, 0.2], index=list("wxyz"))
    y_before, p_before = y.copy(), p.copy()
    curve = decision_curve(y, p, positive_label="yes", thresholds=(0.5,), harm=1.0)
    assert curve.positive_label == "yes"
    np.testing.assert_allclose(curve.net_benefit, [0.5])
    pd.testing.assert_series_equal(y, y_before)
    pd.testing.assert_series_equal(p, p_before)
    with pytest.raises(ValueError, match="indices"):
        decision_curve(y, p.iloc[::-1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"thresholds": ()},
        {"thresholds": [[0.5]]},
        {"thresholds": (True,)},
        {"thresholds": (-0.1,)},
        {"thresholds": (1.5,)},
        {"thresholds": (1.0,)},
        {"thresholds": ("0.5",)},
        {"harm": -1.0},
        {"harm": True},
        {"harm": np.nan},
        {"harm": "1"},
        {"harm": np.inf},
    ],
)
def test_invalid_thresholds_and_harm(kwargs):
    with pytest.raises(ValueError):
        decision_curve([0, 1], [0.2, 0.8], **kwargs)


@pytest.mark.parametrize(
    "y,p,positive",
    [
        ([0, 0], [0.2, 0.8], 1),
        ([0, 1, 2], [0.2, 0.5, 0.8], 1),
        ([0, 1], [0.2, 0.8], 2),
        ([0, 1], [0.2, 0.8], []),
        ([0, 1], [0.2, 0.8, 0.3], 1),
        ([0, 1], [[0.2, 0.8], [0.8, 0.2]], 1),
        ([0, 1], [np.nan, 0.8], 1),
        ([0, 1], [-0.1, 0.8], 1),
        ([0, 1], [1.1, 0.8], 1),
        ([0, 1], [True, False], 1),
        ([0, 1], ["a", "b"], 1),
    ],
)
def test_invalid_labels_and_probabilities(y, p, positive):
    with pytest.raises(ValueError):
        decision_curve(y, p, positive_label=positive, thresholds=(0.5,), harm=1.0)

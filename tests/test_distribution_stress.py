"""Randomized, boundary and adversarial checks for distribution metrics."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import tabkit as tk
from tabkit.distributions import PredictiveDistribution
from tabkit.ensemble import mix_distributions
from tabkit.task import RegressionPrediction


class NormalLaw:
    """Independent Gaussian laws, one per row."""

    kind = "normal"

    def __init__(self, centers, scales):
        self.centers = np.asarray(centers, dtype=float)
        self.scales = np.asarray(scales, dtype=float)

    def __len__(self):
        return len(self.centers)

    def quantile(self, level):
        q = np.asarray(level, dtype=float)
        return self.centers[:, None] + self.scales[:, None] * norm.ppf(q)[None, :]

    def cdf(self, y):
        return norm.cdf((np.asarray(y, dtype=float) - self.centers) / self.scales)


def _brute_force(y, quantiles, levels, pit):
    q = np.asarray(quantiles, dtype=float)
    lv = np.asarray(levels, dtype=float)[None, :]
    diff = np.asarray(y, dtype=float)[:, None] - q
    per_level = np.maximum(lv * diff, (lv - 1) * diff).mean(axis=0)
    coverage = (np.asarray(y, dtype=float)[:, None] <= q).mean(axis=0)
    ordered = np.sort(np.asarray(pit, dtype=float))
    n = len(ordered)
    ks = max(
        np.max(np.arange(1, n + 1) / n - ordered),
        np.max(ordered - np.arange(n) / n),
    )
    return per_level, coverage, ks


@pytest.mark.parametrize("seed", range(12))
def test_random_gaussian_laws_match_brute_force(seed):
    rng = np.random.default_rng(5000 + seed)
    rows = int(rng.integers(1, 40))
    centers = rng.normal(0, 10, size=rows)
    scales = np.exp(rng.normal(0, 1.5, size=rows))
    y = rng.normal(centers, scales) + rng.normal(0, 0.3, size=rows)
    levels = tuple(sorted(rng.choice(np.linspace(0.01, 0.99, 99), size=5, replace=False)))
    law = NormalLaw(centers, scales)
    points = centers.copy()
    before_y, before_points = y.copy(), points.copy()
    report = tk.uncertainty_report(
        pd.Series(y, index=np.arange(100, 100 + rows)),
        pd.Series(points, index=np.arange(100, 100 + rows)),
        distribution=law,
        levels=levels,
    )
    assert np.array_equal(y, before_y) and np.array_equal(points, before_points)
    q = law.quantile(np.asarray(levels))
    expected_loss, expected_cov, expected_ks = _brute_force(y, q, levels, law.cdf(y))
    np.testing.assert_allclose(report.quantiles["level"], levels)
    np.testing.assert_allclose(report.quantiles["pinball_loss"], expected_loss, rtol=1e-11)
    np.testing.assert_allclose(report.quantiles["coverage"], expected_cov, rtol=1e-11)
    assert report.quantiles["count"].tolist() == [rows] * len(levels)
    assert report.metrics["pinball_loss"] == pytest.approx(expected_loss.mean())
    assert report.metrics["pit_ks"] == pytest.approx(expected_ks)
    assert report.reliability is None and report.coverage is None


@pytest.mark.parametrize("levels", [(0.5,), (0.999999, 1e-6), (0.9, 0.1, 0.5)])
def test_level_edge_values_and_order(levels):
    y = np.array([-1.0, 0.0, 0.25, 1.0])
    law = NormalLaw(np.zeros(4), np.ones(4))
    report = tk.uncertainty_report(y, y, distribution=law, levels=levels)
    assert report.quantiles["level"].tolist() == list(levels)
    q = law.quantile(np.asarray(levels))
    loss, cov, ks = _brute_force(y, q, levels, law.cdf(y))
    np.testing.assert_allclose(report.quantiles["pinball_loss"], loss, rtol=1e-12)
    np.testing.assert_allclose(report.quantiles["coverage"], cov)
    assert report.metrics["pit_ks"] == pytest.approx(ks)


def test_predictive_distribution_and_mixture_integration():
    rng = np.random.default_rng(42)
    levels = (0.1, 0.5, 0.9)
    q = np.column_stack(
        [rng.uniform(-1, 1, size=6) + offset for offset in (-0.5, 0.0, 0.5)]
    )
    dist = PredictiveDistribution.from_quantiles(levels, q)
    y = rng.uniform(-2, 2, size=6)
    pred = RegressionPrediction(
        mean=q[:, 1].copy(), quantiles=q, levels=levels, distribution=dist
    )
    expected = tk.uncertainty_report(y, q[:, 1], distribution=dist, levels=levels)
    actual = tk.uncertainty_report(y, pred, levels=levels)
    assert actual.metrics == expected.metrics
    pd.testing.assert_frame_equal(actual.quantiles, expected.quantiles)

    mixed = mix_distributions([dist, dist], weights=[0.3, 0.7])
    report = tk.uncertainty_report(y, q[:, 1], distribution=mixed, levels=levels)
    assert np.isfinite(report.metrics["pit_ks"])
    assert np.isfinite(report.metrics["pinball_loss"])


def test_non_numeric_distribution_outputs_are_rejected_cleanly():
    y = np.array([0.1, 0.9])
    points = np.array([0.2, 0.8])

    class ObjectQuantile(NormalLaw):
        def quantile(self, level):
            return np.array([[object(), object()], [object(), object()]])

    class StringCdf(NormalLaw):
        def cdf(self, y):
            return np.array(["a", "b"])

    class ListQuantile(NormalLaw):
        def quantile(self, level):
            return [[0.1, 0.5], [0.2, 0.6]]

    for law in (ObjectQuantile(np.zeros(2), np.ones(2)), StringCdf(np.zeros(2), np.ones(2))):
        with pytest.raises(ValueError):
            tk.uncertainty_report(y, points, distribution=law, levels=(0.25, 0.75))

    good = ListQuantile(np.zeros(2), np.ones(2))
    report = tk.uncertainty_report(y, points, distribution=good, levels=(0.25, 0.75))
    assert np.isfinite(report.metrics["pinball_loss"])


def test_extreme_targets_and_intervals_combination():
    y = np.array([1e308, -1e308])
    points = np.array([0.0, 0.0])

    class FarQuantile(NormalLaw):
        def quantile(self, level):
            return np.tile([-1e308, 1e308], (2, 1))

    with pytest.raises(ValueError, match="float64"):
        tk.uncertainty_report(
            y, points, distribution=FarQuantile(np.zeros(2), np.ones(2)), levels=(0.25, 0.75)
        )
    report = tk.uncertainty_report(
        y, points, intervals=np.array([[0.0, 1e308], [-1e308, 0.0]])
    )
    assert report.metrics["coverage"] == 1.0
    assert report.coverage is not None
    with pytest.raises(ValueError, match="Intervals require regression"):
        tk.uncertainty_report([0, 1], np.eye(2), classes=[0, 1], intervals=np.zeros((2, 2)))

"""Regression tests for distribution input contracts and overflow safety."""

import numpy as np
import pandas as pd
import pytest

import tabkit as tk
from tabkit.distributions import PredictiveDistribution
from tabkit.ensemble import mix_distributions
from tabkit.task import RegressionPrediction


class UniformLaw:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return self.rows

    def quantile(self, level):
        q = np.asarray(level, dtype=float)
        return np.full(self.rows, float(q)) if q.ndim == 0 else np.tile(q, (self.rows, 1))

    def cdf(self, y):
        return np.clip(np.asarray(y, dtype=float), 0.0, 1.0)


class ZeroLaw:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return self.rows

    def quantile(self, level):
        q = np.asarray(level, dtype=float)
        return np.zeros((self.rows, len(q)))

    def cdf(self, y):
        return np.zeros(self.rows)


def test_law_and_mixture_accepted_directly_as_predictions():
    y = np.array([-0.5, 1.5, 2.5])
    values = np.array([[-2.0, 0.0, 2.0], [-1.0, 1.0, 3.0], [0.0, 2.0, 4.0]])
    law = PredictiveDistribution.from_quantiles((0.1, 0.5, 0.9), values)
    mixed = mix_distributions([law, law], weights=[0.3, 0.7])
    expected = tk.uncertainty_report(y, y, distribution=law)

    direct = tk.uncertainty_report(y, law)
    for key in ("pinball_loss", "pit_ks"):
        assert direct.metrics[key] == pytest.approx(expected.metrics[key])
    assert direct.metrics["mae"] == pytest.approx(np.abs(y - law.mean()).mean())
    pd.testing.assert_frame_equal(direct.quantiles, expected.quantiles)

    mix_report = tk.uncertainty_report(y, mixed, levels=(0.5,))
    assert mix_report.quantiles["level"].tolist() == [0.5]
    assert mix_report.metrics["mae"] == pytest.approx(np.abs(y - mixed.mean()).mean())
    assert np.isfinite(mix_report.metrics["pit_ks"])
    assert np.isfinite(mix_report.metrics["pinball_loss"])

    with pytest.raises(ValueError, match="either"):
        tk.uncertainty_report(y, law, distribution=law)
    with pytest.raises(ValueError, match="classes"):
        tk.uncertainty_report(y, law, classes=[0, 1])


def test_custom_law_without_mean_uses_median_point_prediction():
    y = np.array([0.1, 0.4, 0.9])
    law = UniformLaw(3)
    direct = tk.uncertainty_report(y, law)
    expected = tk.uncertainty_report(y, law.quantile(0.5), distribution=law)
    assert direct.metrics == expected.metrics
    pd.testing.assert_frame_equal(direct.quantiles, expected.quantiles)


def test_single_level_regression_prediction_keeps_point_report():
    y = np.array([0.2, 0.8])
    pred = RegressionPrediction(
        mean=np.array([0.25, 0.75]),
        quantiles=np.array([[0.3], [0.7]]),
        levels=(0.5,),
    )
    report = tk.uncertainty_report(y, pred)
    assert report.metrics["mae"] == pytest.approx(0.05)
    assert report.metrics["rmse"] == pytest.approx(0.05)
    assert report.quantiles is None
    with pytest.raises(ValueError, match="levels requires"):
        tk.uncertainty_report(y, pred, levels=(0.5,))


def test_point_only_prediction_combines_with_external_distribution():
    y = np.array([0.1, 0.9])
    points = np.array([0.2, 0.8])
    law = UniformLaw(2)
    point_only = RegressionPrediction(mean=points, quantiles=np.empty((2, 0)), levels=())
    report = tk.uncertainty_report(y, point_only, distribution=law)
    expected = tk.uncertainty_report(y, points, distribution=law)
    assert report.metrics == expected.metrics
    pd.testing.assert_frame_equal(report.quantiles, expected.quantiles)

    bearing = RegressionPrediction(
        mean=points.copy(),
        quantiles=np.tile([0.1, 0.5, 0.9], (2, 1)),
        levels=(0.1, 0.5, 0.9),
        distribution=law,
    )
    with pytest.raises(ValueError, match="either"):
        tk.uncertainty_report(y, bearing, distribution=law)


def test_overall_pinball_mean_does_not_overflow_on_sum():
    levels = (0.5, 0.6, 0.7, 0.8, 0.9)
    y = np.full(5, 1e308)
    report = tk.uncertainty_report(y, y.copy(), distribution=ZeroLaw(5), levels=levels)
    assert np.isfinite(report.metrics["pinball_loss"])
    assert report.metrics["pinball_loss"] == pytest.approx(7e307, rel=1e-12)

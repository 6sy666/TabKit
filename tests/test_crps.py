"""Continuous ranked probability score via quantile pinball integration."""

import numpy as np
import pandas as pd
import pytest

import tabkit as tk
from tabkit.distributions import PredictiveDistribution
from tabkit.ensemble import mix_distributions
from tabkit.task import RegressionPrediction
from tabkit.uncertainty import crps_score


class ConstantLaw:
    """Degenerate distribution at a fixed value per row."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def __len__(self):
        return len(self.values)

    def quantile(self, level):
        q = np.asarray(level, dtype=float)
        return self.values[:, None] * np.ones((1, len(q)))

    def cdf(self, y):
        return (np.asarray(y, dtype=float) >= self.values).astype(float)


class UniformLaw:
    """Uniform[a, b] per row with exact quantile and CDF."""

    def __init__(self, lows, highs):
        self.lows = np.asarray(lows, dtype=float)
        self.highs = np.asarray(highs, dtype=float)

    def __len__(self):
        return len(self.lows)

    def quantile(self, level):
        q = np.asarray(level, dtype=float)
        return self.lows[:, None] + (self.highs - self.lows)[:, None] * q[None, :]

    def cdf(self, y):
        return np.clip(
            (np.asarray(y, dtype=float) - self.lows) / (self.highs - self.lows), 0.0, 1.0
        )


def test_degenerate_laws_match_absolute_error_exactly():
    y = np.array([-2.0, 0.5, 3.0])
    law = ConstantLaw([0.0, 0.5, 4.0])
    assert crps_score(y, law) == pytest.approx(np.abs(y - law.values).mean())
    assert crps_score(y, y, distribution=law) == pytest.approx(
        np.abs(y - law.values).mean()
    )


def test_uniform_law_matches_analytic_crps():
    a, b = np.array([-1.0, 0.0, 2.0]), np.array([3.0, 2.0, 5.0])
    y = np.array([0.0, 1.0, 4.0])
    u = (y - a) / (b - a)
    expected = ((b - a) / 3 * (u**3 + (1 - u) ** 3)).mean()
    # 25-point midpoint rule has O(1/25^2) error on the kink at tau = u.
    assert crps_score(y, UniformLaw(a, b)) == pytest.approx(expected, abs=5e-4)


def test_crps_is_twice_pinball_mean_on_the_same_levels():
    levels = (0.1, 0.3, 0.5, 0.7, 0.9)
    y = np.array([0.1, 0.9])
    law = UniformLaw([-0.5, 0.0], [1.5, 2.0])
    report = tk.uncertainty_report(y, y, distribution=law, levels=levels)
    assert crps_score(y, law, levels=levels) == pytest.approx(
        2 * report.metrics["pinball_loss"]
    )


def test_report_crps_flag_and_distribution_inputs():
    y = pd.Series([0.1, 0.4, 0.9], index=list("abc"))
    values = np.array([[-2.0, 0.0, 2.0], [-1.0, 1.0, 3.0], [0.0, 2.0, 4.0]])
    law = PredictiveDistribution.from_quantiles((0.1, 0.5, 0.9), values)
    mixed = mix_distributions([law, law], weights=[0.3, 0.7])
    pred = RegressionPrediction(
        mean=values[:, 1].copy(), quantiles=values, levels=(0.1, 0.5, 0.9)
    )
    expected = crps_score(y, law)
    assert tk.uncertainty_report(y, law, crps=True).metrics["crps"] == pytest.approx(
        expected
    )
    assert tk.uncertainty_report(y, y, distribution=law, crps=True).metrics[
        "crps"
    ] == pytest.approx(expected)
    assert tk.uncertainty_report(y, pred, crps=True).metrics["crps"] == pytest.approx(
        expected
    )
    assert tk.uncertainty_report(y, mixed, crps=True).metrics["crps"] == pytest.approx(
        crps_score(y, mixed)
    )
    assert "crps" not in tk.uncertainty_report(y, law).metrics
    assert crps_score(y, law) == pytest.approx(crps_score(y, y, distribution=law))


def test_invalid_inputs_and_overflow():
    y = np.array([0.1, 0.9])
    law = UniformLaw([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="requires a regression predictive"):
        crps_score(y, y)
    with pytest.raises(ValueError, match="levels"):
        crps_score(y, law, levels=(0.5, 1.0))
    with pytest.raises(ValueError, match="either"):
        crps_score(y, law, distribution=law)
    with pytest.raises(ValueError, match="crps must be a boolean"):
        tk.uncertainty_report(y, law, crps="yes")
    with pytest.raises(ValueError, match="CRPS requires"):
        tk.uncertainty_report([0, 1], np.eye(2), classes=[0, 1], crps=True)
    with pytest.raises(ValueError, match="CRPS requires"):
        tk.uncertainty_report(y, y, crps=True)

    class BadQuantile(UniformLaw):
        def quantile(self, level):
            return np.full((2, len(np.atleast_1d(level))), np.nan)

    with pytest.raises(ValueError, match="finite"):
        crps_score(y, BadQuantile([0.0, 0.0], [1.0, 1.0]))

    class FarQuantile(ConstantLaw):
        def quantile(self, level):
            return np.full((2, len(np.atleast_1d(level))), -1e308)

    with pytest.raises(ValueError, match="float64"):
        crps_score(np.full(2, 1e308), FarQuantile([0.0, 0.0]))
    with pytest.raises(ValueError, match="CRPS must fit in float64"):
        crps_score(np.full(2, 1e308), ConstantLaw([0.0, 0.0]), levels=(0.9,))

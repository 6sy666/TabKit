"""Regression distribution metrics in the uncertainty report."""

import numpy as np
import pandas as pd
import pytest

import tabkit as tk
from tabkit.distributions import PredictiveDistribution
from tabkit.ensemble import mix_distributions
from tabkit.task import RegressionPrediction


class UniformLaw:
    """Predictive law with F(y)=clip(y,0,1) and Q(t)=t for rows in [0,1]."""

    kind = "uniform"

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return self.rows

    def quantile(self, level):
        q = np.asarray(level, dtype=float)
        return np.full(self.rows, float(q)) if q.ndim == 0 else np.tile(q, (self.rows, 1))

    def cdf(self, y):
        return np.clip(np.asarray(y, dtype=float), 0.0, 1.0)


def test_exact_quantile_table_pinball_coverage_and_pit():
    y = np.array([0.1, 0.4, 0.9])
    levels = (0.1, 0.5, 0.9)
    report = tk.uncertainty_report(
        y, y.copy(), distribution=UniformLaw(3), levels=levels
    )
    assert report.metrics["mae"] == 0.0
    assert report.metrics["rmse"] == 0.0
    table = report.quantiles
    assert table.columns.tolist() == ["level", "count", "coverage", "pinball_loss"]
    np.testing.assert_allclose(table.level, levels)
    assert table["count"].tolist() == [3, 3, 3]
    np.testing.assert_allclose(table.coverage, [1 / 3, 2 / 3, 1.0])
    expected = np.array([0.11 / 3, 0.15, 0.13 / 3])
    np.testing.assert_allclose(table.pinball_loss, expected)
    assert report.metrics["pinball_loss"] == pytest.approx(expected.mean())
    # PIT values equal y here. D+ = 2/3 - 0.4, D- = 0.4 - 1/3.
    assert report.metrics["pit_ks"] == pytest.approx(2 / 3 - 0.4)
    assert report.reliability is None
    assert report.coverage is None


def test_default_levels_and_preserved_user_order():
    y = np.array([0.0, 0.5, 1.0])
    default = tk.uncertainty_report(y, y, distribution=UniformLaw(3))
    np.testing.assert_allclose(default.quantiles.level, [0.1, 0.25, 0.5, 0.75, 0.9])
    ordered = tk.uncertainty_report(
        y, y, distribution=UniformLaw(3), levels=(0.9, 0.5, 0.1)
    )
    np.testing.assert_allclose(ordered.quantiles.level, [0.9, 0.5, 0.1])
    np.testing.assert_allclose(ordered.quantiles.coverage, [2 / 3, 2 / 3, 1 / 3])
    np.testing.assert_allclose(
        ordered.quantiles.pinball_loss,
        [0.22 / 3, 0.5 / 3, 0.22 / 3],
    )


def test_single_row_single_level_and_reversed_y():
    report = tk.uncertainty_report(
        [0.2], [0.0], distribution=UniformLaw(1), levels=(0.5,)
    )
    row = report.quantiles.iloc[0]
    assert row["level"] == pytest.approx(0.5)
    assert row["count"] == 1
    assert row["coverage"] == pytest.approx(1.0)
    assert row["pinball_loss"] == pytest.approx(0.15)
    # PIT for a single 0.2 is in [0,1]; KS is max(F, 1-F).
    assert report.metrics["pit_ks"] == pytest.approx(0.8)


def test_distribution_bearing_regression_prediction_is_used_automatically():
    y = np.array([0.1, 0.4, 0.9])
    pred = RegressionPrediction(
        mean=y.copy(),
        quantiles=np.tile([0.1, 0.5, 0.9], (3, 1)),
        levels=(0.1, 0.5, 0.9),
        distribution=UniformLaw(3),
    )
    saved = pred.quantiles.copy()
    report = tk.uncertainty_report(y, pred, levels=(0.25, 0.75))
    assert report.quantiles["level"].tolist() == [0.25, 0.75]
    np.testing.assert_array_equal(pred.quantiles, saved)
    point_only = RegressionPrediction(
        mean=y.copy(), quantiles=np.empty((3, 0)), levels=()
    )
    plain = tk.uncertainty_report(y, point_only)
    assert plain.quantiles is None
    assert "pinball_loss" not in plain.metrics
    with pytest.raises(ValueError, match="levels requires"):
        tk.uncertainty_report(y, point_only, levels=(0.5,))
    with pytest.raises(ValueError, match="levels requires"):
        tk.uncertainty_report(y, y, levels=(0.5,))


def test_real_quantile_grid_and_mixture_distributions():
    levels = (0.1, 0.5, 0.9)
    values = np.array([[-2.0, 0.0, 2.0], [-1.0, 1.0, 3.0], [0.0, 2.0, 4.0]])
    pred = RegressionPrediction(mean=values[:, 1].copy(), quantiles=values, levels=levels)
    y = np.array([-0.5, 1.5, 2.5])
    report = tk.uncertainty_report(y, pred, levels=levels)
    assert np.isfinite(list(report.metrics.values())).all()
    assert len(report.quantiles) == len(report.quantiles.level) == 3
    np.testing.assert_allclose(report.quantiles.level, levels)
    assert (report.quantiles.coverage.between(0, 1)).all()
    assert (report.quantiles.pinball_loss >= 0).all()
    law = PredictiveDistribution.from_quantiles(levels, values)
    mixed = mix_distributions([law, law], weights=[0.25, 0.75])
    summary = tk.uncertainty_report(
        y, pred.mean, distribution=mixed, levels=levels
    )
    assert summary.metrics["pit_ks"] == pytest.approx(report.metrics["pit_ks"])
    assert summary.quantiles.pinball_loss.tolist() == pytest.approx(
        report.quantiles.pinball_loss.tolist()
    )


def test_report_accepts_indexed_series_and_does_not_mutate_inputs():
    y = pd.Series([0.1, 0.6], index=[7, 3])
    points = pd.Series([0.2, 0.5], index=[7, 3])
    levels = [0.2, 0.8]
    report = tk.uncertainty_report(
        y, points, distribution=UniformLaw(2), levels=levels
    )
    assert len(report.quantiles) == 2
    with pytest.raises(ValueError, match="indices"):
        tk.uncertainty_report(
            y, points.iloc[::-1], distribution=UniformLaw(2), levels=levels
        )
    with pytest.raises(ValueError, match="indices"):
        tk.uncertainty_report(
            y.iloc[::-1], points, distribution=UniformLaw(2), levels=levels
        )
    assert levels == [0.2, 0.8]


@pytest.mark.parametrize(
    "levels",
    [
        [],
        (),
        0.5,
        [0],
        [1],
        [-0.1],
        [1.1],
        [np.nan],
        [np.inf],
        [True],
        [0.5, True],
        ["0.5"],
        [None],
        [0.5, 0.5],
        [[0.2, 0.8]],
        np.array(0.5),
    ],
)
def test_invalid_levels(levels):
    with pytest.raises(ValueError, match="levels"):
        tk.uncertainty_report(
            [0.1, 0.9], [0.2, 0.8], distribution=UniformLaw(2), levels=levels
        )


def test_distribution_argument_guards():
    y = np.array([0.1, 0.9])
    points = np.array([0.2, 0.8])
    pred = RegressionPrediction(
        mean=points.copy(),
        quantiles=np.tile([0.1, 0.5, 0.9], (2, 1)),
        levels=(0.1, 0.5, 0.9),
        distribution=UniformLaw(2),
    )
    with pytest.raises(ValueError, match="either"):
        tk.uncertainty_report(y, pred, distribution=UniformLaw(2))
    with pytest.raises(ValueError, match="Distribution metrics require regression"):
        tk.uncertainty_report([0, 1], np.eye(2), classes=[0, 1], distribution=UniformLaw(2))
    with pytest.raises(ValueError, match="one distribution per row"):
        tk.uncertainty_report(y, points, distribution=UniformLaw(3))
    with pytest.raises(TypeError, match="quantile"):
        tk.uncertainty_report(y, points, distribution=object())
    point_only = pred.__class__(
        mean=points.copy(), quantiles=np.empty((2, 0)), levels=()
    )
    with pytest.raises(ValueError, match="predictive law"):
        tk.uncertainty_report(y, points, distribution=point_only)


def test_explicit_regression_prediction_law_and_missing_length_guard():
    y = np.array([0.1, 0.9])
    points = np.array([0.2, 0.8])
    explicit = RegressionPrediction(
        mean=points.copy(),
        quantiles=np.tile([0.1, 0.5, 0.9], (2, 1)),
        levels=(0.1, 0.5, 0.9),
        distribution=UniformLaw(2),
    )
    summary = tk.uncertainty_report(
        y, points, distribution=explicit, levels=(0.5,)
    )
    assert summary.quantiles["level"].tolist() == [0.5]
    assert summary.metrics["pit_ks"] == pytest.approx(
        tk.uncertainty_report(y, points, distribution=UniformLaw(2)).metrics["pit_ks"]
    )

    class NoLength:
        def quantile(self, level):
            return UniformLaw(2).quantile(level)

        def cdf(self, y):
            return UniformLaw(2).cdf(y)

    with pytest.raises(TypeError, match="one law per row"):
        tk.uncertainty_report(y, points, distribution=NoLength())
    with pytest.raises(ValueError, match="levels requires"):
        tk.uncertainty_report([0, 1], np.eye(2), classes=[0, 1], levels=(0.5,))


def test_distribution_output_validation():
    y = np.array([0.1, 0.9])
    points = np.array([0.2, 0.8])

    class BadQuantile(UniformLaw):
        def quantile(self, level):
            return np.zeros((self.rows + 1, len(np.atleast_1d(level))))

    class NanQuantile(UniformLaw):
        def quantile(self, level):
            out = super().quantile(level)
            out[0, 0] = np.nan
            return out

    class BadCdf(UniformLaw):
        def cdf(self, y):
            return np.zeros((self.rows + 1,))

    class NanCdf(UniformLaw):
        def cdf(self, y):
            return np.full(self.rows, np.nan)

    class WideCdf(UniformLaw):
        def cdf(self, y):
            return np.full(self.rows, 1.5)

    for law, message in (
        (BadQuantile(2), "one value per row and level"),
        (NanQuantile(2), "quantiles must be finite"),
        (BadCdf(2), "one value per row"),
        (NanCdf(2), "finite probabilities"),
        (WideCdf(2), "probabilities in"),
    ):
        with pytest.raises(ValueError, match=message):
            tk.uncertainty_report(y, points, distribution=law, levels=(0.25, 0.75))

    class OverflowQuantile(UniformLaw):
        def quantile(self, level):
            out = super().quantile(level)
            out[:, 0] = -1e308
            out[:, 1] = 1e308
            return out

    with pytest.raises(ValueError, match="float64"):
        tk.uncertainty_report(
            [1e308, -1e308], points, distribution=OverflowQuantile(2), levels=(0.25, 0.75)
        )


def test_total_probability_outlier_cdf_is_clipped_but_only_within_roundoff():
    y = np.array([0.1, 0.9])
    points = np.array([0.2, 0.8])

    class RoundoffCdf(UniformLaw):
        def cdf(self, y):
            return np.array([-1e-13, 1 + 1e-13])

    report = tk.uncertainty_report(y, points, distribution=RoundoffCdf(2))
    assert np.isfinite(report.metrics["pit_ks"])
    assert report.metrics["pit_ks"] == pytest.approx(0.5)

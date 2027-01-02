"""Calibration and evaluation for fitted tabular estimators."""

from .comparison import PairedComparison, paired_comparison
from .conformal import ConformalClassifier, ConformalRegressor
from .metrics import (
    IntervalMetrics,
    PredictionSetMetrics,
    interval_metrics,
    prediction_set_metrics,
)
from .quality import label_quality
from .randomization import ConditionalRandomizationResult, conditional_randomization_test
from .report import UncertaintyReport, crps_score, uncertainty_report

__all__ = [
    "ConditionalRandomizationResult",
    "ConformalClassifier",
    "ConformalRegressor",
    "IntervalMetrics",
    "PairedComparison",
    "PredictionSetMetrics",
    "UncertaintyReport",
    "conditional_randomization_test",
    "crps_score",
    "interval_metrics",
    "label_quality",
    "paired_comparison",
    "prediction_set_metrics",
    "uncertainty_report",
]

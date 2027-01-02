"""Opt-in decision rules for fitted classifiers."""

from .abstention import (
    SelectiveCalibration,
    SelectiveClassifier,
    SelectiveMetrics,
    SelectivePrediction,
    risk_coverage_curve,
    selective_metrics,
)
from .multiclass import MulticlassDecisionThreshold
from .threshold import BinaryDecisionThreshold

__all__ = [
    "BinaryDecisionThreshold",
    "MulticlassDecisionThreshold",
    "SelectiveCalibration",
    "SelectiveClassifier",
    "SelectiveMetrics",
    "SelectivePrediction",
    "risk_coverage_curve",
    "selective_metrics",
]

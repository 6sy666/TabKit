"""Opt-in decision rules for fitted classifiers."""

from .abstention import (
    SelectiveCalibration,
    SelectiveClassifier,
    SelectiveMetrics,
    SelectivePrediction,
    risk_coverage_curve,
    selective_metrics,
)
from .dca import DecisionCurve, decision_curve
from .multiclass import MulticlassDecisionThreshold
from .threshold import BinaryDecisionThreshold

__all__ = [
    "BinaryDecisionThreshold",
    "DecisionCurve",
    "MulticlassDecisionThreshold",
    "SelectiveCalibration",
    "SelectiveClassifier",
    "SelectiveMetrics",
    "SelectivePrediction",
    "decision_curve",
    "risk_coverage_curve",
    "selective_metrics",
]

"""Catalog estimator for TabDPT 1.2."""

from .._tabdpt_shared.table import NativeTabDPTEstimator


class TabDPTTurboModel(NativeTabDPTEstimator):
    model_name = "TabDPT-Turbo"
    supports_distribution = False

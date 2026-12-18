"""Catalog entry for the native TabDPT v1.1 estimator."""

from .._tabdpt_shared.table import NativeTabDPTEstimator


class TabDPTModel(NativeTabDPTEstimator):
    model_name = "TabDPT"

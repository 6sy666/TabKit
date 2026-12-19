"""Fitted-table interface to EXAONE-Tabular-1.5."""

from ...estimator import NativeTabEstimator


class EXAONETabular15Model(NativeTabEstimator):
    model_name = "EXAONE-Tabular-1.5"
    extra = "exaone-tabular-1-5"
    supports_distribution = True

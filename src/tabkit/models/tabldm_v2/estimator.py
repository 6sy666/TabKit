"""Fitted-table interface to Xiaomi-TabLDM-2."""

from ...estimator import NativeTabEstimator


class TabLDMv2Model(NativeTabEstimator):
    model_name = "Xiaomi-TabLDM-2"
    extra = "tabldm-v2"
    supports_distribution = True

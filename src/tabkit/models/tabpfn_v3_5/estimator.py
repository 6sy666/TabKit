"""TabPFN-3.5 standard and Fast table estimators."""

from ...estimator import NativeTabEstimator


class TabPFN35Model(NativeTabEstimator):
    model_name = "TabPFN-3.5"
    supports_distribution = True
    version = "v3.5"
    size = "standard"
    extra = "tabpfn-3-5"


class TabPFN35FastModel(TabPFN35Model):
    model_name = "TabPFN-3.5-Fast"
    version = "v3.5-fast"
    size = "fast"

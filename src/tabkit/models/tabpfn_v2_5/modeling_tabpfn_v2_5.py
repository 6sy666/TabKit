"""Local RealTabPFN-2.5 network and checkpoint-backed prediction heads."""

from ..tabpfn_v2.modeling_tabpfn_v2 import TabPFNV2Model, _TabPFNV2Head
from . import network
from .configuration_tabpfn_v2_5 import TabPFNV25Config


class TabPFNV25Model(TabPFNV2Model):
    architecture_module = network
    config_class = TabPFNV25Config


class TabPFNV25ForTabularClassification(_TabPFNV2Head, TabPFNV25Model):
    task = "classification"


class TabPFNV25ForTabularRegression(_TabPFNV2Head, TabPFNV25Model):
    task = "regression"
    supports_distribution = True

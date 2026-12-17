"""Local TabPFN-2.6 network and checkpoint-backed prediction heads."""

from ..tabpfn_v2.modeling_tabpfn_v2 import TabPFNV2Model, _TabPFNV2Head
from . import network
from .configuration_tabpfn_v2_6 import TabPFNV26Config


class TabPFNV26Model(TabPFNV2Model):
    architecture_module = network
    config_class = TabPFNV26Config


class TabPFNV26ForTabularClassification(_TabPFNV2Head, TabPFNV26Model):
    task = "classification"


class TabPFNV26ForTabularRegression(_TabPFNV2Head, TabPFNV26Model):
    task = "regression"
    supports_distribution = True

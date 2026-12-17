from dataclasses import dataclass

from ..tabpfn_v2_5.configuration_tabpfn_v2_5 import TabPFNV25Config


@dataclass(frozen=True, kw_only=True)
class TabPFNV26Config(TabPFNV25Config):
    model_type = "tabpfn_v2_6"

from dataclasses import dataclass

from .._tabicl_shared.configuration import TabICLFamilyConfig


@dataclass(frozen=True, kw_only=True)
class TabICLV2Config(TabICLFamilyConfig):
    model_type = "tabicl_v2"

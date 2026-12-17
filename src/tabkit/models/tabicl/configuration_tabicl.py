"""Published TabICL v1.1 column, row and classifier dimensions."""

from dataclasses import dataclass

from .._tabicl_shared.configuration import TabICLArchitecture, TabICLFamilyConfig


@dataclass(frozen=True)
class TabICLV1Architecture(TabICLArchitecture):
    col_nhead: int = 4
    col_affine: bool = True
    col_feature_group: str | bool = False
    col_target_aware: bool = False
    col_ssmax: str | bool = False
    icl_nhead: int = 4
    icl_ssmax: str | bool = False


@dataclass(frozen=True, kw_only=True)
class TabICLConfig(TabICLFamilyConfig):
    model_type = "tabicl"
    architecture_class = TabICLV1Architecture

    def __post_init__(self):
        super().__post_init__()
        arch = self.network_config()
        if (
            self.task != "classification"
            or arch.col_feature_group
            or arch.col_target_aware
        ):
            raise ValueError(
                "TabICL v1 requires a classification checkpoint with independent columns"
            )

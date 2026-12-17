from dataclasses import dataclass

from .._tabicl_shared.configuration import TabICLArchitecture, TabICLFamilyConfig


@dataclass(frozen=True)
class TabLDMArchitecture(TabICLArchitecture):
    icl_num_blocks: int = 24
    row_rope_interleaved: bool = False
    bias_free_ln: bool = True
    zero_init: bool = False
    block_size: int = 4
    attnres_stride: int = 4
    moe_num_experts: int = 2
    moe_top_k: int = 1
    moe_num_shared_experts: int = 1
    moe_layers: str = "last_8"
    moe_router_weight_mode: str = "normalized"
    moe_auxiliary_free: bool = False
    global_dilation: str = "adaptive"
    global_max_span: int = 32

    def __post_init__(self):
        if (
            min(
                self.row_num_blocks,
                self.icl_num_blocks,
                self.attnres_stride,
                self.col_feature_group_size,
            )
            < 1
        ):
            raise ValueError(
                "TabLDM requires positive row/ICL depths, residual stride and column group size"
            )
        if self.col_feature_group != "same" or self.col_affine:
            raise ValueError(
                "TabLDM release weights require same-width, non-affine column groups"
            )
        if (
            self.moe_layers != "last_8"
            or not 1 <= self.moe_top_k <= self.moe_num_experts
        ):
            raise ValueError(
                "Invalid routing configuration for the released last-eight-layer MoE"
            )
        if self.moe_router_weight_mode not in ("normalized", "raw"):
            raise ValueError("Unknown router weight mode")


@dataclass(frozen=True, kw_only=True)
class TabLDMConfig(TabICLFamilyConfig):
    model_type = "tabldm"
    attention_groups = {"icl": ("icl.rows",)}
    architecture_class = TabLDMArchitecture

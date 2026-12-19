"""Architecture of Xiaomi's released dual-stream TabLDM v2 checkpoints."""

from dataclasses import dataclass

from ..kumo.configuration_kumo import KumoConfig


@dataclass(frozen=True, kw_only=True)
class TabLDMv2Config(KumoConfig):
    model_type = "tabldm_v2"
    size: str = "large"
    num_estimators: int = 16
    moe_num_experts = 2
    moe_num_shared_experts = 1
    moe_top_k = 1
    moe_router_weight_mode = "normalized"
    moe_auxiliary_free = False
    dropout = 0.0
    activation = "gelu"
    moe_layers = 8
    max_span = 32

    def __post_init__(self):
        super().__post_init__()
        if self.size != "large" or self.readout != "concat":
            raise ValueError("TabLDM v2 requires the large preset and concatenated row tokens")

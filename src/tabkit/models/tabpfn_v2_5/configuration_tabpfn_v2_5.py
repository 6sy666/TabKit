from dataclasses import dataclass

from ..tabpfn_v2.configuration_tabpfn_v2 import TabPFNV2Config


@dataclass(frozen=True, kw_only=True)
class TabPFNV25Config(TabPFNV2Config):
    architecture_fields = TabPFNV2Config.architecture_fields + (
        "num_thinking_rows", "encoder_type", "encoder_mlp_hidden_dim",
    )
    model_type = "tabpfn_v2_5"
    nhead: int = 3
    nlayers: int = 24
    features_per_group: int = 3
    num_buckets: int = 5000
    num_thinking_rows: int = 64
    encoder_type: str = "linear"
    encoder_mlp_hidden_dim: int = 1024

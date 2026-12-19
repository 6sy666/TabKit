"""EXAONE-Tabular 1.5 standard checkpoint dimensions."""

from dataclasses import dataclass, replace

from ..kumo.configuration_kumo import KumoConfig


@dataclass(frozen=True, kw_only=True)
class EXAONETabular15Config(KumoConfig):
    model_type = "exaone_tabular_1_5"
    size: str = "large"
    num_estimators: int = 32
    column_tokens = 8
    embedding_heads = 8
    rank_knots = 8192

    def output_defaults(self):
        return {"quantile_tails": "error"} if self.task == "regression" else {}

    @property
    def preset(self):
        # All context keys and values participate in query attention.
        return replace(super().preset, query_kv_heads=None)

    def __post_init__(self):
        super().__post_init__()
        if self.cell_channels % (2 * self.embedding_heads):
            raise ValueError("EXAONE rotary attention requires even per-head widths")
        if self.size != "large" or self.readout != "concat":
            raise ValueError("EXAONE-Tabular 1.5 requires concatenated large row embeddings")

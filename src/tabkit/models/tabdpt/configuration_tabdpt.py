"""Configuration for the released TabDPT v1.1 backbone."""

from dataclasses import dataclass

from .._tabdpt_shared.configuration import TabDPTFamilyConfig


NETWORK_DEFAULTS = {
    "model": {
        "max_num_classes": 10,
        "nhead": 4,
        "emsize": 32,
        "nhid_factor": 2,
        "nlayers": 2,
        "max_num_features": 8,
    },
    "training": {"dropout": 0.0},
    "env": {"device": "cpu"},
}


@dataclass(frozen=True, kw_only=True)
class TabDPTConfig(TabDPTFamilyConfig):
    model_type = "tabdpt"
    postprocessing_defaults = {"temperature": 0.8}
    context_size: int | None = 2048
    temperature: float = 0.8
    clip_sigma: float = 4.0

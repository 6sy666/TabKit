"""Online generators for independent tabular prediction tasks."""

from ._base import OnlinePrior
from .auto import AutoPrior, PriorConfig, list_priors, register_prior
from .gaussian import GaussianPrior
from .kumo import KumoPrior
from .tabicl_v2 import TabICLV2Prior

__all__ = [
    "AutoPrior",
    "GaussianPrior",
    "KumoPrior",
    "OnlinePrior",
    "PriorConfig",
    "TabICLV2Prior",
    "list_priors",
    "register_prior",
]

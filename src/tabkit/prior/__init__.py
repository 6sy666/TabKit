"""Online generators for independent tabular prediction tasks."""

from .kumo import KumoPrior
from .tabicl_v2 import TabICLV2Prior

__all__ = ["KumoPrior", "TabICLV2Prior"]

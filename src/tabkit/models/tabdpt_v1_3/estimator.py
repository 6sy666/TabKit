"""Catalog estimator for TabDPT 1.3."""

from .._tabdpt_shared.table import TabDPTTableModel


class TabDPTv13Model(TabDPTTableModel):
    model_name = "TabDPT-1.3"
    supports_distribution = True

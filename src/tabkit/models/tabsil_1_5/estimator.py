from ...estimator import NativeTableModel


class TabSil15Model(NativeTableModel):
    model_name = "TabSil-1.5"
    extra = "tabsil"
    supports_distribution = True
    config_keys = ("max_features_per_member", "member_kinds")

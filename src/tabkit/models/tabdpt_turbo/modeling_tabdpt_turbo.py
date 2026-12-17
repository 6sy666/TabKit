"""Native TabDPT-Turbo network from the corresponding Apache-licensed release."""

from .._tabdpt_shared.checkpoint import read_checkpoint
from .._tabdpt_shared.modeling import StackedTabDPTBackbone
from .._tabdpt_shared.v2_layers import StackedTabDPTNetwork, scalar_encoders
from .configuration_tabdpt_turbo import NETWORK_DEFAULTS, TabDPTTurboConfig


class TabDPTTurboNetwork(StackedTabDPTNetwork):
    def _init_target_encoders(self, width):
        self.y_encoders = scalar_encoders(self.nlayers, width, hidden=2 * width)

    def _targets(self, y, is_cls, x):
        # Both tasks use scalar targets on this generation.
        return y.to(x).unsqueeze(-1), self.y_encoders


class TabDPTTurboBackbone(StackedTabDPTBackbone):
    config_class = TabDPTTurboConfig
    supports_distribution = False

    @staticmethod
    def read_checkpoint(path):
        return read_checkpoint(path, "tabdpt1_2.safetensors", NETWORK_DEFAULTS)

    @staticmethod
    def build_network(config):
        return TabDPTTurboNetwork(config, NETWORK_DEFAULTS)

    def table_backend(self, **options):
        from .recipe import make_recipe

        return make_recipe(self.config, self.network, **options)


class TabDPTTurboForTabularClassification(TabDPTTurboBackbone):
    task = "classification"


class TabDPTTurboForTabularRegression(TabDPTTurboBackbone):
    task = "regression"

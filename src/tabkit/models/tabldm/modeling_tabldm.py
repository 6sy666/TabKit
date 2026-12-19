"""Dual-stream column encoding, attention-residual row pooling and sparse MoE ICL."""

import numpy as np
import torch

from ...tab_tensor import TabTensor
from ...preprocessing.sklearn import TransformToNumerical
from .._tabicl_shared.modeling import TabICLFamilyBackbone, TabICLTaskHeadMixin
from .._tabicl_shared.network import TabICLNetwork
from .._tabicl_shared.processing import TabICLContext
from .attention_residual import TabLDMICLDecoder, TabLDMRowEncoder
from .columns import DualStreamColumns
from .configuration_tabldm import TabLDMConfig


class TabLDMNetwork(TabICLNetwork):
    def build_column_encoder(self, config):
        return DualStreamColumns(
            global_dilation=config.global_dilation,
            global_max_span=config.global_max_span,
            **self.column_options(config),
        )

    def build_row_encoder(self, config):
        return TabLDMRowEncoder(config)

    def build_icl_predictor(self, config):
        return TabLDMICLDecoder(config)

    def attention_blocks(self):
        rows = self.row_interactor
        return (
            self.col_embedder.tf_col.blocks,
            (*rows.encoder_prefix.layers, rows.final_block),
            self.icl_predictor.tf_icl.layers,
        )


class TabLDMBackbone(TabICLFamilyBackbone):
    config_class = TabLDMConfig
    network_class = TabLDMNetwork
    icl_layer_path = "network.icl_predictor.tf_icl.layers"
    attention_readouts = {}

    @classmethod
    def from_native_checkpoint(cls, path, **options):
        # The published .ckpt also holds optimizer tensors. Map them lazily and load only the network.
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        training_options = {
            "moe_router_z_loss_coef",
            "moe_load_balance_loss_coef",
            "moe_router_jitter",
            "moe_expert_init_noise",
            "moe_bias_lr",
            "moe_expert_init",
            "moe_routed_linear2_scale",
            "moe_init_from_dense",
        }
        architecture = {
            k: v for k, v in raw["config"].items() if k not in training_options
        }
        task = getattr(
            cls,
            "task",
            "classification" if architecture["max_classes"] else "regression",
        )
        model = cls(cls.config_class(task=task, architecture=architecture, **options))
        model.network.load_state_dict(raw["state_dict"])
        return model.eval()


class TabLDMContext(TabICLContext):
    @property
    def keep_support_for_query_mask(self):
        return self.task == "classification" and self.owner.config.preprocessing is None

    def make_encoder(self):
        if self.owner.config.preprocessing is None:
            return TransformToNumerical(numeric_first=True, keep_empty_features=False)
        return super().make_encoder()

    def query_feature_mask(self, frame):
        # Plain upstream classification removes columns missing across this entire query table.
        if self.keep_support_for_query_mask:
            if isinstance(frame, TabTensor):
                missing = frame.all_missing_columns()
            elif isinstance(frame, np.ndarray):
                missing = np.isnan(frame).all(axis=0)
            else:
                missing = frame.isna().all(axis=0).to_numpy()
            if missing.any():
                return missing
        return None


class TabLDMForTabClassification(TabICLTaskHeadMixin, TabLDMBackbone):
    task = "classification"
    context_class = TabLDMContext


class TabLDMForTabRegression(TabICLTaskHeadMixin, TabLDMBackbone):
    task = "regression"
    context_class = TabLDMContext
    supports_distribution = True

    def prepare_context(self, *args, feat_shuffle_method="random", **kwargs):
        return super().prepare_context(
            *args, feat_shuffle_method=feat_shuffle_method, **kwargs
        )

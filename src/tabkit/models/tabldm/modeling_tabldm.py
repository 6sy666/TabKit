"""Dual-stream column encoding, attention-residual row pooling and sparse MoE ICL."""

from dataclasses import fields

import numpy as np
import torch
from torch import nn

from ...table_tensor import TableTensor
from ...preprocessing.sklearn import TransformToNumerical
from ...modeling_utils import TabFoundationModel
from ...postprocessing import QuantileToDistribution
from .._tabicl_shared.modeling import TabICLFamilyBackbone, TabICLTaskHeadMixin
from .._tabicl_shared.network import TabICLNetwork
from .._tabicl_shared.processing import TabICLContext
from .attention_residual import TabLDMICLDecoder, TabLDMRowEncoder
from .columns import DualStreamColumns
from .configuration_tabldm import TabLDMConfig


class TabLDMNetwork(TabICLNetwork):
    def __init__(self, config):
        nn.Module.__init__(self)
        for field in fields(config):
            setattr(self, field.name, getattr(config, field.name))
        width = config.embed_dim
        shared = dict(
            dropout=config.dropout,
            activation=config.activation,
            norm_first=config.norm_first,
            recompute=config.recompute,
        )
        self.col_embedder = DualStreamColumns(
            embed_dim=width,
            num_blocks=config.col_num_blocks,
            nhead=config.col_nhead,
            dim_feedforward=width * config.ff_factor,
            num_inds=config.col_num_inds,
            feature_group=config.col_feature_group,
            feature_group_size=config.col_feature_group_size,
            global_dilation=config.global_dilation,
            global_max_span=config.global_max_span,
            target_aware=config.col_target_aware,
            max_classes=config.max_classes,
            reserve_cls_tokens=config.row_num_cls,
            ssmax=config.col_ssmax,
            affine=config.col_affine,
            bias_free_ln=config.bias_free_ln,
            zero_init=config.zero_init,
            **shared,
        )
        self.row_interactor = TabLDMRowEncoder(config)
        self.icl_predictor = TabLDMICLDecoder(config)
        if config.max_classes == 0:
            self.quantile_dist = QuantileToDistribution(
                num_quantiles=config.num_quantiles
            )
        self._cache = None


class TabLDMBackbone(TabICLFamilyBackbone):
    config_class = TabLDMConfig
    icl_layer_path = "network.icl_predictor.tf_icl.layers"
    attention_readouts = {}

    def __init__(self, config):
        TabFoundationModel.__init__(self, config)
        self.network = TabLDMNetwork(config.network_config())
        rows = self.network.row_interactor
        self._configure_layers(
            (*rows.encoder_prefix.layers, rows.final_block), self.network.icl_predictor.tf_icl.layers
        )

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
            if isinstance(frame, TableTensor):
                missing = frame.all_missing_columns()
            elif isinstance(frame, np.ndarray):
                missing = np.isnan(frame).all(axis=0)
            else:
                missing = frame.isna().all(axis=0).to_numpy()
            if missing.any():
                return missing
        return None


class TabLDMForClassification(TabICLTaskHeadMixin, TabLDMBackbone):
    task = "classification"
    context_class = TabLDMContext


class TabLDMForRegression(TabICLTaskHeadMixin, TabLDMBackbone):
    task = "regression"
    context_class = TabLDMContext
    supports_distribution = True

    def prepare_context(self, *args, feat_shuffle_method="random", **kwargs):
        return super().prepare_context(
            *args, feat_shuffle_method=feat_shuffle_method, **kwargs
        )

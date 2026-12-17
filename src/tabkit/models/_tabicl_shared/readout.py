# Copyright (c) 2025, Soda team @ Inria. BSD-3-Clause. See models/tabicl_v2/LICENSE-TabICL.txt.
# Adapted from TabICL, Lattice and TabAbax (c) 2026 TabAbax. See the family notices.
"""Label conditioning and query decoding for the TabICL family of row transformers."""

from collections import OrderedDict

import torch
from torch import Tensor, nn

from ...nn.embeddings import OneHotAndLinear
from ...nn.readout import MLPReadout, hierarchical_probabilities


class TabICLReadout(nn.Module):
    """Run a family-supplied ICL encoder on joint, cached or pre-labeled rows."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        max_classes: int,
        out_dim: int,
        d_model: int,
        norm: nn.Module | None,
        inference_mgr,
        inference_config,
    ):
        super().__init__()
        self.max_classes = max_classes
        self.tf_icl = encoder
        self.ln = norm if norm is not None else nn.Identity()
        self.y_encoder = (
            OneHotAndLinear(max_classes, d_model)
            if max_classes
            else nn.Linear(1, d_model)
        )
        self.decoder = MLPReadout(d_model, out_dim)
        self.inference_mgr = inference_mgr
        self.inference_config = inference_config

    def _configure(self, config):
        if config is None:
            config = self.inference_config().ICL_CONFIG
        self.inference_mgr.configure(**config)
        return config

    def prepare_repr_cache(self, R: Tensor, y_train: Tensor) -> Tensor:
        """Add support labels in place. The row stage may have offloaded its output."""
        labels = y_train.to(self.y_encoder.weight.device)
        labels = labels.float() if self.max_classes else labels.unsqueeze(-1)
        embedded = self.y_encoder(labels).to(R.device)
        R[:, : y_train.size(1)] = R[:, : y_train.size(1)] + embedded
        return R

    def _encode_repr(self, rows, train_size):
        hidden = self.tf_icl(rows, train_size=train_size)
        return self.ln(hidden)

    def encode_labeled_rows(self, rows, y_train):
        # A batch retry must see the original rows with no label added yet.
        labeled = self.prepare_repr_cache(rows.clone(), y_train)
        return self._encode_repr(labeled, y_train.size(1))

    def _icl_predictions(self, R, y_train):
        return self.decoder(self.encode_labeled_rows(R, y_train))

    def _icl_predictions_repr_cache(self, R, train_size):
        return self.decoder(self._encode_repr(R, train_size))

    def _query_output(self, scores, start, num_classes, return_logits, temperature):
        scores = scores[:, start:]
        if not self.max_classes:
            return scores
        if num_classes is None:
            raise ValueError("num_classes must be provided for classification")
        logits = scores[..., :num_classes]
        return logits if return_logits else torch.softmax(logits / temperature, dim=-1)

    def _predict_node(self, rows, labels, width):
        scores = self.inference_mgr(
            self._icl_predictions,
            inputs=OrderedDict(R=rows, y_train=labels),
            auto_batch=False,
        )
        # The published hierarchy uses 0.9 internally, independently of the final temperature.
        return self._query_output(scores, labels.size(1), width, False, 0.9)

    def forward(
        self,
        R: Tensor,
        y_train: Tensor,
        return_logits: bool = True,
        softmax_temperature: float = 0.9,
        mgr_config=None,
    ) -> Tensor:
        if self.training:
            return self._icl_predictions(R, y_train)[:, y_train.size(1) :]

        config = self._configure(mgr_config)
        count = None
        if self.max_classes:
            count = len(y_train[0].unique())
            if any(len(y.unique()) != count for y in y_train[1:]):
                raise ValueError("All tables must have the same number of classes")
            if count > self.max_classes:
                device = "cpu" if config.offload else config.device
                probs = torch.stack(
                    [
                        hierarchical_probabilities(
                            rows.to(device),
                            labels.to(device),
                            num_classes=count,
                            max_classes=self.max_classes,
                            predict=self._predict_node,
                        )
                        for rows, labels in zip(R, y_train, strict=True)
                    ]
                )
                return (
                    softmax_temperature * torch.log(probs + 1e-6)
                    if return_logits
                    else probs
                )

        scores = self.inference_mgr(
            self._icl_predictions,
            inputs=OrderedDict(R=R, y_train=y_train),
            auto_batch=True,
        )
        return self._query_output(
            scores, y_train.size(1), count, return_logits, softmax_temperature
        )

    def forward_with_repr_cache(
        self,
        R: Tensor,
        train_size: int,
        num_classes: int | None = None,
        return_logits: bool = True,
        softmax_temperature: float = 0.9,
        mgr_config=None,
    ) -> Tensor:
        self._configure(mgr_config)
        scores = self.inference_mgr(
            self._icl_predictions_repr_cache,
            inputs=OrderedDict(R=R, train_size=train_size),
        )
        return self._query_output(
            scores, train_size, num_classes, return_logits, softmax_temperature
        )

    def _icl_predictions_with_cache(
        self, R, icl_cache, y_train, use_cache, store_cache, cache_only=False
    ):
        if store_cache:
            R = self.prepare_repr_cache(R.clone(), y_train)
        hidden = self.tf_icl.forward_with_cache(
            R,
            icl_cache=icl_cache,
            train_size=y_train.size(1) if store_cache else None,
            use_cache=use_cache,
            store_cache=store_cache,
            **({"cache_only": True} if cache_only else {}),
        )
        if cache_only:
            return None
        return self.decoder(self.ln(hidden))

    def forward_with_cache(
        self,
        R: Tensor,
        icl_cache,
        y_train: Tensor | None = None,
        num_classes: int | None = None,
        return_logits: bool = True,
        softmax_temperature: float = 0.9,
        use_cache: bool = False,
        store_cache: bool = True,
        mgr_config=None,
        *,
        cache_only: bool = False,
    ) -> Tensor | None:
        """Build a layer cache from support rows or replay it for query rows."""
        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True")
        if store_cache:
            if y_train is None:
                raise ValueError("y_train must be provided when store_cache=True")
            if self.max_classes:
                num_classes = len(y_train[0].unique())
                if num_classes > self.max_classes:
                    raise ValueError(
                        "KV caching is not supported for hierarchical classification"
                    )

        self._configure(mgr_config)
        inputs = OrderedDict(
            R=R,
            icl_cache=icl_cache,
            y_train=y_train,
            use_cache=use_cache,
            store_cache=store_cache,
        )
        start = y_train.size(1) if store_cache else 0
        if cache_only and store_cache and not self.training and R.size(1) == start:
            inputs["cache_only"] = True
            self.inference_mgr(
                self._icl_predictions_with_cache, inputs, discard_output=True
            )
            return None
        scores = self.inference_mgr(self._icl_predictions_with_cache, inputs=inputs)
        return self._query_output(
            scores, start, num_classes, return_logits, softmax_temperature
        )

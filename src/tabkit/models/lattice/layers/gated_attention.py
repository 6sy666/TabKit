# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License.
# See ../NOTICE and LICENSE.

"""Lattice attention extended with element-wise gating."""

from __future__ import annotations

from ....nn.attention import calibrated_queries
from ....nn.multihead import project_query
from .attention import MultiheadAttention


class GatedMultiheadAttention(MultiheadAttention):
    """Lattice ICL attention with a query-conditioned element-wise gate."""

    site = "lattice.icl.rows"

    def __init__(self, embed_dim, num_heads, dropout=0.0, ssmax=False, qk_norm=False):
        super().__init__(embed_dim, num_heads, dropout, ssmax, qk_norm, gated=True)

    def support_query_scale(self, support, rope, projected=None):
        """Calibrate the cache-only final layer without running its attention or gate."""
        rows = support.size(-2)

        def project():
            if projected is None:
                q = project_query(self, support)
            else:
                q = projected[..., :rows, :]
            q = self.query_heads(q, rope)
            if self.ssmax_layer is not None:
                q = self.ssmax_layer(q.reshape(-1, *q.shape[-3:]), rows).reshape(q.shape)
            return q

        _, scale = calibrated_queries(
            self.backend, support, rows, self.fp8_min_context, row_dim=-2,
            project=project, site=self.site, head_dim=self.head_dim,
        )
        return scale

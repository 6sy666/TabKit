# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License; see NOTICE and
# src/lattice/_model/LICENSE.

from __future__ import annotations
from typing import Optional, Tuple, Union

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from ....compilation import compile_region
from ....nn.ssmax import create_ssmax_layer
from ....nn.swiglu import silu_mul
from ....nn.rotary import RotaryEmbedding
from .attention import multi_head_attention_forward
from .norms import attach_qk_norm
from ....nn.kv_cache import KVCacheEntry
from ....nn.set_transformer import CachedInducedSelfAttentionBlock


class MultiheadAttention(nn.MultiheadAttention):
    """Enhanced multi-head attention with RoPE, scalable softmax, and KV caching.

    Parameters
    ----------
    embed_dim : int
        Model dimension (total size of each attention head combined).

    num_heads : int
        Number of attention heads.

    dropout : float, default=0.0
        Dropout probability applied to attention weights.

    ssmax : bool or str, default=False
        Type of scalable softmax to use.
        If True, equivalent to "qassmax-mlp-elementwise".
        If False, equivalent to "none".
        If a string, uses the specified scalable softmax type.
        Options include:

        - "none": No scaling applied.
        - "ssmax": :math:`q_{\\text{scaled}} = q \\cdot (s \\cdot \\log n)` where
          :math:`s` is a learnable per-head parameter.
        - "ssmax-mlp": Uses MLP to compute scaling factors based on sequence length.
        - "ssmax-mlp-elementwise": Elementwise scaling per head dimension using MLP.
        - "qassmax-mlp": Query-aware scaling:
          :math:`\\text{scale} = \\text{base\\_mlp}(\\log n) \\cdot (1 + \\tanh(\\text{query\\_mlp}(q)))`.
        - "qassmax-mlp-elementwise": Elementwise query-aware scaling.

    Notes
    -----
    The implementation always uses ``batch_first=True``, so input tensors have
    shape (..., seq_len, embed_dim).

    References
    ----------
    .. [1] Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding"
           https://arxiv.org/abs/2104.09864

    .. [2] Liu et al., "Scalable-Softmax Is Superior for Attention"
           https://arxiv.org/abs/2501.19399
    """

    def __init__(
        self, embed_dim: int, num_heads: int, dropout: float = 0.0, ssmax: Union[bool, str] = False, qk_norm: bool = False
    ):
        super().__init__(embed_dim, num_heads, dropout, batch_first=True)
        if isinstance(ssmax, bool):
            ssmax = "qassmax-mlp-elementwise" if ssmax else "none"
        self.ssmax_layer = create_ssmax_layer(ssmax_type=ssmax, num_heads=num_heads, embed_dim=embed_dim)
        self.qk_norm = qk_norm
        attach_qk_norm(self, qk_norm, head_dim=embed_dim // num_heads)

    def forward(
        self,
        query: Tensor,
        key: Optional[Tensor] = None,
        value: Optional[Tensor] = None,
        cached_kv: Optional[KVCacheEntry] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor | int] = None,
        rope: Optional[RotaryEmbedding] = None,
        need_kv: bool = False,
        need_weights: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, ...]]:
        """Compute multi-head attention.

        Parameters
        ----------
        query : Tensor
            Query tensor of shape (..., tgt_len, embed_dim).

        key : Optional[Tensor], default=None
            Key tensor of shape (..., src_len, embed_dim).
            Required when ``cached_kv`` is None.

        value : Optional[Tensor], default=None
            Value tensor of shape (..., src_len, embed_dim).
            Required when ``cached_kv`` is None.

        cached_kv : Optional[KVCacheEntry], default=None
            Pre-computed key and value projections for caching. When provided,
            key and value parameters are ignored.

        key_padding_mask : Optional[Tensor], default=None
            Mask of shape (..., src_len) that identifies padding elements
            in the key sequence to be ignored:

            - For binary masks: True values indicate positions to ignore.
            - For float masks: Values are directly added to attention scores.

        attn_mask : Optional[Tensor], default=None
            Attention mask of shape (tgt_len, src_len) or
            (..., num_heads, tgt_len, src_len).

        rope : Optional[RotaryEmbedding]
            Rotary positional encoding.

        need_kv : bool, default=False
            If True and ``cached_kv`` is None, also returns the computed K and V
            projections along with the attention output. Useful for caching K/V
            for subsequent calls.

        need_weights : bool, default=False
            If True, also returns the pre-softmax attention scores of shape
            (..., num_heads, tgt_len, src_len). Incompatible with ``cached_kv``
            and dropout.

        Returns
        -------
        Union[Tensor, Tuple[Tensor, ...]]
            If ``need_kv`` is False or ``cached_kv`` is provided:
                Attention output of shape (..., tgt_len, embed_dim).
            If ``need_kv`` is True and ``cached_kv`` is None:
                Tuple of (attn_output, k, v) where:

                - attn_output: shape (..., tgt_len, embed_dim)
                - k: shape (..., num_heads, src_len, head_dim)
                - v: shape (..., num_heads, src_len, head_dim)
            If ``need_weights`` is True (and ``need_kv`` is False):
                Tuple of (attn_output, scores) where scores has shape
                (..., num_heads, tgt_len, src_len).
        """

        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="src_mask",
            target_type=query.dtype,
        )

        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query.dtype,
            check_other=False,
        )

        return multi_head_attention_forward(
            query,
            self.num_heads,
            self.in_proj_weight,
            self.in_proj_bias,
            self.dropout,
            self.out_proj.weight,
            self.out_proj.bias,
            key=key,
            value=value,
            cached_kv=cached_kv,
            training=self.training,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            rope=rope,
            ssmax_layer=self.ssmax_layer,
            readout=self,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            need_kv=need_kv,
            need_weights=need_weights,
        )


class SwiGLU(nn.Module):
    """SwiGLU feedforward block: ``W_down(SiLU(W_gate x) * W_up x)``.

    Replaces the standard ``Linear -> GELU -> Linear`` MLP at the same hidden
    width. Note that the gated form has three weight matrices, so it holds
    1.5x the parameters of the two-layer MLP with the same ``dim_feedforward``.
    """

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, dim_feedforward)
        self.w_up = nn.Linear(d_model, dim_feedforward)
        self.w_down = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)

    @compile_region
    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(self.dropout(silu_mul(self.w_gate(x), self.w_up(x))))


class MultiheadAttentionBlock(nn.TransformerEncoderLayer):
    """Attention block supporting RoPE, scalable softmax, and KV caching.

    Parameters
    ----------
    d_model : int
        Model dimension.

    nhead : int
        Number of attention heads.

    dim_feedforward : int
        Dimension of the feedforward network.

    dropout : float, default=0.0
        Dropout probability.

    activation : str or unary callable, default="gelu"
        The activation function used in the feedforward network, can be
        either string ("relu" or "gelu") or unary callable. Ignored when
        ``ffn_impl="swiglu"`` (SwiGLU hard-codes SiLU).

    norm_first : bool, default=True
        If True, uses pre-norm architecture (LayerNorm before attention and feedforward).

    bias_free_ln : bool, default=False
        If True, removes bias from all LayerNorm layers.

    ssmax : bool or str, default=False
        Type of scalable softmax to use in attention.
        If True, equivalent to "qassmax-mlp-elementwise".
        If False, equivalent to "none".
        If a string, uses the specified scalable softmax type.
        Options include:

        - "none": No scaling applied.
        - "ssmax": :math:`q_{\\text{scaled}} = q \\cdot (s \\cdot \\log n)` where
          :math:`s` is a learnable per-head parameter.
        - "ssmax-mlp": Uses MLP to compute scaling factors based on sequence length.
        - "ssmax-mlp-elementwise": Elementwise scaling per head dimension using MLP.
        - "qassmax-mlp": Query-aware scaling:
          :math:`\\text{scale} = \\text{base\\_mlp}(\\log n) \\cdot (1 + \\tanh(\\text{query\\_mlp}(q)))`.
        - "qassmax-mlp-elementwise": Elementwise query-aware scaling.

    ffn_impl : str, default="mlp"
        Feedforward implementation. "mlp" keeps the standard two-layer MLP;
        "swiglu" replaces it with a gated ``W_down(SiLU(W_gate x) * W_up x)``
        at the same hidden width.

    sandwich_post_norm : bool, default=False
        If True, adds a sandwich post-norm: the attention and feedforward
        sublayer outputs are normalized (with a LayerNorm of the same flavour
        as the pre-norms, honouring ``bias_free_ln``) before the residual
        add, i.e. ``x = x + post_norm(sublayer(pre_norm(x)))``. Requires
        ``norm_first=True``.

    qk_norm : bool, default=False
        If True, applies a learnable-gain per-head RMS normalization
        (``QKRMSNorm``) to the projected queries and keys (after RoPE), before
        the attention scores and before K/V caching.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.0,
        activation: str | callable = "gelu",
        norm_first: bool = True,
        bias_free_ln: bool = False,
        ssmax: Union[bool, str] = False,
        zero_init: bool = True,
        ffn_impl: str = "mlp",
        sandwich_post_norm: bool = False,
        qk_norm: bool = False,
        attention_cls=MultiheadAttention,
    ):
        if sandwich_post_norm and not norm_first:
            raise ValueError("sandwich_post_norm requires norm_first=True.")
        super().__init__(
            d_model, nhead, dim_feedforward, dropout, activation=activation, norm_first=norm_first, batch_first=True
        )
        if bias_free_ln:
            self.norm1 = nn.LayerNorm(d_model, bias=False)
            self.norm2 = nn.LayerNorm(d_model, bias=False)

        # Sandwich post-norm: normalize each sublayer output before the
        # residual add, using the same LayerNorm flavour as the pre-norms.
        if sandwich_post_norm:
            self.post_attn_norm = nn.LayerNorm(d_model, bias=not bias_free_ln)
            self.post_ff_norm = nn.LayerNorm(d_model, bias=not bias_free_ln)
        else:
            self.post_attn_norm = nn.Identity()
            self.post_ff_norm = nn.Identity()
        self.sandwich_post_norm = sandwich_post_norm

        if ffn_impl == "swiglu":
            del self.linear1
            del self.linear2
            self.ffn = SwiGLU(d_model, dim_feedforward, dropout=dropout)
        elif ffn_impl != "mlp":
            raise ValueError(f"Unknown ffn_impl: {ffn_impl!r}. Expected 'mlp' or 'swiglu'.")
        self.ffn_impl = ffn_impl

        del self.self_attn
        self.attn = attention_cls(d_model, nhead, dropout, ssmax, qk_norm=qk_norm)
        if zero_init:
            self.init_weights()

    def init_weights(self):
        """Initialize projection layers to zero for stable training."""
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        if self.ffn_impl == "swiglu":
            nn.init.zeros_(self.ffn.w_down.weight)
            nn.init.zeros_(self.ffn.w_down.bias)
        else:
            nn.init.zeros_(self.linear2.weight)
            nn.init.zeros_(self.linear2.bias)

    def forward(
        self,
        q: Tensor,
        k: Optional[Tensor] = None,
        v: Optional[Tensor] = None,
        cached_kv: Optional[KVCacheEntry] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        train_size: Optional[int] = None,
        rope: Optional[RotaryEmbedding] = None,
        need_kv: bool = False,
        need_weights: bool = False,
        out: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, ...]]:
        """Process input through attention.

        Parameters
        ----------
        q : Tensor
            Query tensor of shape (..., tgt_len, d_model).

        k : Optional[Tensor], default=None
            Key tensor of shape (..., src_len, d_model).
            If None, uses ``q`` for self-attention.

        v : Optional[Tensor], default=None
            Value tensor of shape (..., src_len, d_model).
            If None, uses ``q`` for self-attention.

        cached_kv : Optional[KVCacheEntry], default=None
            Pre-computed K/V projections for caching. When provided,
            ``k`` and ``v`` parameters are ignored.

        key_padding_mask : Optional[Tensor], default=None
            Mask of shape (..., src_len) that identifies padding elements
            in the key sequence to be ignored:

            - For binary masks: True values indicate positions to ignore.
            - For float masks: Values are directly added to attention scores.

        attn_mask : Optional[Tensor], default=None
            Attention mask of shape (tgt_len, src_len) or
            (..., num_heads, tgt_len, src_len).

        train_size : Optional[int], default=None
            When provided (requires k=None and v=None for self-attention), the full
            sequence is used as query while only the first ``train_size`` positions
            serve as key/value. Useful in the ICL transformer where only training
            samples provide context.

        rope : Optional[RotaryEmbedding]
            Rotary positional encoding.

        need_kv : bool, default=False
            If True, also returns the computed K and V projections along with
            the output. Useful for caching K/V for subsequent calls.

        need_weights : bool, default=False
            If True, also returns the pre-softmax attention scores of shape
            (..., num_heads, tgt_len, src_len) along with the output.
            Incompatible with ``cached_kv`` and dropout.

        Returns
        -------
        Union[Tensor, Tuple[Tensor, Tensor, Tensor]]
            If ``need_kv`` is False:
                Output tensor of shape (..., tgt_len, d_model).
            If ``need_kv`` is True:
                Tuple of (output, k, v) where:

                - output: shape (..., tgt_len, d_model)
                - k: shape (..., num_heads, src_len, head_dim)
                - v: shape (..., num_heads, src_len, head_dim)
        """

        if train_size is None:
            k = q if k is None else k
            v = q if v is None else v
        else:
            assert k is None and v is None, "k and v must be None when train_size is provided"
            k = v = q[..., :train_size, :]

        k_proj, v_proj = None, None
        scores = None
        use_cache = cached_kv is not None

        if self.norm_first:
            # Pre-norm: normalize first, then apply attention
            q_normed = self.norm1(q)
            if use_cache:
                attn = self._attn_block(
                    q_normed, cached_kv=cached_kv, key_padding_mask=key_padding_mask, attn_mask=attn_mask, rope=rope
                )
            else:
                if train_size is None:
                    k_normed = self.norm1(k) if k is not q else q_normed
                    v_normed = self.norm1(v) if v is not k else k_normed
                else:
                    k_normed = v_normed = q_normed[..., :train_size, :]

                attn_result = self._attn_block(
                    q_normed,
                    k_normed,
                    v_normed,
                    key_padding_mask=key_padding_mask,
                    attn_mask=attn_mask,
                    rope=rope,
                    need_kv=need_kv,
                    need_weights=need_weights,
                )

                if need_kv and isinstance(attn_result, tuple):
                    attn, k_proj, v_proj = attn_result
                elif need_weights and isinstance(attn_result, tuple):
                    attn, scores = attn_result
                else:
                    attn = attn_result

            x = q + self.post_attn_norm(attn)
            ff = self.post_ff_norm(self._ff_block(self.norm2(x)))
            x = torch.add(x, ff, out=out)
        else:
            # Post-norm: attention first, then normalize
            if use_cache:
                attn = self._attn_block(
                    q, cached_kv=cached_kv, key_padding_mask=key_padding_mask, attn_mask=attn_mask, rope=rope
                )
            else:
                attn_result = self._attn_block(
                    q, k, v, key_padding_mask=key_padding_mask, attn_mask=attn_mask, rope=rope, need_kv=need_kv,
                    need_weights=need_weights,
                )

                if need_kv and isinstance(attn_result, tuple):
                    attn, k_proj, v_proj = attn_result
                elif need_weights and isinstance(attn_result, tuple):
                    attn, scores = attn_result
                else:
                    attn = attn_result

            x = self.norm1(q + attn)
            x = self.norm2(x + self._ff_block(x))
            if out is not None:
                x = out.copy_(x)

        if need_kv and k_proj is not None:
            return x, k_proj, v_proj

        if need_weights and scores is not None:
            return x, scores

        return x

    def _attn_block(
        self,
        q: Tensor,
        k: Optional[Tensor] = None,
        v: Optional[Tensor] = None,
        cached_kv: Optional[KVCacheEntry] = None,
        key_padding_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        rope: Optional[RotaryEmbedding] = None,
        need_kv: bool = False,
        need_weights: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, ...]]:
        result = self.attn(
            q,
            k,
            v,
            cached_kv=cached_kv,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            rope=rope,
            need_kv=need_kv,
            need_weights=need_weights,
        )
        if need_kv and isinstance(result, tuple):
            attn, k_proj, v_proj = result
            return self.dropout1(attn), k_proj, v_proj
        if need_weights and isinstance(result, tuple):
            attn, scores = result
            return self.dropout1(attn), scores
        return self.dropout1(result)

    def _ff_block(self, x: Tensor) -> Tensor:
        if self.ffn_impl == "swiglu":
            return self.ffn(x)
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class InducedSelfAttentionBlock(CachedInducedSelfAttentionBlock):
    """The interleaved row stack can write cached attention into a reusable buffer."""

    def replay_cached(self, src: Tensor, entry: KVCacheEntry, out: Optional[Tensor] = None) -> Tensor:
        """Apply cached inducing attention and restore padding before reusing the buffer."""
        # Compute the mask before writing the residual when src and out alias.
        skip_mask = (src == self.skip_value).all(dim=(-2, -1))
        result = self.multihead_attn2(src, cached_kv=entry, out=out)
        return result.masked_fill_(skip_mask[..., None, None], self.skip_value)

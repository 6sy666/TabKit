"""Translate LG's slash-separated tensor roles to the shared transformer layers."""

import torch


def convert_weights(weights, config):
    source = dict(weights)
    result = {}

    def copy(dst, src, *, bias=False):
        result[dst + ".weight"] = source.pop(src + "/weight")
        if bias:
            result[dst + ".bias"] = source.pop(src + "/bias")

    def block(dst, src, *, scale=True, rotary=None):
        for target, role in (
            ("query_norm", "query-norm"),
            ("key_value_norm", "context-norm"),
            ("mlp.0", "feedforward-norm"),
        ):
            result[f"{dst}.{target}.weight"] = source.pop(f"{src}/{role}/gain")
        for target, role in (
            ("attn.qkv_lin", "query-key-value"),
            ("attn.out_lin", "attention-output"),
            ("mlp.1", "feedforward-in"),
            ("mlp.3", "feedforward-out"),
        ):
            copy(f"{dst}.{target}", f"{src}/{role}", bias=True)
        scaling = dst + ".attn.sdpa.query_scaling"
        if scale:
            result[scaling + ".head_scale"] = source.pop(src + "/head-scale")
        if rotary is not None:
            copy(scaling + ".gate.0", src + "/gate-in", bias=True)
            copy(scaling + ".gate.2", src + "/gate-out", bias=True)
            for name in ("query", "key"):
                result[f"{dst}.attn.{name}_transform.0.inv_freq"] = rotary

    cells = "row_embedding.cell_embedding."
    for kind in ("numeric", "categorical"):
        role = "numerical" if kind == "numeric" else kind
        result[cells + kind] = source.pop(f"cell/periodic-{role}/frequencies")
    parts = ("periodic-numerical", "periodic-categorical", "rank", "value", "missing")
    result[cells + "projection.weight"] = torch.cat(
        [source.pop(f"cell/{part}/weight") for part in parts], dim=1
    )
    result[cells + "projection.bias"] = source.pop("cell/value/bias")
    for dst, src in (("row_embedding", "cell"), ("icl_block", "context")):
        result[dst + ".label_bias"] = source.pop(src + "/label/bias")
        label = source.pop(src + "/label/weight")
        if config.task == "classification":
            result[dst + ".y_emb.weight"] = label.mT.contiguous()
        else:
            result[dst + ".y_lin.weight"] = label
    result["row_embedding.headers"] = source.pop("column-scale/tokens")
    copy("row_embedding.scale", "column-scale", bias=True)
    result["row_embedding.readout_token"] = source.pop("row/tokens")
    rotary = source.pop("row/stored-rotary-frequencies")
    for i in range(config.num_embedding_layers):
        column = f"row_embedding.col_blocks.{i}"
        result[column + ".inducing_points"] = source.pop(f"column/{i}/summary-vectors")
        block(column + ".inducing_block", f"column/{i}/gather")
        block(column + ".output_block", f"column/{i}/spread", scale=False)
        block(f"row_embedding.row_blocks.{i}", f"row/{i}", rotary=rotary)
    for i in range(config.num_icl_layers):
        block(f"icl_block.layers.{i}", f"context/{i}")
    result["row_embedding.norm.weight"] = source.pop("row/final-norm/gain")
    result["icl_block.norm.weight"] = source.pop("context/final-norm/gain")
    result["head.hidden.0.weight"] = source.pop("head/norm/gain")
    copy("head.hidden.1", "head/hidden-in")
    copy("head.hidden.3", "head/hidden-out")
    copy("head.output", "head/output", bias=True)
    if source:
        raise ValueError(f"Unexpected EXAONE checkpoint roles: {sorted(source)}")
    return result

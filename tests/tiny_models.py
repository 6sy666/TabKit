"""Small, local inputs and models for tests that run without network access."""

import numpy as np
import pandas as pd


class Member:
    """Return fixed predictions and count how often an ensemble uses this member."""

    def __init__(self, values, classes=None):
        self.values = values
        self.classes_ = classes
        self.calls = 0

    def predict(self, X):
        self.calls += 1
        return self.values

    predict_proba = predict


def mixed_table(task):
    rng = np.random.default_rng(47)
    a = rng.normal(size=34)
    b = rng.normal(size=34)
    category = pd.Categorical(np.resize(["a", "b", "c"], 34).astype(object))
    X = pd.DataFrame({"a": a.copy(), "b": b.copy(), "category": category, "constant": 1.0})
    X.loc[1, "a"] = np.nan
    X.loc[3, "category"] = None
    X.loc[31, "b"] = np.nan
    query = X.iloc[30:].copy()
    query["category"] = pd.Categorical(["unseen", "a", None, "b"])
    if task == "classification":
        y = np.asarray(["omega", "alpha", "delta"])[(a[:30] > 0).astype(int) + (b[:30] > 0)]
    else:
        y = 15.0 * a[:30] - b[:30] + 2.0
    return X.iloc[:30].copy(), y, query


def save_lightpfn_checkpoint(model, directory):
    """Build a small fixture in the upstream two-file format."""
    import json
    from dataclasses import asdict
    from safetensors.torch import save_file

    state = {key: val.detach().contiguous().clone() for key, val in model.state_dict().items()}
    save_file(state, directory / "model.safetensors")
    (directory / "config.json").write_text(json.dumps(asdict(model.cfg)))


def small_kumo_architecture(**options):
    return dict(
        cell_channels=32, icl_channels=64, num_embedding_layers=1, num_icl_layers=1,
    ) | options


def small_kumo_head(task="classification"):
    """Build a trainable head without depending on the pretraining example's size."""
    import torch
    import tabkit as tk

    config = tk.KumoConfig(task=task, **small_kumo_architecture())
    factory = (
        tk.AutoModelForTabularClassification
        if task == "classification"
        else tk.AutoModelForTabularRegression
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return factory.from_config(config)


def small_tabfm_architecture(**options):
    return dict(
        channels=8, num_icl_layers=2, num_embedding_layers=1,
        num_inducing_points=4, num_readout_tokens=2, num_icl_heads=2,
        num_embedding_row_heads=2, num_embedding_col_heads=2,
    ) | options


def small_lightpfn_architecture():
    return dict(
        col_dim=32, n_cls=2, icl_blocks=2, icl_heads=4, icl_kv_heads_test=1,
        col_blocks=1, row_blocks=1, n_inducing=4, n_thinking=2,
    )


def small_icl_architecture(**options):
    return dict(
        embed_dim=32, col_num_blocks=1, row_num_blocks=1, icl_num_blocks=2,
        col_nhead=4, row_nhead=4, icl_nhead=4, row_num_cls=2, col_num_inds=4,
    ) | options


def small_inpriora_architecture(**options):
    return dict(
        embed_dim=16, column_blocks=1, row_blocks=1, icl_blocks=1,
        column_heads=2, row_heads=2, icl_heads=2, row_cls_tokens=2,
        column_inducing_points=4,
    ) | options


def small_seldon_architecture(task="classification"):
    block = {"num_blocks": 2, "nhead": 2, "bias_free_ln": True}
    width = {"max_classes": 4} if task == "classification" else {"num_quantiles": 9}
    return dict(
        embed_dim=16, use_rmsnorm=True, head={"task": task, **width},
        col=block, row={**block, "num_cls": 2}, icl=block, num_inducing_points=4,
        num_frequencies=4, icl_channels=32, num_icl_key_value_heads_for_query=1,
    )


def small_tabpfn3_architecture(**options):
    return dict(
        embed_dim=16,
        dist_embed_num_blocks=1,
        dist_embed_num_heads=2,
        dist_embed_num_inducing_points=4,
        feat_agg_num_blocks=1,
        feat_agg_num_heads=2,
        feat_agg_num_cls_tokens=2,
        nlayers=8,
        icl_num_heads=4,
        max_num_classes=8,
        num_buckets=32,
        decoder_num_heads=2,
        decoder_head_dim=8,
    ) | options

"""Resolve local or authenticated release weights and declare shareable modules."""

import os
from pathlib import Path

from ...batching import ServingBatchSizing
from ...weights import HubWeights


def resolve_checkpoint(task, root, version, name):
    if isinstance(root, HubWeights):
        if version == "v2":
            release = "TabPFN-v2-reg" if task == "regression" else "TabPFN-v2-clf"
            return root.download(f"Prior-Labs/{release}", name)
        release = {
            "v2.5": "tabpfn_2_5",
            "v2.6": "tabpfn_2_6",
            "v3": "tabpfn_3",
            "v3.5": "tabpfn_3_5",
            "v3.5-fast": "tabpfn_3_5",
        }[version]
        repo = f"Prior-Labs/{release}"
        if not root.offline:
            if (cached := root.cached_file(repo, name)) is not None:
                return cached
            from tabpfn.browser_auth import ensure_license_accepted

            ensure_license_accepted(hf_repo_id=release)
        return root.download(repo, name)
    if root is not None and root != "auto":
        path = Path(root)
        return path / name if path.is_dir() else path

    if cache_dir := os.environ.get("TABPFN_MODEL_CACHE_DIR"):
        cached = Path(cache_dir) / name
        if cached.is_file():
            return cached

    # Use the publisher's authenticated download flow for gated weights.
    try:
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import download_model, prepend_cache_path
    except ModuleNotFoundError as exc:
        if exc.name != "tabpfn":
            raise
        raise RuntimeError(
            "Pass model_path (TabArena: --weights-dir) for a local TabPFN "
            "checkpoint, or install tfmkit[tabpfn] for authorized downloads."
        ) from exc

    path = Path(prepend_cache_path(name))
    if not path.is_file():
        result = download_model(
            path,
            version=ModelVersion(version),
            model_name=name,
            which="regressor" if task == "regression" else "classifier",
        )
        if result != "ok":
            raise result[0]
    return path


def readonly_support_modules(options):
    return ("network",) if options == {"recipe": "official"} else ()


def row_encoder_sizing(head, shape, classes, device, *, max_query_rows=None):
    """Both third-generation PFNs aggregate feature tokens before row attention."""
    arch = head.config.network_config()
    readouts = arch.feat_agg_num_cls_tokens
    return ServingBatchSizing.row_encoder(
        shape,
        head.config.num_estimators,
        classes or arch.num_buckets,
        device,
        cell_width=arch.embed_dim,
        row_width=readouts * arch.embed_dim,
        readouts=readouts,
        inducing_points=arch.dist_embed_num_inducing_points,
        column_layers=arch.dist_embed_num_blocks,
        icl_layers=arch.nlayers,
        max_query_rows=max_query_rows,
    )

# Copyright (c) Prior Labs GmbH 2026. Adapted from TabPFN; see NOTICE.
"""TabPFN row fingerprints, with bounded host transfers and rounding workspace."""

import hashlib
from collections import defaultdict

import numpy as np
import torch


_HASH_BLOCK_BYTES = 1 << 26
_MASK = 2**64 - 1


def _hash_row(raw, salt):
    digest = hashlib.sha256(raw + salt).digest()
    return int.from_bytes(digest[-8:], "big") / _MASK


def fingerprints(x, n_cells, *, support, dtype=None):
    is_tensor = isinstance(x, torch.Tensor)
    if dtype is None:
        dtype = x[:0].detach().cpu().numpy().dtype if is_tensor else x.dtype
    dtype = np.dtype(dtype)
    hashes = np.empty(len(x), dtype=dtype)
    rows = max(1, _HASH_BLOCK_BYTES // max(1, x.shape[1] * dtype.itemsize))
    salt = n_cells.to_bytes(8, "little")
    offsets = defaultdict(int)
    used = set()
    for start in range(0, len(x), rows):
        block = x[start : start + rows]
        if is_tensor:
            block = block.detach().cpu().numpy()
        block = block.astype(dtype, copy=False)
        rounded = np.ascontiguousarray(np.around(block, decimals=12))
        for i, row in enumerate(rounded):
            raw = row.tobytes()
            base = value = _hash_row(raw, salt)
            if support:
                offset = offsets[base]
                if offset:
                    value = _hash_row(raw, (n_cells + offset).to_bytes(8, "little"))
                retries = 0
                while value in used and not np.isnan(block[i]).all():
                    retries += 1
                    if retries > 100:
                        raise RuntimeError(f"Fingerprint collision for row {start + i}")
                    offset += 1
                    value = _hash_row(raw, (n_cells + offset).to_bytes(8, "little"))
                offsets[base] = offset + 1
                used.add(value)
            hashes[start + i] = value
    return hashes

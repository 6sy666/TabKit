# Copyright (c) Prior Labs GmbH 2026. Adapted from TabPFN; see NOTICE.
"""Stage fitted member tables directly into the tensor consumed by the network."""

import torch

from .v2_preprocessing.pipeline_interface import SharedColumnsTable
from .v2_preprocessing.utils import as_tensor_to_read


_MODEL_INPUT_BLOCK_BYTES = 1 << 28


def copy_rows(source, out):
    """Gather and cast rows without materializing a full member on the host."""
    if isinstance(source, SharedColumnsTable) and source.is_base():
        source = source.base
    rows = max(
        1,
        _MODEL_INPUT_BLOCK_BYTES
        // max(1, out.shape[1] * max(source.itemsize, out.element_size())),
    )
    for start in range(0, len(source), rows):
        stop = min(start + rows, len(source))
        dest = out[start:stop]
        if (
            isinstance(source, SharedColumnsTable)
            and dest.device.type == "cpu"
            and dest.dtype == torch.from_numpy(source.own[:0]).dtype
        ):
            source.copy_rows_into(start, stop, dest)
        else:
            dest.copy_(as_tensor_to_read(source[start:stop]))


def member_input(train, query, device):
    n = len(train)
    rows = n if query is None else n + len(query)
    out = torch.empty((rows, train.shape[1]), dtype=torch.float32, device=device)
    copy_rows(train, out[:n])
    if query is not None:
        copy_rows(query, out[n:])
    return out

# Column gathering adapted from Prior Labs TabPFN. See models/_tabpfn_shared/NOTICE.
# Copyright (c) Prior Labs GmbH 2026. Apache-2.0.
"""Materialize a member's feature order without changing its device or precision."""

import numpy as np
import torch

# Avoid waking a large Torch pool for a short shuffle. Bound both the serial
# advanced-indexing temporary and the parallel gather's cast buffer.
_SERIAL_CELLS = 1 << 16
_PARALLEL_BYTES = 64 << 20


def _indices(indices, width):
    indices = np.asarray(indices)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("Expected one-dimensional integer column indices")
    if indices.dtype.kind == "i" and (indices < 0).any():
        indices = np.arange(width)[indices]
    return indices


def _index_tensor(indices):
    # NumPy views can be read-only or have negative strides.
    return torch.from_numpy(
        np.require(indices, dtype=np.int64, requirements=["C", "W"])
    )


def _copy_array(values, indices, out, columns):
    """Fill a row block at a time, optionally scattering to a subset of columns."""
    if not len(indices):
        return
    threads = torch.get_num_threads()
    parallel = (
        (threads < 8 or len(values) * len(indices) > threads * (1 << 17))
        and values.dtype in (np.float32, np.float64)
        and out.dtype in (np.float32, np.float64)
        and (values.flags.c_contiguous or values.flags.f_contiguous)
        and values.flags.writeable
        and out.strides[1] == out.itemsize
        and out.strides[0] >= 0
    )
    if not parallel:
        dest = slice(None) if columns is None else columns
        rows = max(1, _SERIAL_CELLS // len(indices))
        for start in range(0, len(values), rows):
            block = slice(start, start + rows)
            out[block, dest] = values[block, indices]
        return

    source, target = torch.from_numpy(values), torch.from_numpy(out)
    index = _index_tensor(indices)
    dest = None if columns is None else _index_tensor(columns)
    rows = max(
        1, _PARALLEL_BYTES // (len(indices) * max(values.itemsize, out.itemsize))
    )
    for start in range(0, len(values), rows):
        block = slice(start, start + rows)
        x, y = source[block], target[block]
        order = index.expand(len(x), -1)
        if dest is not None:
            y.index_copy_(1, dest, x.gather(1, order).to(y.dtype))
        elif x.dtype == y.dtype:
            torch.gather(x, 1, order, out=y)
        else:
            y.copy_(x.gather(1, order))


def gather_columns(values, indices, dtype=None, *, out=None, columns=None, order="C"):
    """Select ordered, possibly repeated feature indices along the last axis.

    Tensor inputs stay on their device and retain gradients. For a NumPy table,
    pass an output view to assemble members directly, optionally writing just
    the specified distinct destination columns. Input and output storage must be
    distinct. When given, `out` determines the output dtype and layout.
    """
    if out is not None and dtype is not None:
        raise ValueError("Specify either dtype or out")
    if isinstance(values, torch.Tensor):
        if columns is not None or order != "C":
            raise ValueError(
                "Destination columns and array layout require a NumPy input"
            )
        if isinstance(indices, torch.Tensor):
            if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected one-dimensional integer column indices")
        else:
            indices = _index_tensor(_indices(indices, values.shape[-1]))
        selected = values.index_select(-1, indices.to(device=values.device))
        if out is not None:
            if (
                not isinstance(out, torch.Tensor)
                or out.device != values.device
                or out.shape != selected.shape
            ):
                raise ValueError(
                    "The destination must match the selected shape and device"
                )
            return out.copy_(selected)
        return selected if dtype is None else selected.to(dtype=dtype)

    if not isinstance(values, np.ndarray) or values.ndim != 2:
        raise ValueError("Expected a two-dimensional NumPy table or a Tensor")
    indices = _indices(indices, values.shape[1])
    shape = (len(values), len(indices))
    if out is None:
        if columns is not None:
            raise ValueError("Destination columns require an output array")
        out = np.empty(
            shape, dtype=values.dtype if dtype is None else dtype, order=order
        )
    else:
        if not isinstance(out, np.ndarray) or out.ndim != 2 or not out.flags.writeable:
            raise ValueError("Expected a writable two-dimensional output array")
        if columns is not None:
            columns = _indices(columns, out.shape[1])
        if (len(out), out.shape[1] if columns is None else len(columns)) != shape:
            raise ValueError("The destination must match the selected rows and columns")
    _copy_array(values, indices, out, columns)
    return out

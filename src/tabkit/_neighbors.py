"""Blockwise exact Euclidean retrieval on support-standardized features."""

import pandas as pd
import torch

from .tab_tensor import TabTensor


def _matrix(table):
    if isinstance(table, TabTensor):
        return table.numeric_values(table.columns, dtype=torch.float64)
    if isinstance(table, torch.Tensor):
        return table.detach().double()
    if isinstance(table, pd.DataFrame):
        if not all(pd.api.types.is_numeric_dtype(dt) for dt in table.dtypes):
            raise ValueError("NearestContext needs numerical columns")
        table = table.to_numpy(dtype=float, copy=True, na_value=float("nan"))
    return torch.as_tensor(table, dtype=torch.float64)


def _blocks(table, size):
    rows = getattr(table, "iloc", table)
    for start in range(0, len(table), size):
        yield start, _matrix(rows[start : start + size])


class ExactNeighbors:
    def __init__(self, support, batch_size, support_batch_size):
        self.support = support
        self.batch_size = batch_size
        self.support_batch_size = support_batch_size
        # Merge population moments. Keep the original table and O(features)
        # statistics instead of another dense, standardized copy of the table.
        with torch.no_grad():
            for n, block in _blocks(support, support_batch_size):
                variance, center = torch.var_mean(block, dim=0, correction=0)
                total = n + len(block)
                if n == 0:
                    mean, m2 = center, variance * len(block)
                else:
                    delta = center - mean
                    mean = mean + delta * (len(block) / total)
                    m2 = m2 + variance * len(block) + delta.square() * (n * len(block) / total)
            std = (m2 / len(support)).sqrt()
            if not (std.isfinite() & mean.isfinite()).all():
                raise ValueError("NearestContext needs finite numerical inputs")
            self.mean, self.scale = mean, std.masked_fill(std == 0, 1)

    def search(self, X_query, k):
        for _, query in _blocks(X_query, self.batch_size):
            yield from self._search_block(query, k)

    @torch.no_grad()
    def _search_block(self, query, k):
        if not query.isfinite().all():
            raise ValueError("NearestContext needs finite numerical inputs")
        q = (query.to(self.mean) - self.mean) / self.scale
        best = None
        for offset, block in _blocks(self.support, self.support_batch_size):
            distances = torch.cdist(
                q, (block - self.mean) / self.scale,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            # Merge in input order. A stable sort keeps the lower support
            # position on exact ties, including ties across block boundaries.
            if best is not None:
                distances = torch.cat((best, distances), dim=1)
            order = distances.argsort(dim=1, stable=True)[:, :k]
            if best is None:
                positions = order.clone()
            else:
                previous = best.size(1)
                positions = torch.where(
                    order < previous,
                    positions.gather(1, order.clamp_max(previous - 1)),
                    order - previous + offset,
                )
            best = distances.gather(1, order)
        return positions.sort(dim=1).values.tolist()

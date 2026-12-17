"""A small offline prior for development and reproducibility checks."""

from dataclasses import dataclass
from random import Random

import torch
from torch.utils.data import get_worker_info

from ..batch import TableEpisode
from ._base import OnlinePrior, bounds


@dataclass(kw_only=True)
class GaussianPrior(OnlinePrior):
    """Draw a new cluster direction or regression slope for each table."""

    num_rows: int | tuple[int, int] = 64
    num_columns: int | tuple[int, int] = 8
    support_fraction: float | tuple[float, float] = 0.75
    group_size: int = 1

    def __iter__(self):
        worker = get_worker_info()
        seed = self.seed + (worker.id if worker else 0)
        layout = Random(seed)
        rng = torch.Generator().manual_seed(seed)
        while True:
            rows = layout.randint(*bounds(self.num_rows))
            columns = layout.randint(*bounds(self.num_columns))
            split = int(rows * layout.uniform(*bounds(self.support_fraction)))
            for _ in range(self.group_size):
                direction = torch.randn(columns, generator=rng)
                x = torch.randn(rows, columns, generator=rng)
                classes = ()
                if self.task == "classification":
                    y = torch.randint(2, (rows,), generator=rng)
                    y[1] = 1 - y[0]
                    x += (2 * y[:, None] - 1) * direction
                    classes = (0, 1)
                else:
                    y = x @ direction
                    y = (y - y[:split].mean()) / y[:split].std(correction=0).clamp_min(1e-6)
                std, mean = torch.std_mean(x[:split], dim=0)
                x = (x - mean) / std.clamp_min(1e-6)
                yield TableEpisode(
                    x, y[:split], torch.zeros(columns, dtype=torch.bool), y[split:], classes
                )

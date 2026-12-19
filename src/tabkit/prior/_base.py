"""Shared layout and worker settings for online table priors."""

from dataclasses import dataclass, replace

from torch.utils.data import IterableDataset, get_worker_info

from ..batch import TabEpisode
from ..task import TabTask
from .steps import apply_steps


def bounds(value):
    return value if isinstance(value, tuple) else (value, value)


@dataclass(kw_only=True)
class OnlinePrior(IterableDataset[TabEpisode | TabTask]):
    task: str = "classification"
    num_rows: int | tuple[int, int] = 1024
    num_columns: int | tuple[int, int]
    support_fraction: float | tuple[float, float] = (0.3, 0.9)
    group_size: int
    seed: int = 0
    raw: bool = False
    steps: tuple[str | dict, ...] = ()
    max_attempts: int = 100

    is_infinite = True

    @property
    def worker_seed(self):
        worker = get_worker_info()
        return self.seed + (worker.id if worker else 0)

    def __iter__(self):
        """Yield raw generated tasks or apply the recommended processor once."""
        tasks = self.raw_tasks()
        if self.steps:
            tasks = apply_steps(
                tasks, self.steps, seed=self.worker_seed, group_size=self.group_size,
                max_attempts=self.max_attempts,
            )
        if self.raw:
            return tasks
        processor = self.default_processor()
        return (processor.encode(table, task=self.task) for table in tasks)

    def raw_tasks(self):
        raise NotImplementedError("Implement raw_tasks() or supply an encoded __iter__()")

    def default_processor(self):
        from ..processing import TabProcessor

        return TabProcessor()

    def for_rank(self, rank: int, world_size: int):
        """Build a deterministic local stream without generating other ranks' tables."""
        if not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        return replace(self, seed=self.seed + rank * 100_003)

    def __post_init__(self):
        if not isinstance(self.steps, (list, tuple)):
            raise TypeError("steps must be a sequence of prior steps")
        self.steps = tuple(self.steps)
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if type(self.raw) is not bool:
            raise TypeError("raw must be a boolean")
        if self.task not in ("classification", "regression"):
            raise ValueError("Expected classification or regression")
        if type(self.group_size) is not int or self.group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for key, minimum in (("num_rows", 4), ("num_columns", 1)):
            low, high = bounds(getattr(self, key))
            if type(low) is not int or type(high) is not int or not minimum <= low <= high:
                raise ValueError(f"Expected {key} >= {minimum} or an ordered integer range")
        low, high = bounds(self.support_fraction)
        if not 0 < low <= high < 1:
            raise ValueError("support_fraction must be between zero and one")
        rows = bounds(self.num_rows)[0]
        if int(rows * low) < 2 or (self.task == "classification" and rows - int(rows * high) < 2):
            raise ValueError("Use at least two support rows and two query rows for classification")

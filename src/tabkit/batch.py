"""Encoded support and query rows, grouped by compatible table shapes."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .preprocessing.targets import TensorTarget


@dataclass(frozen=True)
class TabEpisode:
    """One encoded task. x contains support followed by query rows.

    categorical is a boolean feature mask. For classification, classes maps
    integer IDs to labels. Regression episodes have an empty vocabulary.
    target_stats holds the support center and scale for recovering target units.
    """

    x: torch.Tensor
    y_context: torch.Tensor
    categorical: torch.Tensor
    y_query: torch.Tensor | None
    classes: tuple
    target_stats: tuple[torch.Tensor, torch.Tensor] | None = None
    target_transform: "TensorTarget | None" = None

    @property
    def query_rows(self):
        return len(self.x) - len(self.y_context)

    def to(self, device, *, non_blocking=False):
        """Move values, labels and the feature mask together without breaking autograd."""

        def move(value):
            return value.to(device=device, non_blocking=non_blocking)

        return TabEpisode(
            move(self.x), move(self.y_context), move(self.categorical),
            None if self.y_query is None else move(self.y_query), self.classes,
            None if self.target_stats is None else tuple(map(move, self.target_stats)),
            None if self.target_transform is None else move(self.target_transform),
        )


@dataclass(frozen=True)
class TabBatch:
    task: str
    episodes: tuple[TabEpisode, ...]

    @classmethod
    def from_tasks(cls, tasks, *, task="classification", processing_class=None):
        """Apply one input processor to raw tasks for training or inference."""
        from .processing import TabProcessor

        processor = TabProcessor() if processing_class is None else processing_class
        batch = processor(tasks, task=task)
        if not isinstance(batch, TabBatch) or batch.task != task:
            raise ValueError("processing_class must return a TabBatch for the model task")
        return batch

    @classmethod
    def from_tensors(cls, x, y_context, *, y_query=None, categorical_mask=None, task="classification"):
        """Wrap encoded [batch, rows, columns] or [rows, columns] without fitting transforms.

        Use contiguous class IDs starting at zero, or regression targets already in
        model units. Query rows follow support rows. The batch axis is optional.
        """
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task {task!r}")
        if x.ndim == 2:
            x, y_context = x.unsqueeze(0), y_context.unsqueeze(0)
            if y_query is not None:
                y_query = y_query.unsqueeze(0)
        if x.ndim != 3 or min(x.shape) < 1 or not x.is_floating_point():
            raise ValueError("Expected floating features [batch, rows, columns]")
        batch, rows, columns = x.shape
        if y_context.ndim != 2 or len(y_context) != batch or not 0 < y_context.size(1) < rows:
            raise ValueError("Expected y_context [batch, support rows] and at least one query")
        if y_query is not None and y_query.shape != (batch, rows - y_context.size(1)):
            raise ValueError("Expected y_query [batch, query rows]")
        if categorical_mask is None:
            categorical_mask = torch.zeros(columns, dtype=torch.bool, device=x.device)
        if (
            categorical_mask.shape not in ((columns,), (batch, columns))
            or categorical_mask.dtype != torch.bool
        ):
            raise ValueError("Expected a boolean categorical_mask [columns] or [batch, columns]")
        masks = categorical_mask.to(x.device).expand(batch, columns)
        classification = task == "classification"
        for labels in (y_context, y_query):
            if labels is None:
                continue
            if classification and labels.dtype not in (torch.int32, torch.int64):
                raise ValueError("Encoded class IDs must be int32 or int64")
            if not classification and (not labels.is_floating_point() or not labels.isfinite().all()):
                raise ValueError("Expected finite floating regression targets")
        y_context = y_context.to(device=x.device, dtype=torch.long if classification else None)
        if y_query is not None:
            y_query = y_query.to(device=x.device, dtype=torch.long if classification else None)
        counts = [0] * batch
        if classification:
            # Validate all vocabularies together. Only their sizes are needed on the host.
            ordered = y_context.sort(dim=1).values
            last = ordered[:, -1]
            valid = (ordered[:, 0] == 0) & (last >= 1) & (ordered.diff(dim=1) <= 1).all(dim=1)
            if not valid.all():
                raise ValueError(
                    "Support class IDs must be contiguous from zero with at least two classes"
                )
            if y_query is not None and ((y_query < 0) | (y_query > last[:, None])).any():
                raise ValueError("Query labels include a class absent from the context")
            counts = (last + 1).tolist()
        episodes = tuple(
            TabEpisode(
                x[i], y_context[i], masks[i], None if y_query is None else y_query[i], tuple(range(n))
            )
            for i, n in enumerate(counts)
        )
        return cls(task, episodes)

    def to(self, device, *, non_blocking=False):
        """Move all episodes to one device while retaining class order and dtypes."""
        episodes = tuple(e.to(device, non_blocking=non_blocking) for e in self.episodes)
        return TabBatch(self.task, episodes)

    def groups(self):
        groups = defaultdict(list)
        for i, e in enumerate(self.episodes):
            groups[(e.x.device, e.x.shape, len(e.y_context), len(e.classes))].append(i)
        return groups.values()


@dataclass(frozen=True)
class TabDataCollator:
    """Collate source records for Trainer or torch.utils.data.DataLoader."""

    task: str = "classification"
    processing_class: Callable | None = None

    def __call__(self, records) -> TabBatch:
        from .task import TabTask

        group = tuple(records)
        if not group:
            raise ValueError("Expected at least one table")
        first = group[0]
        if not all(isinstance(item, type(first)) for item in group):
            raise TypeError("Each batch must use one representation for all tables")
        if isinstance(first, TabBatch):
            if len(group) != 1:
                raise ValueError("Leave batch_size=1 for preassembled TabBatch inputs")
            if first.task != self.task:
                raise ValueError("Batch task differs from model task")
            return first
        if isinstance(first, TabEpisode):
            if any(bool(ep.classes) != (self.task == "classification") for ep in group):
                raise ValueError("Episode task differs from model task")
            return TabBatch(self.task, group)
        if isinstance(first, TabTask):
            return TabBatch.from_tasks(group, task=self.task, processing_class=self.processing_class)
        raise TypeError("Expected TabTask, TabEpisode or TabBatch")


def tensor_targets(values, rows, kind):
    """Validate one column without copying the targets off device or detaching regression."""
    if values.shape == (rows, 1):
        values = values[:, 0]
    if (
        values.shape != (rows,) or values.is_complex()
        or (values.is_floating_point() and not values.isfinite().all())
    ):
        raise ValueError(f"Expected one finite {kind} target per row")
    return values

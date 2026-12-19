"""Weighted sampling of complete groups from independent online priors."""

from dataclasses import dataclass
from math import isfinite
from random import Random
from typing import TYPE_CHECKING

from ..task import TabTask
from ._base import OnlinePrior

if TYPE_CHECKING:
    from .auto import PriorConfig


def source_configs(sources):
    from .auto import PriorConfig

    if not isinstance(sources, (list, tuple)) or not sources:
        raise ValueError("A mixture needs a nonempty sequence of sources")
    configs = []
    for source in sources:
        if isinstance(source, str):
            source = PriorConfig(source)
        elif isinstance(source, dict):
            source = PriorConfig(**source)
        if not isinstance(source, PriorConfig):
            raise TypeError("Expected a prior name, PriorConfig or its dictionary representation")
        configs.append(source)
    return tuple(configs)


@dataclass(kw_only=True)
class MixturePrior(OnlinePrior):
    """Choose a raw source per group and apply one common processor to the result.

    Sources inherit the mixture's layout unless they specify their own row,
    column or support ranges. Source steps run before the mixture's steps.
    """

    sources: tuple["PriorConfig | str | dict", ...]
    weights: tuple[float, ...] | None = None
    num_columns: int | tuple[int, int] = (2, 100)
    group_size: int = 1

    def __post_init__(self):
        super().__post_init__()
        self.sources = source_configs(self.sources)
        if any(source.options.get("task", self.task) != self.task for source in self.sources):
            raise ValueError("All sources must match the mixture task")
        if self.weights is None:
            self.weights = (1.0,) * len(self.sources)
        self.weights = tuple(self.weights)
        if (
            len(self.weights) != len(self.sources)
            or any(not isfinite(w) or w < 0 for w in self.weights)
            or not 0 < sum(self.weights) < float("inf")
        ):
            raise ValueError("Provide one finite nonnegative weight per source with positive sum")

    def default_processor(self):
        from ..processing import TabProcessor

        return TabProcessor(
            categorical_encoding="preserve", feature_scaling="nan_standard",
            missing="preserve", clip=100.0, target_min_scale=1e-8,
        )

    def raw_tasks(self):
        from .auto import AutoPrior

        chooser = Random(f"mixture:{self.worker_seed}")
        seeds = Random(f"sources:{self.seed}")
        layout = {
            "num_rows": self.num_rows,
            "num_columns": self.num_columns,
            "support_fraction": self.support_fraction,
        }
        sources = []
        for config in self.sources:
            # Reuse saved layouts and steps. The mixture owns sharding and encoding.
            options = {**layout, **config.options}
            options.update(
                raw=True, task=self.task, group_size=self.group_size, seed=seeds.getrandbits(63)
            )
            sources.append(AutoPrior.from_name(config.name, **options))
        # Each selected source advances its own iterator across all its groups.
        streams = {}
        while True:
            i = chooser.choices(range(len(sources)), weights=self.weights)[0]
            if i not in streams:
                streams[i] = iter(sources[i])
            for _ in range(self.group_size):
                table = next(streams[i])
                if not isinstance(table, TabTask):
                    raise TypeError(f"Mixture source {self.sources[i].name!r} must yield raw TabTasks")
                yield table

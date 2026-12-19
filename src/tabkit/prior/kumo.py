"""Online synthetic tables for TabKit training."""

from collections.abc import Iterator
from dataclasses import dataclass, field

from ..task import TabTask
from ._base import OnlinePrior, bounds


@dataclass(kw_only=True)
class KumoPrior(OnlinePrior):
    """Infinite stream of Kumo SCM episodes. Install tfmkit[kumo-prior].

    A scalar fixes a dimension, a (low, high) pair samples it. num_classes
    defaults to (2, 10) for classification. group_size successive tables
    share a row count, split, class budget and column bucket. Set it to the
    optimizer batch size for the single-group Kumo recipe. Sampling runs on
    CPU. Recreating the iterator replays the seed, with separate worker seeds.

    Use raw=True to return generated tasks before support-fitted processing.
    impute_missing controls only the default processor. prior_options forwards
    probability overrides to the Kumo SCM recipe.
    """

    num_columns: int | tuple[int, int] = (2, 100)
    num_classes: int | tuple[int, int] | None = None
    group_size: int = 1
    impute_missing: bool = False
    replay_small: bool = False
    keep_trivial_prob: float = 0.5
    min_regression_train_std: float = 0.1
    prior_options: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        if self.num_classes is not None:
            if self.task == "regression":
                raise ValueError("num_classes only applies to classification")
            low, high = bounds(self.num_classes)
            if type(low) is not int or type(high) is not int or not 2 <= low <= high:
                raise ValueError("Expected num_classes >= 2 or an ordered integer range")
        if not all(0 <= p <= 1 for p in (self.keep_trivial_prob, *self.prior_options.values())):
            raise ValueError("Kumo sampling probabilities must be in [0, 1]")

    def default_processor(self):
        from ..processing import TabProcessor

        return TabProcessor(
            categorical_encoding="preserve", feature_scaling="nan_standard", clip=100.0,
            missing="zero" if self.impute_missing else "preserve", target_min_scale=1e-8,
        )

    def build_generator(self):
        """Build a fresh SDM SCMPrior. Override to replace individual SCM components."""
        try:
            from sdm import Task
            from sdm.prior import UniformInt

            from ._kumo_recipe import make_prior
        except ImportError as exc:
            raise ImportError("Install 'tfmkit[kumo-prior]' to use KumoPrior") from exc
        prior = make_prior(Task(self.task), **self.prior_options)
        prior.schema_sampler.num_columns = UniformInt(*bounds(self.num_columns))
        if self.num_classes is not None:
            prior.schema_sampler.num_classes = UniformInt(*bounds(self.num_classes))
        return prior

    def raw_tasks(self) -> Iterator[TabTask]:
        try:
            from ._kumo_loader import tasks
        except ImportError as exc:
            raise ImportError("Install 'tfmkit[kumo-prior]' to use KumoPrior") from exc
        return tasks(self, self.build_generator())

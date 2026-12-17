"""Online synthetic tables for TabKit training."""

from collections.abc import Iterator
from dataclasses import dataclass, field

from ..batch import TableEpisode
from ._base import OnlinePrior, bounds


@dataclass(kw_only=True)
class KumoPrior(OnlinePrior):
    """Infinite stream of Kumo SCM episodes. Install tfmkit[kumo-prior].

    A scalar fixes a dimension, a (low, high) pair samples it. num_classes
    defaults to (2, 10) for classification. group_size successive tables
    share a row count, split, class budget and column bucket. Set it to the
    optimizer batch size for the single-group Kumo recipe. Sampling runs on
    CPU. Recreating the iterator replays the seed, with separate worker seeds.

    The default preserves categorical masks and missing values. Set
    impute_missing=True for heads that require finite inputs. prior_options
    forwards probability overrides to the Kumo SCM recipe.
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

    def __iter__(self) -> Iterator[TableEpisode]:
        try:
            from ._kumo_loader import episodes
        except ImportError as exc:
            raise ImportError("Install 'tfmkit[kumo-prior]' to use KumoPrior") from exc
        return episodes(self)

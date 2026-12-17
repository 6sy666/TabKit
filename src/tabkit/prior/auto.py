"""Resolve local prior configurations against an explicit registry."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ._base import OnlinePrior
from .gaussian import GaussianPrior
from .kumo import KumoPrior
from .tabicl_v2 import TabICLV2Prior

_PRIORS = {"gaussian": GaussianPrior, "kumo": KumoPrior, "tabiclv2": TabICLV2Prior}


def list_priors() -> tuple[str, ...]:
    return tuple(sorted(_PRIORS))


def register_prior(name: str, prior: type[OnlinePrior]) -> None:
    """Register a seeded, repeatable OnlinePrior subclass in this process."""
    if not name or name != name.strip():
        raise ValueError("Expected a nonempty prior name without surrounding whitespace")
    if name in _PRIORS:
        raise ValueError(f"Prior {name!r} is already registered")
    if not isinstance(prior, type) or not issubclass(prior, OnlinePrior):
        raise TypeError("Expected an OnlinePrior subclass")
    _PRIORS[name] = prior


@dataclass(frozen=True)
class PriorConfig:
    """A registry name and the keyword arguments of the prior constructor."""

    name: str
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        # JSON has no tuple type. Only layout ranges use tuples in the built-ins.
        options = dict(self.options)
        for key in ("num_rows", "num_columns", "support_fraction", "num_classes"):
            if isinstance(options.get(key), list):
                options[key] = tuple(options[key])
        object.__setattr__(self, "options", options)

    def save_pretrained(self, directory):
        path = Path(directory) / "prior_config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    @classmethod
    def from_pretrained(cls, directory):
        return cls(
            **json.loads((Path(directory) / "prior_config.json").read_text(encoding="utf-8"))
        )


class AutoPrior:
    """Build a prior without importing optional generator dependencies until iteration."""

    @staticmethod
    def from_name(name: str, **options) -> OnlinePrior:
        if name not in _PRIORS:
            raise ValueError(f"Unknown prior {name!r}. Choose from {list_priors()}")
        return _PRIORS[name](**options)

    @classmethod
    def from_config(cls, config: PriorConfig, **overrides) -> OnlinePrior:
        return cls.from_name(config.name, **{**config.options, **overrides})

    @classmethod
    def from_pretrained(cls, directory, **overrides) -> OnlinePrior:
        return cls.from_config(PriorConfig.from_pretrained(directory), **overrides)

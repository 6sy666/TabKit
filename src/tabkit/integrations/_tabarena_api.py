"""Imports shared by the TabArena v0.1 and BeyondArena benchmark adapters."""

from importlib.util import find_spec

# TabArena moved both benchmark families under legacy when v0.2 landed.
if find_spec("tabarena.legacy") is not None:
    from tabarena.legacy.benchmark.exec_models.autogluon import AGModelWrapper, AGSingleBagWrapper
    from tabarena.legacy.benchmark.experiment import (
        BeyondArenaExperimentBundle,
        TabArenaV0pt1ExperimentBundle,
        YamlExperimentSerializer,
    )
    from tabarena.legacy.benchmark.experiment.experiment_runner import ExperimentRunner
    from tabarena.legacy.benchmark.task.metadata import TaskSubset
else:
    from tabarena.benchmark.exec_models.autogluon import AGModelWrapper, AGSingleBagWrapper
    from tabarena.benchmark.experiment import (
        BeyondArenaExperimentBundle,
        TabArenaV0pt1ExperimentBundle,
        YamlExperimentSerializer,
    )
    from tabarena.benchmark.experiment.experiment_runner import ExperimentRunner
    from tabarena.benchmark.task.metadata import TaskSubset

__all__ = [
    "AGModelWrapper",
    "AGSingleBagWrapper",
    "BeyondArenaExperimentBundle",
    "ExperimentRunner",
    "TabArenaV0pt1ExperimentBundle",
    "TaskSubset",
    "YamlExperimentSerializer",
]

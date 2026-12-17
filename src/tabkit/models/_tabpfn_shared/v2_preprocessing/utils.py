# Adapted from Prior Labs TabPFN e1a3550. See ../LICENSE and NOTICE.
from __future__ import annotations

import warnings
from typing import Any
import numpy as np
import torch

MAXINT_RANDOM_SEED = int(np.iinfo(np.int32).max)
DEFAULT_NUMPY_PREPROCESSING_DTYPE = np.float64


def infer_random_state(
    random_state: int | np.random.RandomState | np.random.Generator | None,
) -> tuple[int, np.random.Generator]:
    """Infer the random state from the given input.

    Args:
        random_state: The random state to infer.

    Returns:
        A static integer seed and a random number generator.
    """
    if isinstance(random_state, (int, np.integer)):
        np_rng = np.random.default_rng(random_state)
        static_seed = int(random_state)
    elif isinstance(random_state, np.random.RandomState):
        static_seed = int(random_state.randint(0, MAXINT_RANDOM_SEED))
        np_rng = np.random.default_rng(static_seed)
    elif isinstance(random_state, np.random.Generator):
        np_rng = random_state
        static_seed = int(np_rng.integers(0, MAXINT_RANDOM_SEED))
    elif random_state is None:
        np_rng = np.random.default_rng()
        static_seed = int(np_rng.integers(0, MAXINT_RANDOM_SEED))
    else:
        raise ValueError(f"Invalid random_state {random_state}")

    return static_seed, np_rng


def as_tensor_to_read(array: np.ndarray | torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """`torch.as_tensor` of an array the caller only reads, which may be read-only.

    Preprocessing can hand back the caller's own array, a read-only memmap among
    them; torch warns about any read-only array it does not copy.
    """
    if not isinstance(array, (np.ndarray, torch.Tensor)):
        raise TypeError(f"Expected an array or a tensor, got {type(array).__name__}.")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="The given NumPy array is not writable"
        )
        return torch.as_tensor(array, **kwargs)

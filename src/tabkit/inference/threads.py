"""Scope PyTorch CPU parallelism to a table operation and its nested estimators."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from numbers import Integral

import torch


_budget = ContextVar("tabkit_cpu_budget", default=None)


def _available_cpus():
    """CPUs available to this process, subject to an enclosing inference budget."""
    limit = _budget.get()
    if limit is not None:
        return limit
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _resolve_jobs(n_jobs, cpus):
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer or None")
    return int(min(cpus, n_jobs) if n_jobs > 0 else max(1, cpus + 1 + n_jobs))


def bounded_jobs(n_jobs):
    """Cap a library's n_jobs inside inference, leaving its standalone defaults intact."""
    budget = _budget.get()
    return n_jobs if budget is None or n_jobs is None else _resolve_jobs(n_jobs, budget)


def map_cpu_blocks(function, blocks, *, max_workers):
    """Scan independent CPU blocks in order, avoiding a pool for serial work."""
    workers = min(len(blocks), max_workers)
    if workers > 1:
        workers = min(workers, _available_cpus(), torch.get_num_threads())
    if workers <= 1:
        yield from map(function, blocks)
        return
    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(function, blocks)


@contextmanager
def prediction_threads(n_jobs):
    """Honor a requested budget without overriding the caller's setting on exit."""
    if n_jobs is None:
        yield
        return
    limit = _resolve_jobs(n_jobs, _available_cpus())
    previous = torch.get_num_threads()
    token = _budget.set(limit)
    try:
        if previous != limit:
            torch.set_num_threads(limit)
        yield
    finally:
        _budget.reset(token)
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


def estimator_threads(attribute):
    """Apply a low-level estimator's explicit thread option within the table budget."""

    def decorate(method):
        @wraps(method)
        def call(self, *args, **kwargs):
            requested = getattr(self, attribute)
            if requested is None:
                return method(self, *args, **kwargs)
            if attribute == "n_threads" and (
                isinstance(requested, bool)
                or not isinstance(requested, Integral)
                or requested < 1
            ):
                raise ValueError("n_threads must be a positive integer or None")
            with prediction_threads(requested):
                return method(self, *args, **kwargs)

        return call

    return decorate

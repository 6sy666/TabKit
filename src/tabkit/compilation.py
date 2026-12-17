"""Opt-in compilation of tensor regions, independent of checkpoints and fitted tables."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from functools import lru_cache, wraps
from inspect import signature
from typing import Literal

import torch


@dataclass(frozen=True, kw_only=True)
class CompileConfig:
    """Shared torch.compile policy. Omit compile_config to run eagerly."""

    backend: str = "inductor"
    dynamic: bool | Literal["rows"] = True
    fullgraph: bool = False
    fail_on_recompile: bool = False

    def __post_init__(self):
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError("compile backend must be a nonempty name")
        if type(self.dynamic) is not bool and self.dynamic != "rows":
            raise ValueError("dynamic must be a boolean or 'rows'")
        for key in ("fullgraph", "fail_on_recompile"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")

    @classmethod
    def from_options(cls, options):
        if isinstance(options, cls):
            return options
        if not isinstance(options, dict):
            raise TypeError("compile_config must be a CompileConfig or dictionary")
        return cls(**options)


@dataclass
class _Execution:
    config: CompileConfig
    family: str | None
    calls: dict[str, int] = field(default_factory=dict)


_active = ContextVar("table_compile_execution", default=None)
_request = ContextVar("table_compile_request", default=None)
_warming = ContextVar("table_compile_warmup", default=False)


@contextmanager
def warmup_mode():
    token = _warming.set(True)
    try:
        yield
    finally:
        _warming.reset(token)


def is_warmup():
    return _warming.get()


@contextmanager
def compile_request():
    """Keep one summary per request while each traced batch retains its own counts."""
    summary = {}
    token = _request.set(summary)
    try:
        yield summary
    finally:
        _request.reset(token)


@contextmanager
def compile_execution(options, *, phase, family=None):
    """Compile only registered query regions. Never capture pandas or cache transfers."""
    if options is None:
        yield None
        return
    config = CompileConfig.from_options(options)
    execution = _Execution(config, family)
    token = _active.set(execution)
    try:
        guard = config.fail_on_recompile and phase != "warmup"
        report = {"phase": phase, **asdict(config), "calls": execution.calls}
        with torch.compiler.set_stance("fail_on_recompile") if guard else nullcontext():
            yield report
        if not execution.calls:
            raise RuntimeError(
                "No compilable tensor region ran on this prediction path"
            )
        summary = _request.get()
        if summary is not None:
            if not summary:
                summary.update(report, calls={})
            calls = summary["calls"]
            for name, count in execution.calls.items():
                calls[name] = calls.get(name, 0) + count
    finally:
        _active.reset(token)


@lru_cache(maxsize=128)
def _compiled(fn, backend, dynamic, fullgraph, scope):
    # The function is unbound. No table, GPU tensors or module instances are cache keys.
    # Recent PyTorch can isolate Dynamo guards for different models and attention
    # sites sharing one implementation. Keep varying row counts in the same scope.
    options = {}
    if "isolate_recompiles" in signature(torch.compile).parameters:
        options["isolate_recompiles"] = True
    return torch.compile(
        fn,
        backend=backend,
        dynamic=None if dynamic == "rows" else dynamic,
        fullgraph=fullgraph,
        **options,
    )


def _dynamic_input(value, axis, *, mask=False):
    """Hint variable lengths on a zero-copy view, leaving the caller's tensor unmarked."""
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        # Packed K/V are named tuples of payload and scales. Preserve the codec
        # and mark views, never the tensors retained by a fitted table.
        fields = tuple(_dynamic_input(item, axis, mask=mask) for item in value)
        return type(value)(*fields)
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        return value
    axes = (-2, -1) if mask else (axis,)
    dims = [
        d % value.ndim
        for d in axes
        if -value.ndim <= d < value.ndim and value.size(d) > 1
    ]
    if not dims:
        return value
    view = value.view_as(value)
    torch._dynamo.maybe_mark_dynamic(view, dims)
    return view


def compile_region(fn=None, *, mark_dynamic=False, row_dim=-2):
    """Register a query region. row_dim is an axis or the keyword supplying the axis."""
    if fn is None:
        return lambda f: compile_region(f, mark_dynamic=mark_dynamic, row_dim=row_dim)
    name = f"{fn.__module__}.{fn.__qualname__}"

    @wraps(fn)
    def run(*args, enable_torch_compile=False, **kwargs):
        if torch.compiler.is_compiling():
            return fn(*args, **kwargs)
        execution = _active.get()
        if execution is not None:
            config = execution.config
            execution.calls[name] = execution.calls.get(name, 0) + 1
        elif enable_torch_compile:
            # Explicit low-level TabPFN calls retain their independent leading axes.
            config = CompileConfig()
            if mark_dynamic:
                for value in (*args, *kwargs.values()):
                    if isinstance(value, torch.Tensor):
                        torch._dynamo.mark_dynamic(value, list(range(value.ndim - 1)))
        else:
            return fn(*args, **kwargs)
        if config.dynamic == "rows":
            axis = kwargs[row_dim] if isinstance(row_dim, str) else row_dim
            args = tuple(_dynamic_input(value, axis) for value in args)
            kwargs = {
                key: _dynamic_input(
                    value, axis, mask=key in ("mask", "attention_mask")
                )
                for key, value in kwargs.items()
            }
        family = execution.family if execution is not None else None
        site = kwargs.get("site")
        if args and isinstance(args[0], torch.nn.Module):
            site = getattr(args[0], "site", None)
        scope = (family, site, torch.is_inference_mode_enabled())
        return _compiled(fn, config.backend, config.dynamic, config.fullgraph, scope)(
            *args, **kwargs
        )

    return run

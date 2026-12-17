"""Resolve public package attributes on first use (PEP 562)."""

from importlib import import_module


def lazy_exports(namespace, targets):
    """Expose name -> relative module entries and cache successful imports."""
    package = namespace["__name__"]

    def resolve(name):
        if name not in targets:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(targets[name], package), name)
        namespace[name] = value
        return value

    def names():
        return sorted(namespace.keys() | targets.keys())

    return list(targets), resolve, names

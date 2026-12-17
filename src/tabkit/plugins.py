"""Discover installed extensions without importing them or fetching remote code."""

from contextlib import contextmanager
from importlib.metadata import entry_points
from threading import RLock

_GROUP = "tabkit.plugins.v1"
_loaded = set()
_lock = RLock()


def list_plugins():
    """List installed entry points. Loading an extension is always explicit."""
    return sorted({ep.name for ep in entry_points(group=_GROUP)})


@contextmanager
def _registration():
    """Keep the model catalog and its matching profile intact on failed registration."""
    from . import auto, catalog
    from .inference import profiles
    from .models import registry

    with _lock:
        tables = (
            catalog._MODELS,
            catalog._NAMES,
            registry.EXTRA_NATIVE,
            auto._families,
            profiles._RECIPES,
            _loaded,
        )
        before = [table.copy() for table in tables]
        try:
            yield
        except Exception:
            for table, original in zip(tables, before, strict=True):
                table.clear()
                table.update(original)
            raise


def load_plugin(name):
    """Run an installed registration function once. Only load trusted packages."""
    with _lock:
        if name in _loaded:
            return
        matches = [ep for ep in entry_points(group=_GROUP) if ep.name == name]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one installed plugin {name!r}, found {len(matches)}"
            )
        with _registration():
            # A plugin may load a second plugin that refers back to this one.
            _loaded.add(name)
            register = matches[0].load()
            register()


def register_variant(
    name,
    *,
    base,
    aliases=(),
    estimator=None,
    inference=None,
    checkpoint=None,
    config_defaults=None,
    **profile,
):
    """Add a new name for an existing native family and inherit its execution defaults."""
    from .auto import native_family, register_family_variant
    from .catalog import model_class, register_model
    from .inference.presets import InferencePreset
    from .inference.profiles import register_inference_profile

    family = native_family(base)
    if family is None or not family.catalog_name or family.inference is None:
        raise ValueError(
            "Base must be a registered native estimator with an inference preset"
        )
    defaults = {**family.config_defaults, **(config_defaults or {})}
    preset = InferencePreset.for_registration(
        family.inference, inference=inference, checkpoint=checkpoint,
    )
    with _registration():
        register_model(name, estimator or model_class(family.catalog_name))
        register_family_variant(
            family.config.model_type,
            name,
            aliases=aliases,
            inference=preset,
            **defaults,
        )
        register_inference_profile(name, base=family.catalog_name, **profile)

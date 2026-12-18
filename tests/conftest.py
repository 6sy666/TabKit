import pytest

from tabkit import catalog
from tabkit.estimator import TabEstimator


@pytest.fixture
def isolated_catalog(monkeypatch):
    from tabkit import auto
    from tabkit.inference import profiles
    from tabkit.models import registry

    for module, key in (
        (catalog, "_MODELS"), (catalog, "_NAMES"), (registry, "EXTRA_NATIVE"),
        (auto, "_families"), (profiles, "_RECIPES"),
    ):
        monkeypatch.setattr(module, key, getattr(module, key).copy())


@pytest.fixture
def test_estimator_name(isolated_catalog):
    """Exercise the shared estimator API without downloading pretrained weights."""
    from sklearn.dummy import DummyClassifier, DummyRegressor

    class TestEstimator(TabEstimator):
        def _make_backend(self, schema):
            cls = DummyClassifier if self.task == "classification" else DummyRegressor
            return cls(**self.options)

    catalog.register_model("test-estimator", TestEstimator)
    return "test-estimator"


@pytest.fixture
def block_model_sdks(monkeypatch):
    """Fail if native inference tries to import an optional model SDK."""
    import sys

    def block(*roots):
        class BlockedSDK:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.partition(".")[0] in roots:
                    raise AssertionError(f"Native prediction imported {fullname}")

        for name in list(sys.modules):
            if name.partition(".")[0] in roots:
                monkeypatch.delitem(sys.modules, name)
        monkeypatch.setattr(sys, "meta_path", [BlockedSDK(), *sys.meta_path])

    return block


@pytest.fixture(params=["TabPFNv2", "RealTabPFN-2.5", "TabPFN-2.6"])
def tabpfn_classifier_checkpoint(request, tmp_path):
    """One small local checkpoint per architecture, loaded through the real APIs."""
    from dataclasses import asdict

    import torch
    import tabkit as tk
    from tabkit.auto import native_family

    name = request.param
    family = native_family(name)
    config = family.config(emsize=48, nhead=3, nlayers=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        head = family.classification(config)
    path = tk.inference_preset(name).checkpoint("classification", tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture_name": config.model_type,
            "config": asdict(head.architecture),
            "state_dict": head.network.state_dict(),
        },
        path,
    )
    return name, path


@pytest.fixture
def tiny_weights(tmp_path, monkeypatch):
    """Use the real table loaders with deterministic Kumo and TabFM heads on CPU."""
    import torch

    from tiny_models import small_kumo_architecture, small_tabfm_architecture
    from tabkit import inference_preset
    from tabkit.auto import native_family

    weights = tmp_path / "weights"
    weights.mkdir()
    sizes = {
        "Kumo-Small": small_kumo_architecture(),
        "TabFM": small_tabfm_architecture(num_icl_layers=1),
    }
    checkpoints = {}

    def load(cls, path, **options):
        expected, size = checkpoints[cls]
        assert path == expected
        config = cls.config_class(task=cls.task, **size, **options)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(12)
            head = cls(config).eval()
            # Nonzero projections let permutations and feature changes affect predictions.
            for param in head.parameters():
                if param.ndim == 2 and not torch.count_nonzero(param):
                    param.normal_(std=0.1)
            return head

    for name, size in sizes.items():
        family = native_family(name)
        for head in (family.classification, family.regression):
            path = inference_preset(name).checkpoint(head.task, weights)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            checkpoints[head] = path, size
            monkeypatch.setattr(head, "from_native_checkpoint", classmethod(load))
    return weights


@pytest.fixture
def tiny_classifier(tiny_weights):
    """An unfitted classifier for extensions that operate on a public estimator."""
    from tabkit import AutoModel

    return AutoModel.from_name(
        "Kumo-Small", task="classification", weights=tiny_weights, device="cpu", num_estimators=1
    )


@pytest.fixture(scope="session")
def arena_runner():
    pytest.importorskip("tabarena")
    pytest.importorskip("autogluon.tabular")
    from benchmarks.tabarena import main

    return main


@pytest.fixture(scope="module")
def arena_model(arena_runner):
    """Build a TabArena experiment from the runner's actual argument defaults."""
    from benchmarks.tabarena.models import benchmark_model

    parser = arena_runner.argument_parser()

    def build(name, **overrides):
        args = parser.parse_args([])
        args.model = name
        vars(args).update(overrides)
        return benchmark_model(args)

    return build

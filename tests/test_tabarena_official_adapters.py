"""Check official adapter discovery against the installed TabArena bundle."""

import json
import sys
from importlib.metadata import version

import pytest

pytestmark = pytest.mark.tabarena_cpu


def test_official_adapter_query_matches_experiment_construction(
    arena_runner, monkeypatch, capsys
):
    from tabkit.integrations._tabarena_api import TabArenaV0pt1ExperimentBundle

    names = ["TabPFNv2", "RealTabPFN-2.5", "TabPFN-2.6"]

    def no_context(*args, **kwargs):
        pytest.fail("The query should not initialize a TabArena context")

    monkeypatch.setattr(arena_runner, "TabArenaContext", no_context)
    arena_runner.main(["--list-official-adapters", *names, "tabpfn_v2_6"])
    report = json.loads(capsys.readouterr().out)
    assert report["tabarena_version"] == version("tabarena")
    assert [row["model"] for row in report["models"]] == names

    for row in report["models"]:
        assert row["backend"] == "official"
        bundle = TabArenaV0pt1ExperimentBundle(models=[(row["model"], 0)], verbosity=0)
        try:
            experiment, = bundle.build_experiments(num_gpus=1)
        except (ImportError, KeyError, ValueError):
            assert not row["available"]
            assert row["reason"]
        else:
            assert row["available"]
            adapter = experiment.method_kwargs["model_cls"]
            assert row["adapter"] == f"{adapter.__module__}.{adapter.__qualname__}"


@pytest.mark.parametrize(
    "args, message",
    [
        (["--backend", "official"], "the following arguments are required: --cache-root, --output"),
        (
            ["--list-official-adapters", "TabPFNv2", "--model", "TabPFN-2.6"],
            "Pass model names after --list-official-adapters or with --model",
        ),
    ],
)
def test_invalid_runner_arguments(arena_runner, capsys, args, message):
    with pytest.raises(SystemExit) as error:
        arena_runner.main(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_official_adapter_query_accepts_model_flag(arena_runner, capsys):
    arena_runner.main(["--list-official-adapters", "--model", "TabPFNv2"])
    report = json.loads(capsys.readouterr().out)
    assert [row["model"] for row in report["models"]] == ["TabPFNv2"]


def test_official_adapter_query_reports_version_of_loaded_source(
    arena_runner, tmp_path, monkeypatch
):
    source = tmp_path / "src" / "tabarena" / "__init__.py"
    source.parent.mkdir(parents=True)
    source.touch()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "tabarena"\nversion = "1.2.3"\n'
    )
    monkeypatch.setattr(sys.modules["tabarena"], "__file__", str(source))

    report = arena_runner.official_adapter_report([])
    assert report["tabarena_version"] == "1.2.3"
    assert report["tabarena_git_commit"] is None


def test_tabdpt_adapter_query_matches_official_batch_configuration(arena_runner, monkeypatch):
    from tabarena.models.tabdpt import model

    adapter = getattr(model, "TabDPTModel", None)
    if adapter is None:
        pytest.skip("The loaded TabArena lacks the TabDPT v1.1 adapter")
    monkeypatch.setattr(adapter, "_constructor_defaults", adapter._constructor_defaults.copy())
    row, = arena_runner.official_adapter_report(["TabDPT"])["models"]
    assert row["available"]
    assert row["adapter"] == f"{adapter.__module__}.{adapter.__qualname__}"
    from benchmarks.tabarena.models import official_benchmark_model

    config = official_benchmark_model("TabDPT", tabdpt_batch_size=64)
    assert config.manual_configs == [{"inf_batch_size": 64}]


def test_tabdpt_adapter_query_reports_missing_release(arena_runner, monkeypatch):
    from tabarena.models.tabdpt import model

    monkeypatch.delattr(model, "TabDPTv13Model", raising=False)
    row, = arena_runner.official_adapter_report(["TabDPT-1.3"])["models"]
    assert not row["available"]
    assert "TabDPTv13Model" in row["reason"]


@pytest.mark.parametrize(
    "selection, expected_types",
    [
        (["--subset", "quickstart"], {"random", "grouped"}),
        (["--subset", "lite", "--filter", "temporal"], {"temporal"}),
    ],
)
def test_beyondarena_listing_is_metadata_only(arena_runner, monkeypatch, capsys, selection, expected_types):
    import csv

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Listing a suite must not build model experiments or fetch data")

    monkeypatch.setattr(arena_runner, "benchmark_model", unexpected_fit)
    monkeypatch.setattr(arena_runner.BeyondArenaContext, "run_job", unexpected_fit)
    arena_runner.main(["--arena", "beyondarena", "--list-datasets", *selection])
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert {row["task_type"] for row in rows} == expected_types
    assert all(row["splits"] == "1" and row["dataset_name"] for row in rows)


def test_beyondarena_uses_resolved_bagging_counts(arena_runner):
    from benchmarks.tabarena.suites import check_validation

    ctx = arena_runner.BeyondArenaContext(backend="native")
    key = ctx.validation_protocol.key()
    record = dict(
        key=key, num_bag_folds_fitted=5, num_bag_sets_fitted=5,
        num_bag_folds_resolved=5, num_bag_sets_resolved=5, bag_params={"refit_folds": True},
    )
    check_validation(record, expected_key=key)
    with pytest.raises(ValueError, match="bag/refit"):
        check_validation(record)  # TabArena v0.1 still requires 8 x 1.
    with pytest.raises(ValueError, match="bag/refit"):
        check_validation({**record, "num_bag_sets_fitted": 1}, expected_key=key)

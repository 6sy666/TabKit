import json

import pandas as pd
import pytest

from benchmarks.tabarena.compare import compare


@pytest.mark.tabarena_cpu
@pytest.mark.parametrize("protocol", ["no-cv", "8-fold-bag-refit"])
def test_pair_scores_on_matching_splits_and_protocol(tmp_path, protocol):
    native, reference = tmp_path / "native", tmp_path / "reference"
    run = {"benchmark": "tabarena", "evaluation_protocol": protocol}
    row = {
        "dataset": "iris", "repeat": 0, "fold": 0, "metric": "rmse", "n_train": 3,
        "n_test": 2, "fit_s_1k": 3.0, "infer_s_1k": 1.0,
    }
    if protocol != "no-cv":
        row["metric_error_val"] = 0.4
    for directory, error in ((native, 0.25), (reference, 0.125)):
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(run))
        pd.DataFrame([dict(row, metric_error=error)]).to_csv(directory / "scores.csv", index=False)

    paired = compare(native, reference)
    assert paired.loc[0, "evaluation_protocol"] == protocol
    assert paired.loc[0, "error_delta"] == 0.125
    assert paired.loc[0, "infer_s_1k_native"] == 1.0
    assert ("metric_error_val_reference" in paired) == (protocol != "no-cv")

    pd.DataFrame([dict(row, metric_error=0.2, fold=1)]).to_csv(reference / "scores.csv", index=False)
    with pytest.raises(ValueError, match="same nonempty set"):
        compare(native, reference)
    (reference / "run.json").write_text(json.dumps(dict(run, evaluation_protocol="other")))
    with pytest.raises(ValueError, match="same evaluation protocol"):
        compare(native, reference)


@pytest.mark.tabarena_cpu
def test_lite_records_official_timers_and_resumes_without_rescoring(arena_runner, tmp_path, monkeypatch, capsys):
    """A real Lite task has integer row counts and a fractional leaderboard denominator."""
    import numpy as np
    import yaml

    from benchmarks.tabarena import evaluate

    dataset = "blood-transfusion-service-center"
    error = np.float32(0.123456789)

    def run_job(self, job, *, expname, **kwargs):
        split = expname / "data/method/123/0_0"
        assert not split.exists(), "a completed split was executed again"
        split.mkdir(parents=True)
        result = {
            "task_metadata": {"name": dataset, "repeat": 0, "fold": 0},
            "metric": "roc_auc", "metric_error": error, "metric_error_val": 0.2,
            "time_train_s": 1.25, "time_infer_s": 0.25,
            "method_metadata": {"info": {}, "fit_kwargs_extra": {"num_cpus": 2}},
            "simulation_artifacts": {"y_val": range(498), "y_test": range(250)},
            "validation_protocol": {
                "num_bag_folds_fitted": 8, "num_bag_sets_fitted": 1, "bag_params": {"refit_folds": True},
            },
        }
        pd.to_pickle(result, split / "results.pkl", compression="gzip")
        return [result]

    monkeypatch.setattr(arena_runner.TabArenaContext, "run_job", run_job)
    out = tmp_path / "scores"
    cache = str(tmp_path / "cache")
    args = ["--datasets", dataset, "--cache-root", cache, "--output", str(out)]
    arena_runner.main(args)
    run = json.loads((out / "run.json").read_text())
    experiment, = yaml.safe_load((out / "experiments.yaml").read_text())["methods"]
    protocol = experiment["validation_protocol"]
    assert (protocol["num_bag_folds"], protocol["num_bag_sets"]) == (8, 1)
    row = pd.read_csv(out / "scores.csv", float_precision="round_trip").iloc[0]
    assert row.benchmark == run["benchmark"] == "tabarena"
    assert row.evaluation_protocol == "8-fold-bag-refit"
    assert row.n_test == 250 and row.metric_error == float(error)
    assert row.fit_s_1k == pytest.approx(1250 / (748 * 2 / 3))
    assert row.infer_s_1k == pytest.approx(250 / (748 / 3))
    arena_runner.main([*args, "--resume"])
    with pytest.raises(ValueError, match="Cannot resume"):
        arena_runner.main([*args, "--resume", "--num-estimators", "1"])
    evaluate.main([str(out), "--cache-root", cache])
    assert "1/51" in capsys.readouterr().out
    assert not (out / "leaderboard.csv").exists()

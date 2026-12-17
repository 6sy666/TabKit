"""Prior registration, matched budgets and original model development."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import tabkit as tk
from examples import pretrain
from examples.similarity import SimilarityModel, register

RECIPES = Path(pretrain.__file__).parent / "recipes"


def test_registered_prior_roundtrip(monkeypatch, tmp_path):
    from tabkit.prior import auto

    monkeypatch.setattr(auto, "_PRIORS", auto._PRIORS.copy())

    @dataclass(kw_only=True)
    class Custom(tk.GaussianPrior):
        num_rows: int = 12

    tk.register_prior("custom", Custom)
    assert {"custom", "gaussian", "kumo", "tabiclv2"} <= set(tk.list_priors())
    config = tk.PriorConfig("custom", {"num_columns": (2, 4), "seed": 7})
    config.save_pretrained(tmp_path)
    assert tk.PriorConfig.from_pretrained(tmp_path) == config
    first = next(iter(tk.AutoPrior.from_config(config)))
    second = next(iter(tk.AutoPrior.from_pretrained(tmp_path)))
    assert first.x.size(0) == 12
    torch.testing.assert_close(first.x, second.x)
    with pytest.raises(ValueError, match="already registered"):
        tk.register_prior("custom", Custom)
    with pytest.raises(ValueError, match="Unknown prior"):
        tk.AutoPrior.from_name("unregistered")
    with pytest.raises(TypeError, match="OnlinePrior"):
        tk.register_prior("bad", object)


@pytest.mark.parametrize("name", ["gaussian", "tabiclv2", "kumo"])
def test_recipe_budget_and_roundtrip(name, tmp_path):
    recipe = tk.PretrainingRecipe.load(RECIPES / f"{name}.json")
    assert recipe.training.max_steps == 300 and recipe.tables_per_step == 8
    assert recipe.for_world_size(2).tables_per_step == 8
    with pytest.raises(ValueError, match="evenly"):
        recipe.for_world_size(3)
    recipe.save(tmp_path / "recipe.json")
    assert tk.PretrainingRecipe.load(tmp_path / "recipe.json") == recipe
    prior = tk.AutoPrior.from_config(recipe.prior)
    assert prior.num_rows == 64 and prior.num_columns == 8 and prior.seed == 43
    args = ["--recipe", str(RECIPES / f"{name}.json"), "--task", "regression"]
    settings = [
        pretrain.resolve_recipe(pretrain.parse_args([*args, "--model", model]))
        for model in ("kumo", "tabpfn", "tabicl")
    ]
    assert settings[0].prior == settings[1].prior == settings[2].prior
    assert tk.AutoPrior.from_config(settings[0].prior).task == "regression"


def test_recipe_held_out_seed_and_cli_overrides():
    args = pretrain.parse_args(
        [
            "--model",
            "kumo",
            "--steps",
            "10",
            "--seed",
            "12",
            "--gradient-accumulation-steps",
            "2",
            "--optim",
            "muon_adamw",
        ]
    )
    recipe = pretrain.resolve_recipe(args)
    assert recipe.tables_per_step == 16
    assert recipe.training.learning_rate == 3e-4
    assert recipe.training.eval_steps == 2 and recipe.training.warmup_ratio == 0.02
    source, validation = recipe.datasets()
    assert source.seed == 13 and not torch.equal(next(iter(source)).x, validation[0].x)
    torch.testing.assert_close(validation[0].x, recipe.datasets()[1][0].x)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_external_registration_pretrain_finetune_and_reload(task, tmp_path, isolated_catalog):
    register(cell_dim=4)
    model = tk.AutoModel.from_name("Similarity", interface="native", task=task)
    assert isinstance(model, SimilarityModel)
    before = model.encoder[0].weight.detach().clone()
    stream = tk.GaussianPrior(task=task, seed=43)
    tk.Trainer(model, tk.TrainingArguments(max_steps=2), train_dataset=stream).train()
    assert not torch.equal(before, model.encoder[0].weight)
    model.save_pretrained(tmp_path)
    copy = tk.AutoModel.from_pretrained(tmp_path)
    assert copy.config.cell_dim == 4
    torch.testing.assert_close(model.state_dict(), copy.state_dict(), rtol=0, atol=0)
    episode = next(iter(stream))
    x = episode.x.numpy()
    events = []

    class Record(tk.TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            events.append(state.global_step)

    history = copy.finetune(
        x[:48],
        episode.y_context.numpy(),
        max_rows=20,
        validation_data=(x[48:], episode.y_query.numpy()),
        training_args=tk.TrainingArguments(
            gradient_accumulation_steps=2, load_best_model_at_end=True
        ),
        callbacks=[Record()],
    )
    assert events == [history.steps] and np.isfinite(history.validation).all()


def test_external_recipe_run_and_resume_preserves_forest_history(tmp_path, isolated_catalog):
    register(cell_dim=4)
    first = tmp_path / "first"
    resumed = tmp_path / "resumed"
    history = pretrain.main(
        [
            "--model",
            "Similarity",
            "--task",
            "regression",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--no-trackio",
            "--save-steps",
            "1",
            "--output",
            str(first),
        ]
    )
    assert (
        pretrain.main(
            [
                "--resume-from-checkpoint",
                str(first / "checkpoint-1"),
                "--no-trackio",
                "--output",
                str(resumed),
            ]
        )
        == history
    )
    scores = pd.read_csv(first / "evaluation.csv")
    assert scores.step.tolist() == [0, 1, 2]
    pd.testing.assert_frame_equal(scores, pd.read_csv(resumed / "evaluation.csv"))
    assert tk.AutoPrior.from_pretrained(resumed).task == "regression"

"""Optimizer boundaries, replay and rank-local behavior of Trainer."""

import random
from dataclasses import replace
from itertools import islice

import numpy as np
import pytest
import torch
import torch.distributed as dist
from tiny_models import small_kumo_head
from torch import nn

import tabkit as tk


class LinearHead(nn.Module):
    task = "regression"
    supports_training = True

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[0.2]]))
        self.dtypes = []

    def invalidate_contexts(self):
        pass

    def batch_loss(self, batch):
        x = torch.cat([ep.x[-ep.query_rows :] for ep in batch.episodes])
        y = torch.cat([ep.y_query for ep in batch.episodes])
        output = (x @ self.weight).flatten()
        self.dtypes.append(output.dtype)
        return (output - y).square().mean()


def episodes():
    return list(
        islice(tk.GaussianPrior(task="regression", num_columns=1, num_rows=(8, 32), seed=7), 5)
    )


def fit_linear(args, **kwargs):
    model = LinearHead()
    trainer = tk.Trainer(model, args, train_dataset=episodes(), **kwargs)
    trainer.train()
    return trainer


def test_accumulation_uses_global_query_mean_and_flushes_tail():
    args = tk.TrainingArguments(epochs=2, optim="sgd", learning_rate=0.01, max_grad_norm=100)
    expected = fit_linear(replace(args, batch_size=4))
    trainer = fit_linear(replace(args, batch_size=2, gradient_accumulation_steps=2))
    assert len({ep.query_rows for ep in episodes()}) > 1
    assert trainer.state.global_step == trainer.lr_scheduler.last_epoch == 4
    assert trainer.state.tables == 10
    assert trainer.state.query_rows == 2 * sum(ep.query_rows for ep in episodes())
    torch.testing.assert_close(trainer.model.weight, expected.model.weight)
    assert trainer.state.train_loss == pytest.approx(expected.state.train_loss)


def test_amp_and_invalid_settings():
    trainer = fit_linear(tk.TrainingArguments(bf16=True))
    assert set(trainer.model.dtypes) == {torch.bfloat16}
    assert trainer.model.weight.dtype == torch.float32
    with pytest.raises(ValueError, match="CUDA"):
        fit_linear(tk.TrainingArguments(fp16=True))
    with pytest.raises(ValueError, match="bf16"):
        tk.TrainingArguments(bf16=True, fp16=True)
    for field in ("gradient_accumulation_steps", "logging_steps", "save_steps"):
        with pytest.raises(ValueError, match=field):
            tk.TrainingArguments(**{field: 0})


class Events(tk.TrainerCallback):
    def __init__(self):
        self.calls = []

    def on_train_begin(self, args, state, control, **kwargs):
        self.calls.append(("begin", state.global_step))

    def on_step_end(self, args, state, control, **kwargs):
        self.calls.append(("step", state.global_step))
        control.should_evaluate = True
        control.should_save = state.global_step == 2

    def on_evaluate(self, args, state, control, *, metrics, model, **kwargs):
        assert not model.training and not torch.is_grad_enabled()
        self.calls.append(("evaluate", state.global_step))
        metrics["extra"] = state.global_step

    def on_log(self, args, state, control, *, metrics, **kwargs):
        assert metrics["extra"] == state.global_step
        self.calls.append(("log", state.global_step))

    def on_save(self, args, state, control, *, checkpoint, **kwargs):
        assert (checkpoint / "trainer.pt").is_file()
        self.calls.append(("save", state.global_step))

    def on_train_end(self, args, state, control, **kwargs):
        self.calls.append(("end", state.global_step))


def test_callback_order_early_stopping_best_weights_and_resumed_patience(tmp_path):
    events = Events()
    args = tk.TrainingArguments(
        max_steps=6, eval_steps=5, output_dir=tmp_path, load_best_model_at_end=True
    )
    scores = iter([0.0, 2.0, 1.0, 1.0])
    trainer = fit_linear(
        args,
        callbacks=[events, tk.EarlyStoppingCallback(2)],
        eval_fn=lambda _: next(scores),
        greater_is_better=True,
    )
    assert trainer.state.global_step == 3 and trainer.state.best_step == 1
    assert events.calls == [
        ("begin", 0),
        ("evaluate", 0),
        ("log", 0),
        ("step", 1),
        ("evaluate", 1),
        ("log", 1),
        ("step", 2),
        ("evaluate", 2),
        ("log", 2),
        ("save", 2),
        ("step", 3),
        ("evaluate", 3),
        ("log", 3),
        ("end", 3),
    ]
    resumed = tk.Trainer(
        LinearHead(),
        args,
        train_dataset=episodes(),
        eval_fn=lambda _: 1.0,
        greater_is_better=True,
        callbacks=[Events(), tk.EarlyStoppingCallback(2)],
    )
    history = resumed.train(resume_from_checkpoint=tmp_path / "checkpoint-2")
    assert history.steps == 3 and history.validation_steps == (0, 1, 2, 3)
    assert history.best_step == 1
    torch.testing.assert_close(resumed.model.weight, trainer.model.weight, rtol=0, atol=0)


@pytest.mark.parametrize("checkpoint_step", [1, 3])
def test_resume_replays_epoch_factory_and_rng_including_last_batch(tmp_path, checkpoint_step):
    class RandomLoss(tk.Trainer):
        def compute_loss(self, batch):
            noise = random.random() + np.random.rand() + torch.rand(())
            return super().compute_loss(batch) * noise

    def data(epoch):
        tasks = episodes()
        random.shuffle(tasks)
        return tasks

    args = tk.TrainingArguments(
        epochs=2,
        gradient_accumulation_steps=2,
        save_steps=3,
        learning_rate=0.002,
        output_dir=tmp_path,
    )
    args = replace(args, save_steps=checkpoint_step)
    original = RandomLoss(LinearHead(), args, train_dataset=data, eval_dataset=episodes())
    expected = original.train()
    resumed = RandomLoss(
        LinearHead(), replace(args, save_steps=None), train_dataset=data, eval_dataset=episodes()
    )
    history = resumed.train(resume_from_checkpoint=tmp_path / f"checkpoint-{checkpoint_step}")
    assert history == expected
    torch.testing.assert_close(resumed.model.weight, original.model.weight, rtol=0, atol=0)


def test_resume_requires_same_validation_recipe(tmp_path):
    args = tk.TrainingArguments(max_steps=2, output_dir=tmp_path, save_steps=1)
    recipe = tk.AutoModel.from_name("Kumo-Small", task="regression", num_estimators=2).recipe

    def trainer(policy):
        return tk.Trainer(
            small_kumo_head("regression"), args, train_dataset=episodes(), inference_recipe=policy
        )

    expected = trainer(recipe).train()
    checkpoint = tmp_path / "checkpoint-1"
    assert trainer(recipe).train(checkpoint) == expected
    with pytest.raises(ValueError, match="inference_recipe"):
        trainer(recipe.replace(num_estimators=3)).train(checkpoint)
    other = trainer(recipe)
    other.model.config = replace(other.model.config, num_icl_heads=4)
    with pytest.raises(ValueError, match="architecture"):
        other.train(checkpoint)


def test_resume_online_muon_schedule(tmp_path):
    args = tk.TrainingArguments(
        max_steps=4,
        optim="muon_adamw",
        learning_rate=0.001,
        gradient_accumulation_steps=2,
        save_steps=2,
        lr_scheduler_type="cosine",
        warmup_steps=1,
        output_dir=tmp_path,
    )
    dataset = tk.GaussianPrior(seed=9)
    trainer = tk.Trainer(small_kumo_head(), args, train_dataset=dataset)
    expected = trainer.train()
    resumed = tk.Trainer(small_kumo_head(), replace(args, save_steps=None), train_dataset=dataset)
    assert resumed.train(tmp_path / "checkpoint-2") == expected
    torch.testing.assert_close(resumed.model.state_dict(), trainer.model.state_dict(), rtol=0, atol=0)
    assert resumed.lr_scheduler.state_dict() == trainer.lr_scheduler.state_dict()
    assert isinstance(resumed.optimizer, tk.MuonAdamW)
    original, restored = trainer.optimizer.state_dict(), resumed.optimizer.state_dict()
    assert set(restored) == {"state", "param_groups"}
    assert any("momentum_buffer" in state for state in restored["state"].values())
    assert any("exp_avg_sq" in state for state in restored["state"].values())
    assert original["param_groups"] == restored["param_groups"]
    torch.testing.assert_close(original["state"], restored["state"], rtol=0, atol=0)

    changed = tk.Trainer(small_kumo_head(), replace(args, batch_size=2), train_dataset=dataset)
    with pytest.raises(ValueError, match="batch_size"):
        changed.train(tmp_path / "checkpoint-2")


def _distributed_worker(rank, directory, args):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(directory / "init").as_uri(), rank=rank, world_size=2
    )
    try:
        logs = []
        trainer = fit_linear(
            args, log_fn=lambda metrics, step: logs.append(step), eval_dataset=episodes()
        )
        assert logs == ([0, 1, 2] if rank == 0 else [])
        assert trainer.state.tables == 5
        torch.save(trainer.model.weight.detach(), directory / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_distributed_uneven_tail_matches_single_process(tmp_path):
    args = tk.TrainingArguments(
        gradient_accumulation_steps=2, optim="sgd", learning_rate=0.01, max_grad_norm=100
    )
    expected = fit_linear(replace(args, batch_size=2)).model.weight
    torch.multiprocessing.spawn(_distributed_worker, args=(tmp_path, args), nprocs=2)
    for rank in range(2):
        torch.testing.assert_close(
            torch.load(tmp_path / f"rank-{rank}.pt", weights_only=True), expected
        )


def test_collator_and_training_forward_are_scoped_to_updates(tmp_path):
    stream = list(islice(tk.GaussianPrior(num_rows=12, raw=True), 3))
    args = tk.TrainingArguments(batch_size=2, output_dir=tmp_path)
    processor = tk.TabProcessor(clip=0.5)
    reference = tk.Trainer(
        small_kumo_head(), args, train_dataset=stream, processing_class=processor
    )
    reference.train()
    collate = tk.TabDataCollator(processing_class=processor)
    sizes = []

    def unpack(records):
        sizes.append(len(records))
        return collate(r["task"] for r in records)

    records = [{"task": t} for t in stream]
    trainer = tk.Trainer(
        small_kumo_head(),
        replace(args, gradient_checkpointing=True, torch_compile=True, torch_compile_backend="eager"),
        train_dataset=records, processing_class=processor, data_collator=unpack,
    )
    trainer.train()
    assert sizes == [2, 1]
    torch.testing.assert_close(trainer.model.state_dict(), reference.model.state_dict())
    torch.testing.assert_close(trainer.predict(records).predictions, reference.predict(stream).predictions)
    assert sizes == [2, 1, 2, 1]
    trainer.save_model()
    loaded = tk.AutoModelForTabClassification.from_pretrained(tmp_path)
    torch.testing.assert_close(loaded.state_dict(), reference.model.state_dict())
    with pytest.raises(TypeError, match="data_collator"):
        tk.Trainer(loaded, data_collator=lambda items: items).predict(stream)

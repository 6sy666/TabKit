"""The same trainer accepts real tables, encoded batches and independent streams."""

from itertools import repeat

import numpy as np
import pytest
import torch
from tiny_models import small_kumo_architecture

import tabkit as tk


@pytest.fixture
def head():
    config = tk.KumoConfig(**small_kumo_architecture())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return tk.AutoModelForTabularClassification.from_config(config)


def tables():
    x = np.random.default_rng(7).normal(size=(12, 3))
    y = ["a", "b"] * 6
    return [tk.TabularTask(x[:8], y[:8], x[8:n], y_query=y[8:n]) for n in (9, 11, 12)]


def test_trainer_batches_finite_tasks_and_weights_loss_by_query_count(head):
    tasks = tables()
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(epochs=2, batch_size=2, eval_steps=3),
        train_dataset=tasks,
        eval_dataset=tasks,
    )
    head.eval()
    with torch.no_grad():
        expected = head.batch_loss(tk.TabularBatch.from_tasks(tasks)).item()
    assert trainer.evaluate() == pytest.approx(expected)
    result = trainer.train()
    assert result.steps == 4 and len(result.train_loss) == 2
    assert result.validation_steps == (0, 3, 4)
    assert result.best_step == result.validation_steps[np.argmin(result.validation)]
    assert not head.training and all(p.grad is None for p in head.parameters())


def test_trainer_respects_stream_budget_and_restores_initial_weights(head):
    task = tables()[0]
    seen = []
    before = {k: v.clone() for k, v in head.state_dict().items()}

    def stream():
        for i in range(10):
            seen.append(i)
            yield task

    scores = iter([1.0, 0.5, 0.0])
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=3, batch_size=2, eval_steps=2, load_best_model_at_end=True),
        train_dataset=stream(),
        eval_fn=lambda m: next(scores),
        greater_is_better=True,
    )
    result = trainer.train()
    assert seen == list(range(6))
    assert result.validation_steps == (0, 2, 3)
    assert result.best_step == result.best_epoch == 0
    torch.testing.assert_close(head.state_dict(), before, atol=0, rtol=0)


def test_trainer_custom_optimizer_and_batched_input(head):
    batch = tk.TabularBatch.from_tasks(tables())
    optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=2),
        train_dataset=repeat(batch),
        optimizer=optimizer,
    )
    assert trainer.train().steps == 2
    assert trainer.optimizer is optimizer
    with pytest.raises(ValueError, match="batch_size"):
        tk.Trainer(head, tk.TrainingArguments(batch_size=2), train_dataset=[batch]).train()


def test_trainer_rejects_bad_sources_and_settings(head):
    with pytest.raises(ValueError, match="max_steps"):
        tk.Trainer(head, train_dataset=tk.KumoPrior())
    with pytest.raises(ValueError, match="repeatable"):
        tk.Trainer(head, train_dataset=tables(), eval_dataset=iter(tables()))
    with pytest.raises(ValueError, match="Empty"):
        tk.Trainer(head, train_dataset=[]).train()
    with pytest.raises(ValueError, match="y_query"):
        tk.Trainer(head, train_dataset=[tk.TabularTask([[1], [2]], [0, 1], [[3]])]).train()
    with pytest.raises(ValueError, match="batch_size"):
        tk.TrainingArguments(batch_size=0)
    with pytest.raises(ValueError, match="num_classes"):
        tk.KumoPrior(task="regression", num_classes=3)


def test_training_log_merges_periodic_and_last_validation(head):
    records = {}

    def log(metrics, *, step):
        assert step not in records
        records[step] = metrics

    def extra(model, step):
        assert not model.training and not torch.is_grad_enabled()
        return {"extra": step}

    result = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=5, batch_size=2, eval_steps=2),
        train_dataset=repeat(tables()[0]),
        eval_dataset=tables(),
        log_fn=log,
        eval_metrics=extra,
    ).train()
    assert list(records) == list(range(6))
    assert result.validation_steps == (0, 2, 4, 5)
    assert [m["extra"] for m in records.values() if "extra" in m] == [0, 2, 4, 5]
    assert [m["eval/loss"] for m in records.values() if "eval/loss" in m] == list(result.validation)
    assert "train/loss" not in records[0]
    assert records[5]["train/tables"] == 10
    assert records[5]["train/seconds"] >= records[1]["train/seconds"] > 0
    assert records[1]["train/learning_rate"] == 1e-5
    assert records[1]["train/grad_norm"] >= 0


@pytest.mark.parametrize("optim", ["adamw", "muon_adamw"])
def test_finetune_logs_once_per_step(head, optim):
    records = []
    x = np.random.default_rng(17).normal(size=(24, 3))
    y = [0, 1] * 12
    result = head.finetune(
        x,
        y,
        epochs=2,
        validation_data=(x[:4], y[:4]),
        max_rows=14,
        optim=optim,
        log_fn=lambda data, step: records.append((step, data)),
    )
    assert [step for step, _ in records] == list(range(result.steps + 1))
    assert tuple(m["eval/score"] for _, m in records if "eval/score" in m) == result.validation


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_kumo_muon_adamw_partition_and_schedule(task):
    from examples.pretrain import gaussian_tasks, model_config

    factory = (
        tk.AutoModelForTabularClassification
        if task == "classification"
        else tk.AutoModelForTabularRegression
    )
    model = factory.from_config(model_config("kumo", task)[1])
    model.network.icl_block.norm.requires_grad_(False)
    projection = model.network.icl_block.layers[0].attn.qkv_lin.weight
    output = model.network.head[0].weight
    before = projection.detach().clone(), output.detach().clone()
    lrs = []

    def log(metrics, step):
        lrs.append(metrics["train/learning_rate"])
        assert all(
            g["lr"] == pytest.approx(trainer.optimizer.param_groups[0]["lr"])
            for opt in trainer.optimizers
            for g in opt.param_groups
        )

    args = tk.TrainingArguments(
        max_steps=4,
        optim="muon_adamw",
        learning_rate=0.001,
        max_grad_norm=10,
        lr_scheduler_type="cosine",
        warmup_ratio=0.25,
        lr_end_factor=0.2,
    )
    trainer = tk.Trainer(model, args, train_dataset=gaussian_tasks(task, 43), log_fn=log)
    assert trainer.train().steps == 4
    assert lrs == pytest.approx([0, 0.001, 0.0008, 0.0004])
    muon, adamw = trainer.optimizers
    assert isinstance(muon, torch.optim.Muon) and isinstance(adamw, torch.optim.AdamW)
    assert muon.param_groups[0]["adjust_lr_fn"] == "match_rms_adamw"
    groups = [*muon.param_groups, *adamw.param_groups]
    assert [g["weight_decay"] for g in groups] == [0.01, 0.01, 0.0]
    assert all(g["lr"] == pytest.approx(0.0002) for g in groups)
    updates, decay, no_decay = [set(g["params"]) for g in groups]
    assert updates | decay | no_decay == {p for p in model.parameters() if p.requires_grad}
    assert sum(len(g["params"]) for g in groups) == len(updates | decay | no_decay)
    assert projection in updates and output in decay
    assert all(p.ndim == 2 for p in updates)
    assert not torch.equal(projection, before[0]) and not torch.equal(output, before[1])
    assert all(p.grad is None for p in model.parameters())
    for name, p in model.named_parameters():
        if any(part in name for part in (".y_emb.", ".y_lin.", ".query_scaling.")):
            assert p in decay
        elif name.endswith((".num_freq", ".cat_freq", ".bias")):
            assert p in no_decay


@pytest.mark.parametrize("branch", ["head", "matrix"])
def test_muon_adamw_with_only_one_trainable_branch(head, branch):
    head.requires_grad_(False)
    if branch == "head":
        param = head.network.head[0].weight
        expected = torch.optim.AdamW
    else:
        param = head.network.icl_block.layers[0].attn.qkv_lin.weight
        expected = torch.optim.Muon
    param.requires_grad_(True)
    trainer = tk.Trainer(head, tk.TrainingArguments(optim="muon_adamw"), train_dataset=tables())
    trainer.train()
    assert len(trainer.optimizers) == 1 and isinstance(trainer.optimizer, expected)
    assert set(trainer.optimizer.state) == {param}


def test_muon_adamw_rejects_nonfinite_gradients_before_either_update(head):
    before = {k: v.detach().clone() for k, v in head.named_parameters()}
    head.network.head[0].weight.register_hook(lambda g: torch.full_like(g, float("nan")))
    trainer = tk.Trainer(head, tk.TrainingArguments(optim="muon_adamw"), train_dataset=tables())
    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train()
    assert all(not opt.state for opt in trainer.optimizers)
    for name, p in head.named_parameters():
        assert p.grad is None and torch.equal(before[name], p)


def test_optimizer_arguments(head):
    with pytest.raises(ValueError, match="optim"):
        tk.TrainingArguments(optim="unknown")
    with pytest.raises(ValueError, match="weight_decay"):
        tk.TrainingArguments(weight_decay=-1)
    with pytest.raises(ValueError, match="max_steps"):
        tk.TrainingArguments(lr_scheduler_type="cosine")
    with pytest.raises(ValueError, match="warmup_ratio"):
        tk.TrainingArguments(warmup_ratio=1)
    with pytest.raises(ValueError, match="lr_end_factor"):
        tk.TrainingArguments(lr_end_factor=1.1)
    with pytest.raises(ValueError, match="custom optimizer"):
        tk.Trainer(
            head,
            tk.TrainingArguments(optim="muon_adamw"),
            train_dataset=tables(),
            optimizer=torch.optim.SGD(head.parameters(), lr=0.1),
        )


def test_batched_muon_matches_individual_matrix_updates():
    model = torch.nn.ModuleList(
        [torch.nn.Linear(n, m, bias=False) for n, m in [(4, 8), (8, 4), (4, 8)]]
    )
    args = tk.TrainingArguments(optim="muon_adamw", learning_rate=3e-4)
    optimizer = tk.Trainer(model, args, train_dataset=[]).create_optimizer()
    copies = [p.detach().clone().requires_grad_() for p in model.parameters()]
    reference = torch.optim.Muon(
        copies,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        adjust_lr_fn="match_rms_adamw",
    )
    rng = torch.Generator().manual_seed(4)
    for step in range(3):
        for i, (param, other) in enumerate(zip(model.parameters(), copies, strict=True)):
            grad = None if i == step else torch.randn(param.shape, generator=rng)
            param.grad = grad
            other.grad = None if grad is None else grad.clone()
        optimizer.step()
        reference.step()
        for param, other in zip(model.parameters(), copies, strict=True):
            torch.testing.assert_close(param, other, atol=1e-5, rtol=0)

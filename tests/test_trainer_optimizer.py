"""Optimizer construction, scheduling and checkpoint behavior through Trainer."""

from copy import deepcopy
from io import BytesIO

import pytest
import torch
from torch import nn

import tabkit as tk
from examples.pretrain import gaussian_tasks, model_config


def make_trainer(**kwargs):
    head = tk.AutoModelForTabularClassification.from_config(model_config("kumo")[1])
    return tk.Trainer(head, train_dataset=gaussian_tasks("classification", 43), **kwargs)


@pytest.mark.parametrize("name", tk.list_optimizers())
def test_registered_optimizers_train_and_expose_one_optimizer(name):
    args = tk.TrainingArguments(optim=name, max_steps=2, learning_rate=0.001)
    trainer = make_trainer(args=args)
    assert trainer.optimizer is None and trainer.lr_scheduler is None
    trainer.create_optimizer_and_scheduler(args.max_steps)
    opt, scheduler = trainer.optimizer, trainer.lr_scheduler
    assert isinstance(opt, torch.optim.Optimizer)
    assert scheduler.optimizer is opt
    assert trainer.train().steps == 2
    assert trainer.optimizer is opt and trainer.lr_scheduler is scheduler
    assert scheduler.last_epoch == 2
    assert all(p.grad is None for p in trainer.model.parameters())
    if name == "adamw_torch_fused":
        assert all(group["fused"] for group in opt.param_groups)


def test_standard_decay_groups_exclude_bias_norm_and_frozen():
    model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.RMSNorm(8), nn.Linear(8, 1))
    model[3].requires_grad_(False)
    args = tk.TrainingArguments(weight_decay=0.125, adam_beta2=0.98, adam_epsilon=1e-6)
    trainer = tk.Trainer(model, args, train_dataset=[])
    optimizer = trainer.create_optimizer()
    decay, rest = optimizer.param_groups
    assert set(decay["params"]) == {model[0].weight}
    assert set(rest["params"]) == {model[0].bias, model[1].bias, model[1].weight, model[2].weight}
    assert decay["weight_decay"] == 0.125 and rest["weight_decay"] == 0.0
    assert decay["betas"] == (0.9, 0.98) and decay["eps"] == 1e-6


def test_register_factory_receives_model_and_custom_options(monkeypatch):
    from tabkit import trainer_optimizer

    monkeypatch.setattr(trainer_optimizer, "_OPTIMIZERS", trainer_optimizer._OPTIMIZERS.copy())
    calls = []

    def factory(model, **options):
        calls.append(model)
        return torch.optim.SGD(model.parameters(), **options)

    tk.register_optimizer("my_sgd", factory)
    with pytest.raises(ValueError, match="already registered"):
        tk.register_optimizer("my_sgd", factory)
    args = tk.TrainingArguments(
        optim="my_sgd",
        optim_args={"momentum": 0.8},
        max_steps=1,
        learning_rate=0.03,
    )
    trainer = make_trainer(args=args)
    assert not calls
    trainer.train()
    assert calls == [trainer.model]
    (group,) = trainer.optimizer.param_groups
    assert group["momentum"] == 0.8 and group["lr"] == 0.03
    assert group["weight_decay"] == args.weight_decay


def test_optimizer_class_and_explicit_scheduler():
    args = tk.TrainingArguments(max_steps=2)
    options = {"lr": 0.1, "momentum": 0.9}
    trainer = make_trainer(args=args, optimizer_cls_and_kwargs=(torch.optim.SGD, options))
    optimizer = trainer.create_optimizer()
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == 0.1 and optimizer.param_groups[0]["momentum"] == 0.9
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
    paired = tk.Trainer(
        trainer.model,
        args,
        train_dataset=trainer.train_dataset,
        optimizers=(optimizer, scheduler),
    )
    paired.train()
    assert paired.lr_scheduler is scheduler and paired.optimizer is optimizer
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.025)
    other = torch.optim.Adam(trainer.model.parameters())
    with pytest.raises(ValueError, match="bound"):
        make_trainer(args=args, optimizers=(other, scheduler))
    with pytest.raises(ValueError, match="only one"):
        make_trainer(
            args=args, optimizer=optimizer, optimizer_cls_and_kwargs=(torch.optim.SGD, options)
        )


def test_hybrid_state_roundtrip_and_scheduler_continue_together():
    args = tk.TrainingArguments(
        optim="muon_adamw",
        learning_rate=3e-4,
        lr_scheduler_type="cosine",
        warmup_steps=1,
        max_steps=6,
    )
    trainer = make_trainer(args=args)
    trainer.create_optimizer_and_scheduler(args.max_steps)
    assert isinstance(trainer.optimizer, tk.MuonAdamW)

    def update(t):
        t.optimizer.zero_grad(set_to_none=True)
        for p in t.model.parameters():
            if p.requires_grad:
                p.grad = torch.full_like(p, 0.3)
        t.optimizer.step()
        t.lr_scheduler.step()

    update(trainer)
    update(trainer)
    payload = BytesIO()
    torch.save((trainer.optimizer.state_dict(), trainer.lr_scheduler.state_dict()), payload)
    payload.seek(0)
    opt_state, scheduler_state = torch.load(payload, weights_only=True)
    assert set(opt_state) == {"state", "param_groups"}
    assert any("momentum_buffer" in state for state in opt_state["state"].values())
    assert any("exp_avg_sq" in state for state in opt_state["state"].values())

    resumed = tk.Trainer(deepcopy(trainer.model), args, train_dataset=[])
    resumed.create_optimizer_and_scheduler(args.max_steps)
    resumed.optimizer.load_state_dict(opt_state)
    resumed.lr_scheduler.load_state_dict(scheduler_state)
    for _ in range(3):
        update(trainer)
        update(resumed)
        assert trainer.lr_scheduler.get_last_lr() == resumed.lr_scheduler.get_last_lr()
        torch.testing.assert_close(
            trainer.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0
        )
        original, restored = trainer.optimizer.state_dict(), resumed.optimizer.state_dict()
        assert original["param_groups"] == restored["param_groups"]
        torch.testing.assert_close(original["state"], restored["state"], rtol=0, atol=0)


def test_linear_schedule_and_argument_validation():
    args = tk.TrainingArguments(lr_scheduler_type="linear", max_steps=4, warmup_steps=0.25)
    trainer = make_trainer(args=args)
    scheduler = trainer.create_scheduler(args.max_steps)
    rates = []
    for _ in range(4):
        rates.append(scheduler.get_last_lr()[0] / args.learning_rate)
        trainer.optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([0, 1, 2 / 3, 1 / 3])
    with pytest.raises(ValueError, match="warmup_steps"):
        tk.TrainingArguments(warmup_ratio=0.01, warmup_steps=1)
    with pytest.raises(ValueError, match="adam_beta"):
        tk.TrainingArguments(adam_beta2=1)
    with pytest.raises(ValueError, match="learning_rate"):
        tk.TrainingArguments(optim_args={"lr": 0.1})


def test_metric_scheduler_advances_only_after_validation():
    args = tk.TrainingArguments(max_steps=4, eval_steps=2)
    trainer = make_trainer(args=args)
    opt = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=0, factor=0.5)
    trainer = tk.Trainer(
        trainer.model,
        args,
        train_dataset=trainer.train_dataset,
        optimizers=(opt, scheduler),
        eval_fn=lambda m: 1.0,
    )
    trainer.train()
    assert scheduler.last_epoch == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(0.05)

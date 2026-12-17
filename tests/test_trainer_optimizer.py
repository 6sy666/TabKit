"""Optimizer selection, parameter groups and learning rate schedules."""

import pytest
import torch
from tiny_models import small_kumo_head
from torch import nn

import tabkit as tk


def make_trainer(**kwargs):
    return tk.Trainer(small_kumo_head(), train_dataset=tk.GaussianPrior(seed=43), **kwargs)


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


def test_linear_schedule():
    args = tk.TrainingArguments(lr_scheduler_type="linear", max_steps=4, warmup_steps=0.25)
    trainer = make_trainer(args=args)
    scheduler = trainer.create_scheduler(args.max_steps)
    rates = []
    for _ in range(4):
        rates.append(scheduler.get_last_lr()[0] / args.learning_rate)
        trainer.optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([0, 1, 2 / 3, 1 / 3])


def test_metric_scheduler_advances_only_after_validation():
    args = tk.TrainingArguments(max_steps=4, eval_steps=2)
    head = small_kumo_head()
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=0, factor=0.5)
    trainer = tk.Trainer(
        head,
        args,
        train_dataset=tk.GaussianPrior(seed=43),
        optimizers=(opt, scheduler),
        eval_fn=lambda m: 1.0,
    )
    trainer.train()
    assert scheduler.last_epoch == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(0.05)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_kumo_muon_adamw_partition_and_schedule(task):
    model = small_kumo_head(task)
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
    trainer = tk.Trainer(model, args, train_dataset=tk.GaussianPrior(task=task, seed=43), log_fn=log)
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
def test_muon_adamw_with_only_one_trainable_branch(branch):
    trainer = make_trainer(args=tk.TrainingArguments(optim="muon_adamw", max_steps=1))
    head = trainer.model
    head.requires_grad_(False)
    if branch == "head":
        param = head.network.head[0].weight
        expected = torch.optim.AdamW
    else:
        param = head.network.icl_block.layers[0].attn.qkv_lin.weight
        expected = torch.optim.Muon
    param.requires_grad_(True)
    trainer.train()
    assert len(trainer.optimizers) == 1 and isinstance(trainer.optimizer, expected)
    assert set(trainer.optimizer.state) == {param}


def test_muon_adamw_rejects_nonfinite_gradients_before_either_update():
    trainer = make_trainer(args=tk.TrainingArguments(optim="muon_adamw", max_steps=1))
    head = trainer.model
    before = {k: v.detach().clone() for k, v in head.named_parameters()}
    head.network.head[0].weight.register_hook(lambda g: torch.full_like(g, float("nan")))
    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.train()
    assert all(not opt.state for opt in trainer.optimizers)
    for name, p in head.named_parameters():
        assert p.grad is None and torch.equal(before[name], p)


def test_optimizer_arguments():
    with pytest.raises(ValueError, match="warmup_steps"):
        tk.TrainingArguments(warmup_ratio=0.01, warmup_steps=1)
    with pytest.raises(ValueError, match="adam_beta"):
        tk.TrainingArguments(adam_beta2=1)
    with pytest.raises(ValueError, match="learning_rate"):
        tk.TrainingArguments(optim_args={"lr": 0.1})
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
    head = small_kumo_head()
    with pytest.raises(ValueError, match="custom optimizer"):
        tk.Trainer(
            head,
            tk.TrainingArguments(optim="muon_adamw"),
            train_dataset=[],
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

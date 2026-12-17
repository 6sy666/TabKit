"""Pretrain a tiny model on fresh tables, then predict on a real one."""

import argparse
import logging
from itertools import islice
from pathlib import Path

import torch

import tabkit as tk
from benchmarks.pretrain import ForestBenchmark, transfer_split
from examples._tracking import tracking_arguments, tracking_run


def model_config(model, task="classification"):
    if model == "tabpfn":
        return "TabPFNv2", tk.TabPFNV2Config(task=task, emsize=32, nhead=4, nlayers=2)
    if model == "tabicl":
        return "TabICLv2", tk.TabICLV2Config(
            task=task,
            architecture=dict(
                embed_dim=16,
                col_num_blocks=1,
                row_num_blocks=1,
                icl_num_blocks=2,
                col_nhead=2,
                row_nhead=2,
                icl_nhead=2,
                row_num_cls=2,
                col_num_inds=4,
            ),
        )
    if model == "kumo":
        return "Kumo-Small", tk.KumoConfig(
            task=task,
            cell_channels=16,
            icl_channels=32,
            num_readout_tokens=2,
            num_embedding_layers=1,
            num_icl_layers=2,
        )
    raise ValueError(model)


def gaussian_tasks(task, seed):
    """A fresh direction in each table defines two clusters or a regression slope."""
    rng = torch.Generator().manual_seed(seed)
    while True:
        direction = torch.randn(8, generator=rng)
        x = torch.randn(64, 8, generator=rng)
        classes = ()
        if task == "classification":
            y = torch.randint(2, (64,), generator=rng)
            y[1] = 1 - y[0]  # The support set contains both classes.
            x += (2 * y[:, None] - 1) * direction
            classes = (0, 1)
        else:
            y = x @ direction
            y = (y - y[:48].mean()) / y[:48].std(correction=0).clamp_min(1e-6)
        std, mean = torch.std_mean(x[:48], dim=0)
        x = (x - mean) / std.clamp_min(1e-6)
        yield tk.TableEpisode(x, y[:48], torch.zeros(8, dtype=torch.bool), y[48:], classes)


def evaluate(name, task, output, device):
    support, query, labels, truth = transfer_split(task)
    model = tk.AutoModel.from_name(
        name, task=task, pretrained_dir=output, num_estimators=1, device=device
    )
    prediction = model.fit(support, labels).predict(query)
    if task == "classification":
        print(f"Breast cancer test accuracy {(prediction == truth).mean():.3f}")
    else:
        print(f"Diabetes test RMSE {((prediction - truth) ** 2).mean() ** 0.5:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["kumo", "tabpfn", "tabicl"],
        default="kumo",
        help="Scaled-down architecture (default: kumo)",
    )
    parser.add_argument(
        "--prior",
        choices=["gaussian", "kumo", "tabiclv2"],
        default="gaussian",
        help="Generate fresh tasks on CPU using Gaussian clusters (default), Kumo or TabICLv2",
    )
    parser.add_argument(
        "--task", choices=["classification", "regression"], default="classification"
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--optim",
        "--optimizer",
        choices=tk.list_optimizers(),
        default="adamw",
        help="muon_adamw uses Kumo stage 1 optimization defaults",
    )
    parser.add_argument("--lr", type=float, help="Peak LR (AdamW 0.003, Muon + AdamW 0.0003)")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--lr-scheduler-type", choices=["constant", "linear", "cosine"])
    parser.add_argument("--warmup-ratio", "--warmup-proportion", type=float)
    parser.add_argument("--lr-end-factor", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-suite", choices=["local", "tabarena"], default="local")
    parser.add_argument("--eval-seed", type=int, default=11)
    parser.add_argument(
        "--eval-steps", type=int, help="Updates between checks (default: steps // 5)"
    )
    tracking_arguments(parser, enabled=True)
    args = parser.parse_args()
    # Resolve the recipe before starting Trackio so it logs the effective settings.
    hybrid = args.optim == "muon_adamw"
    if args.lr is None:
        args.lr = 3e-4 if hybrid else 0.003
    if args.grad_clip is None:
        args.grad_clip = 10.0 if hybrid else 1.0
    if args.lr_scheduler_type is None:
        args.lr_scheduler_type = "cosine" if hybrid else "constant"
    if args.warmup_ratio is None:
        args.warmup_ratio = 0.02 if hybrid and args.lr_scheduler_type == "cosine" else 0.0
    if min(args.steps, args.batch_size) < 1 or args.lr <= 0:
        parser.error("steps, batch size and learning rate must be positive")

    if args.eval_steps is None:
        args.eval_steps = max(1, args.steps // 5)
    settings = tk.TrainingArguments(
        max_steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_steps=args.eval_steps,
        optim=args.optim,
        max_grad_norm=args.grad_clip,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        lr_end_factor=args.lr_end_factor,
    )
    logging.basicConfig(format="%(message)s")
    logging.getLogger("tabkit.trainer").setLevel(logging.INFO)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    name, config = model_config(args.model, args.task)
    factory = (
        tk.AutoModelForTabularClassification
        if args.task == "classification"
        else tk.AutoModelForTabularRegression
    )
    head = factory.from_config(config).to(args.device)
    count = sum(p.numel() for p in head.parameters())
    print(
        f"{type(head).__name__} | {count:,} parameters | {args.prior} prior | "
        f"{args.optim} | {args.lr_scheduler_type} lr {args.lr:g}"
    )

    if args.prior == "gaussian":
        stream = gaussian_tasks(args.task, args.seed + 1)
    else:
        layout = dict(
            task=args.task,
            num_rows=64,
            num_columns=8,
            support_fraction=0.75,
            group_size=args.batch_size,
            seed=args.seed + 1,
        )
        classes = 2 if args.task == "classification" else None
        if args.prior == "kumo":
            prior = tk.KumoPrior(**layout, num_classes=classes, impute_missing=args.model != "kumo")
        else:
            prior = tk.TabICLV2Prior(**layout, max_classes=classes)
        stream = iter(prior)
    # Reserve the first batch. Continue consuming the very same iterator for training.
    validation = list(islice(stream, args.batch_size))
    suffix = "-regression" if args.task == "regression" else ""
    output = args.output or Path("results/pretrain") / f"{args.model}-{args.prior}{suffix}"
    with tracking_run(args, stage="pretrain", parameters=count, folds=5, rf_trees=100) as run:
        benchmark = ForestBenchmark(args.task, args.eval_suite, output, seed=args.eval_seed)

        trainer = tk.Trainer(
            head,
            settings,
            train_dataset=stream,
            eval_dataset=validation,
            eval_metrics=benchmark,
            log_fn=run.log if run is not None else None,
        )
        trainer.train()
        head.save_pretrained(output)
        print(f"Saved {output}")
        evaluate(name, args.task, output, args.device)


if __name__ == "__main__":
    main()

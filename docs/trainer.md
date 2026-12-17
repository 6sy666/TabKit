# Train a task head

Use `tk.Trainer` to update a PyTorch task head on a collection or stream of tables. [Pretraining](develop-a-model.md) starts with a randomly initialized head. [Fine-tuning](finetuning.md) starts with existing weights. Both paths use the same optimization loop. For fine-tuning on a single table, `head.finetune(X, y)` also prepares the splits and selects weights by validation accuracy or RMSE.

## Train on independent tasks

Each `TabularTask` contains a labeled support set, query features and query targets. A **batch** here counts tables, not rows. The following CPU example trains a small Kumo architecture on synthetic tasks using only the base installation.

```python
import numpy as np
import torch
import tabkit as tk

torch.set_num_threads(1)
torch.manual_seed(42)
rng = np.random.default_rng(42)

def task():
    x = rng.normal(size=(64, 6))
    y = (x @ rng.normal(size=6) > 0).astype(int)
    y[1] = 1 - y[0]  # Include both classes in support.
    return tk.TabularTask(x[:48], y[:48], x[48:], y_query=y[48:])

config = tk.KumoConfig(
    cell_channels=16, icl_channels=32, num_readout_tokens=2,
    num_embedding_layers=1, num_icl_layers=2,
)
head = tk.AutoModelForTabularClassification.from_config(config)
trainer = tk.Trainer(
    model=head,
    args=tk.TrainingArguments(
        epochs=3, batch_size=4, learning_rate=0.001, load_best_model_at_end=True,
    ),
    train_dataset=[task() for _ in range(16)],
    eval_dataset=[task() for _ in range(4)],
)
history = trainer.train()
print(history.steps, history.validation, history.best_step)
head.save_pretrained("results/pretrain/linear-tasks")
```

Each epoch has four updates. The trainer scores the initial model and each epoch, then restores the lowest validation loss. Ties favor earlier weights. Use `trainer.evaluate()` to score the current weights.

## Choose a data source

Use one representation per batch. The trainer only consumes the source. Sampling, seeding and support/query splits belong to the source.

| Dataset yields | When to use it | Batching |
|---|---|---|
| `tk.TabularTask` | Raw tables, including mixed columns and string labels | `TabularBatch.from_tasks` fits the encodings on support rows |
| `tk.TableEpisode` | Already encoded and normalized tensors, including [KumoPrior](develop-a-model.md#use-the-kumo-data-engine) and [TabICLV2Prior](develop-a-model.md#use-the-tabiclv2-data-engine) | Episodes keep their categorical masks and class order |
| `tk.TabularBatch` | Custom groups or `tk.training_batches` | One optimizer update per batch. Leave `batch_size=1` |

Tables can have different shapes. The head groups compatible shapes for the forward pass. The default `head.batch_loss` averages over query rows and passes only support labels to the network. Classification uses class IDs in the range of the episode's vocabulary. Regression uses the head's mean, quantile or bucket objective.

For finite data, supply a repeatable iterable or a function `train_dataset(epoch)` that creates a fresh iterator for each zero-based epoch. For an infinite stream, set `max_steps`. This overrides `epochs` and stops after exactly that many updates. A finite source that ends early must be repeatable to fill the budget. A one-shot generator works for a single pass.

## Use an online prior

Install the optional engine with `python -m pip install -e '.[kumo-prior]'` from the repository root. To switch the example above to Kumo tasks, keep the same model construction and replace the trainer setup with the following.

```python
from itertools import islice

stream = iter(tk.KumoPrior(
    task="classification", num_rows=64, num_columns=8, num_classes=2,
    support_fraction=0.75, group_size=4, seed=43,
))
validation = list(islice(stream, 4))
trainer = tk.Trainer(
    head,
    tk.TrainingArguments(max_steps=20, batch_size=4, learning_rate=0.003, eval_steps=5),
    train_dataset=stream,
    eval_dataset=validation,
)
history = trainer.train()
print(history.validation_steps, history.validation)
```

For [TabICLv2 graph tasks](develop-a-model.md#use-the-tabiclv2-data-engine), install `.[tabiclv2-prior]` and replace only the stream definition above.

```python
stream = iter(tk.TabICLV2Prior(
    task="classification", num_rows=64, num_columns=8, max_classes=2,
    support_fraction=0.75, group_size=4, seed=43,
))
```

The iterator advances past the validation tasks before the first update. Starting a second iterator from the same seed would replay them. To generate tables in parallel, wrap a prior in `torch.utils.data.DataLoader(prior, batch_size=None, num_workers=2)` and consume a single iterator as above. Each worker has a separate random stream. Keep the worker count fixed when comparing runs.

## Choose an optimizer

`tk.list_optimizers()` lists the names available to `TrainingArguments.optim`, `head.finetune(optim=...)` and the examples' `--optim` option. The [optimizer registry](../src/tabkit/trainer_optimizer.py) selects a PyTorch class or a factory that can inspect the whole model. Move the model to its training device and freeze any layers before creating the optimizer.

| Name | Implementation |
|---|---|
| `adamw` (default), `adamw_torch` | PyTorch AdamW |
| `adamw_torch_fused` | PyTorch AdamW with `fused=True` |
| `adam`, `sgd`, `adagrad`, `rmsprop` | Corresponding PyTorch optimizer |
| `muon_adamw` | [Kumo's hybrid optimizer](#combine-muon-and-adamw) |

The standard groups exclude biases and normalization parameters from weight decay. Override `Trainer.get_decay_parameter_names(model)` to change this rule. For Adam and AdamW, use `adam_beta1`, `adam_beta2` and `adam_epsilon`. Extra optimizer options go in `optim_args`.

```python
args = tk.TrainingArguments(
    optim="sgd", optim_args={"momentum": 0.9}, learning_rate=0.01,
    max_steps=100, lr_scheduler_type="linear", warmup_steps=5,
)
trainer = tk.Trainer(head, args, train_dataset=stream)
```

To supply an optimizer yourself, leave `optim` at its default and choose one of the following arguments to `Trainer`.

| Argument | Behavior |
|---|---|
| `optimizer=opt` | Use the existing optimizer and create the schedule from the training arguments. |
| `optimizers=(opt, scheduler)` | Use a prepared optimizer and its scheduler. A `ReduceLROnPlateau` scheduler receives the validation score after each evaluation following an update. |
| `optimizer_cls_and_kwargs=(torch.optim.SGD, {"lr": 0.01})` | Create the optimizer when training starts, using the standard parameter groups and the supplied keyword arguments. |

A factory receives the entire model and owns its parameter grouping. You can pass it directly through `optimizer_cls_and_kwargs` or register it once per process for reuse by name.

```python
def momentum_sgd(model, *, lr, weight_decay):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)

tk.register_optimizer("momentum_sgd", momentum_sgd)
args = tk.TrainingArguments(optim="momentum_sgd", learning_rate=0.01, max_steps=100)
trainer = tk.Trainer(head, args, train_dataset=stream)
```

For a custom training policy, subclass `Trainer` and override `create_optimizer()`, `create_scheduler(num_training_steps)` or `create_optimizer_and_scheduler(num_training_steps)`. These methods set `trainer.optimizer` and `trainer.lr_scheduler`. Calling the default methods again reuses the same instances.

## Combine Muon and AdamW

Set `optim="muon_adamw"` to use the [Kumo optimizer split](https://github.com/NVIDIA/structured-data-models/blob/5560e8ab8274ec941e16c68030109e5e531457f4/train/kumo/tabular/optim.py) with any training stream. The following example uses the first stage's peak learning rate, clipping and cosine schedule with a short step budget. It reuses the head and stream from the previous example.

```python
args = tk.TrainingArguments(
    max_steps=100, batch_size=4, optim="muon_adamw",
    learning_rate=3e-4, weight_decay=0.01, max_grad_norm=10.0,
    lr_scheduler_type="cosine", warmup_ratio=0.02, lr_end_factor=0.0,
)
trainer = tk.Trainer(head, args, train_dataset=stream)
history = trainer.train()
```

Each trainable parameter belongs to one group. For Kumo the split is as follows.

| Optimizer | Parameters | Default weight decay |
|---|---|---|
| Muon | Two-dimensional `Linear` weights outside the AdamW modules below | 0.01 |
| AdamW | All query scaling parameters, including the gate biases, plus label projections, output head matrices and remaining matrices except Fourier frequencies | 0.01 |
| AdamW | Other biases, normalization vectors, Fourier frequencies and remaining scalars or vectors | 0 |

Muon batches matrices of the same shape, device and dtype. It uses PyTorch's Muon defaults with `adjust_lr_fn="match_rms_adamw"`. AdamW uses fused updates on CUDA. The trainer checks and clips one gradient norm across the entire model before stepping either optimizer. Frozen parameters are skipped. With both branches active, `trainer.optimizer` is a single [`tk.MuonAdamW`](../src/tabkit/optimization.py) with standard PyTorch parameter groups and one state dictionary. `trainer.optimizers` exposes the underlying branches for inspection. If freezing leaves a single branch, the trainer uses that optimizer directly.

The [grouping rules](../src/tabkit/trainer_optimizer.py) also recognize the label encoders, decoders and attention scaling modules in the small TabICLv2 and TabPFNv2 examples. When adding a new architecture, check how its label and output modules are named.

`TrainingArguments` keeps optimizer selection and scheduling independent. The default schedule is constant. For linear or cosine decay, supply `max_steps`. Set `warmup_steps` to an integer count or a fraction in `[0, 1)`. The existing `warmup_ratio` option also accepts a fraction. Choose one of these fields. Fractional warmup spans `round(fraction * max_steps)` steps. As in Kumo, the first update uses a zero learning rate when warmup is nonempty. The scheduler advances after each update and reaches `learning_rate * lr_end_factor` after the last step. Trackio records the base learning rate used for the current update, before Muon's matrix scaling.

## Control optimization and validation

- **Optimization.** The default optimizer is AdamW with a constant learning rate of `1e-5` and weight decay of `0.01`. Only parameters with `requires_grad=True` participate. Half-precision heads are promoted to FP32. Set `max_grad_norm` to control clipping, or pass your own `optimizer=` to the trainer with its own learning rate. Override `Trainer.compute_loss(batch)` for a different scalar objective.
- **Validation.** Supply a finite, repeatable `eval_dataset` for mean query loss or `eval_fn(model)` for a custom score. Set `greater_is_better=True` for accuracy. With validation enabled, the trainer evaluates at step zero, every `eval_steps` updates (default, each epoch) and the final step. Set `load_best_model_at_end=True` to retain a CPU copy of the best weights.
- **Results.** `train()` updates the head in place, invalidates old prediction contexts and leaves it in evaluation mode. `TrainResult.train_loss` contains a query-weighted mean for each complete or partial epoch. `validation_steps` aligns with `validation`. `best_step` and `best_epoch` identify the best score, including the initial model at zero.
- **Device and saving.** Move the head to the desired device before creating the trainer. The head transfers each group at forward time. `head.save_pretrained(path)` saves weights and configuration for [reloading](checkpoints.md). To keep the optimizer moments and scheduler position, see [Save and restore optimization state](#save-and-restore-optimization-state).

## Save and restore optimization state

For a checkpoint at an update boundary, save the current weights and both state dictionaries together. Use the same model, trainable parameters and schedule configuration when restoring.

```python
torch.save({
    "model": trainer.model.state_dict(),
    "optimizer": trainer.optimizer.state_dict(),
    "scheduler": trainer.lr_scheduler.state_dict(),
}, "training.pt")

state = torch.load("training.pt", map_location="cpu", weights_only=True)
head.load_state_dict(state["model"])
restored = tk.Trainer(head, trainer.args, train_dataset=stream)
restored.create_optimizer_and_scheduler(trainer.args.max_steps)
restored.optimizer.load_state_dict(state["optimizer"])
restored.lr_scheduler.load_state_dict(state["scheduler"])
```

This restores the optimizer moments and scheduler position. Calling `train()` starts a fresh training budget and step counter. For exact continuation, also track completed steps, random states and the data stream position. With `load_best_model_at_end=True`, the model can hold earlier weights while the optimizer still holds its final state.

## Log training with Trackio

Install `.[trackio]` for local experiment tracking. The examples use [Trackio](../examples/_tracking.py) around the training call so that each run closes even if training fails. To log your own experiment, pass a logging function to the trainer.

```python
import trackio

run = trackio.init(project="tabkit", config={"epochs": 3})
try:
    trainer = tk.Trainer(
        head, tk.TrainingArguments(epochs=3, batch_size=4),
        train_dataset=[task() for _ in range(16)],
        eval_dataset=[task() for _ in range(4)],
        log_fn=run.log,
    )
    trainer.train()
finally:
    run.finish()
```

Run `trackio show --project tabkit` to inspect the curves. The library accepts any `log_fn(metrics, step=step)` and imports no tracking client itself. With validation enabled, step zero contains the initial score. Each optimizer update gets one record. `eval/loss` denotes query loss and `eval/score` denotes a custom `eval_fn` score.

To monitor additional metrics, pass `eval_metrics(model, step)` alongside `eval_dataset` or `eval_fn`. This callable runs in evaluation mode without gradients and returns a dictionary of scalars. The trainer merges those values into the corresponding record and selects weights using the original validation metric. See the [five-fold Random Forest comparison](develop-a-model.md#compare-against-random-forest).

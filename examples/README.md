# Runnable examples

Run these commands from the repository root. The examples use synthetic data or scikit-learn datasets. Most download model weights on first use. For an offline start, install the base package and run [`python -m examples.add_model`](add_model.py).

```bash
python -m pip install -e '.[kumo,lattice,tabiclv2]'
python -m examples.quickstart
```

[quickstart.py](quickstart.py) compares Kumo-Small and Lattice-tiny on the same Iris split. It prints each model's accuracy and least confident prediction. To change models, install the [matching extras](../docs/models.md) and pass `--models` for comparisons or `--model` for a single estimator.

## Pretrain a model from scratch

```bash
python -m pip install -e '.[trackio]'
python -m examples.pretrain
trackio show --project tabkit
```

[pretrain.py](pretrain.py) trains a scaled-down Kumo classifier with [Trainer](../docs/trainer.md), compares it to a random forest every few updates and reloads it for prediction on held-out rows. It uses Gaussian tasks and a local evaluation table by default. Run `python -m examples.pretrain --no-trackio` with the base package alone. Add [`--optim muon_adamw`](../docs/develop-a-model.md#choose-an-optimizer) for Kumo's optimizer groups, warmup and cosine decay.

Use [matched recipes](../docs/develop-a-model.md#compare-architectures-with-one-recipe) to compare architectures or train an [external model](similarity/) in the same loop. Both commands below can run offline.

```bash
python -m examples.pretrain --recipe examples/recipes/gaussian.json --steps 5 --no-trackio
python -m examples.similarity --recipe examples/recipes/gaussian.json --steps 5 --no-trackio
```

To [evaluate on subsampled TabArena tables](../docs/develop-a-model.md#compare-against-random-forest) with online training data, install `.[pretrain]` and pass `--eval-suite tabarena` with either `--prior kumo` or [`--prior tabiclv2`](../docs/develop-a-model.md#use-the-tabiclv2-data-engine). Pass `--task regression` to train a regressor. The [model development guide](../docs/develop-a-model.md) also covers TabPFNv2 and TabICLv2.

## Compare preprocessing and pooling

```bash
python -m examples.compare_processing --models Kumo-Small Lattice-tiny
```

[compare_processing.py](compare_processing.py) adds a categorical column and missing values to Wine. Each run uses the same 96 labeled rows and two ensemble members. Compare **validation log loss** within each model.

| Change | [Processing recipe](../docs/processing.md) |
|---|---|
| Process numerical and categorical columns separately | `tk.Dispatch(numerical="impute_median", categorical="one_hot")` |
| Use shared numerical transforms | `family.with_transforms("identity", "power", source="shared")` |
| Replace the second transform | `base.with_transforms("identity", "rank_gaussian")` |
| Average probabilities | `base.with_output(average_logits=False)` |
| Change temperature | `base.with_output(temperature=1.5)` |
| Smooth final probabilities | Register `smooth`, then call `base.append("output", "smooth")` |

## Research examples

These scripts run on CPU by default. Change `--model` to repeat the experiment with a [compatible model](../docs/models.md#find-a-model).

```bash
python -m examples.robustness --model Kumo-Small --epsilon 0.15
python -m examples.semi_supervised --model TabICLv2 --threshold 0.95
python -m examples.streaming_context --model Kumo-Small
```

| Experiment | What changes | What stays fixed |
|---|---|---|
| [Distribution shift and robustness](robustness.py) | Compare clean queries, sensor bias and a single gradient step (FGSM) using [input gradients](../docs/pytorch.md#input-gradients). | The fitted context and training statistics. Perturbations use training standard deviations. |
| [Semi-supervised classification](semi_supervised.py) | Start with 24 labels. Refit if any pseudo-labels pass the confidence threshold. | The test split, kept separate from the unlabeled pool. |
| [Streaming regression](streaming_context.py) | Compare fixed, recent and [nearest-neighbor contexts](../docs/inference.md#choose-support-per-query) as the feature–target relationship changes. | The query stream. Only past observations supply labels. |

## Predictions and network internals

| Run from the repository root | What to inspect |
|---|---|
| [`python -m examples.regression --model TabICLv2`](regression.py) | MAE in original units after a `log1p` transform and interval coverage when available. |
| [`python -m examples.conditional --model Kumo-Small`](conditional.py) | Predict different Wine columns, combine distributions and sample values. |
| [`python -m examples.cached_inference --model Kumo-Small --cache-mode repr`](cached_inference.py) | Fit once, predict three batches and verify [snapshot](../docs/checkpoints.md) reload. Repeat with `--cache-mode kv` to compare memory use. |
| [`python -m examples.batched_forward --model Kumo-Small`](batched_forward.py) | Raw scores, embeddings and hidden states for Iris and Wine in one batch. |
| [`python -m examples.input_gradients --model TabICLv2`](input_gradients.py) | The five largest absolute input gradients and their signs for one query. |

## Fine-tune or add a model

```bash
python -m examples.finetune --model Kumo-Small --task classification
python -m examples.finetune --model TabICLv2 --task regression --output results/tuned-regressor
```

[finetune.py](finetune.py) selects weights on validation data and evaluates the test set once. See [fine-tuning](../docs/finetuning.md) for the training loop.

[add_model.py](add_model.py) registers one network with separate classification and regression weights. See [model integration](../docs/native-model-adaptation.md) to adapt it to your architecture.

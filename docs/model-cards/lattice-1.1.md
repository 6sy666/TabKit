# Lattice 1.1

`Lattice-1.1-Small` and `Lattice-1.1-Tiny` support single-target classification
and regression. `Lattice-1.1` remains an alias for Small. The existing
`Lattice` and `Lattice-tiny` entries still select version 1.0.

## Model and weights

| TabKit name | Task | Parameters | Pinned checkpoint | Access and license |
| --- | --- | ---: | --- | --- |
| Lattice-1.1-Small | Classification | 37,338,330 | [Lattice @ c5e0916 / v1.1/cls.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/c5e091638476696c72d1939ba1a9bf0663482a09/v1.1/cls.ckpt) | Public, [CC BY-NC 4.0](https://huggingface.co/hachure-ai/Lattice/blob/c5e091638476696c72d1939ba1a9bf0663482a09/README.md#license) |
| Lattice-1.1-Small | Regression | 38,346,295 | [Lattice @ c5e0916 / v1.1/reg.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/c5e091638476696c72d1939ba1a9bf0663482a09/v1.1/reg.ckpt) | Public, [CC BY-NC 4.0](https://huggingface.co/hachure-ai/Lattice/blob/c5e091638476696c72d1939ba1a9bf0663482a09/README.md#license) |
| Lattice-1.1-Tiny | Classification | 10,030,090 | [Lattice-tiny @ 8ca5713 / v1.1/cls.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/8ca5713576284cfe6676cb3d5d2ea21845dff19e/v1.1/cls.ckpt) | Public, [CC BY-NC 4.0](https://huggingface.co/hachure-ai/Lattice-tiny/blob/8ca5713576284cfe6676cb3d5d2ea21845dff19e/README.md#license) |
| Lattice-1.1-Tiny | Regression | 10,533,991 | [Lattice-tiny @ 8ca5713 / v1.1/reg.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/8ca5713576284cfe6676cb3d5d2ea21845dff19e/v1.1/reg.ckpt) | Public, [CC BY-NC 4.0](https://huggingface.co/hachure-ai/Lattice-tiny/blob/8ca5713576284cfe6676cb3d5d2ea21845dff19e/README.md#license) |

Counts include the task head and count each parameter once. All ensemble
members share the same weights.

## Load a checkpoint

Install the `lattice` extra from this checkout. By default, TabKit reads
`config.json` and downloads the requested task's checkpoint from the same
pinned Hugging Face revision.

```python
import tabkit as tk

model = tk.AutoModel.from_name(
    "Lattice-1.1-Small", task="classification", random_state=0,
)
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
```

For regression, use `task="regression"` and `model.predict(X_test)`.
To bypass the Hub, pass a file or a directory with `cls.ckpt` and `reg.ckpt`
as `weights`. A local Hub snapshot uses its `v1.1/` subdirectory. A directory
containing both sizes uses `default/` for Small and `tiny/` for Tiny.

The loader checks the 1.1 implementation, task and size, maps the published
layer names and loads all parameters strictly. No upstream SDK is required.

## Inference

Small uses eight members by default. Tiny uses the first four. Members
alternate between standardization and a signed cube root followed by
standardization. Classification preserves missing values in the first four
views and fills them with support means in the last four. Regression uses
support means in all views. Transforms, category mappings and empirical
ranks use support rows only.

On CUDA, the default classification recipe follows [Lattice 1.1.1](https://github.com/hachure-ai/Lattice/releases/tag/v1.1.1)
for wide tables. Each member uses at most 500 features. When the estimated
coverage is below 90% or the full transform may exceed available workspace,
TabKit selects features before fitting numeric views. It transfers selected
categorical codes once per batch and reuses them across members.

Seed zero preserves the original member schedule. With a nonzero seed,
both sizes pair reversed feature orders with opposite numeric signs and
use randomized Latin squares for 3–10 classes. For 11–100 classes each
member independently permutes labels. The row encoder uses within-group
IDs while the hierarchical classifier retains the full class labels.
Binary classification, regression and tasks with more than 100 classes
keep their original schedules. Classification aligns
and averages logits before softmax. Regression follows
[Lattice 1.1.0](https://github.com/hachure-ai/Lattice/blob/v1.1.0/src/lattice/_sklearn/regression_inference.py).
It restores the original target units and sorts each member's 999 outputs.
At each quantile it drops the lowest and highest `floor(0.2 * num_estimators)`
values and averages the rest. This retains six of eight values for Small
and all four for Tiny by default. The point prediction is the mean of the
pooled grid. Pass `postprocessing={"trim_fraction": 0.0}` to
`tk.AutoModel.from_name` to reproduce the previous untrimmed mean.

The [native network](../../src/tabkit/models/lattice_v1_1/modeling_lattice_v1_1.py)
subclasses TabKit's Kumo row and column encoders to reuse their attention,
KV replay and offload logic. The [1.1 layers](../../src/tabkit/models/lattice_v1_1/layers.py)
provide the ranked Fourier projection, SwiGLU and residual mixing.
Small uses four encoder stages and a
512-channel ICL stack. Tiny uses two stages and projects to 256 channels.
Both mix residuals over two-layer blocks. More than ten classes use a
hierarchical prediction over fitted support, without KV reuse.

Both sizes use PyTorch by default. The benchmark selects `swiglu_backend="auto"`
and `rmsnorm_backend="auto"`. On supported CUDA inputs, the feed-forward
layers combine the gate and up projections in one matrix multiplication
and use Triton for SwiGLU. Row and column blocks can also fuse residual
addition with RMSNorm. The ICL stack keeps its attention residual mixing order.

Use `cache_device="cpu_members"` to keep fitted KV on the CPU and
transfer member groups to the GPU at prediction time.
Set `num_estimators` from 1 to 8 to select a prefix of the eight-member
sequence. Use `num_estimators=8` to run all eight members on Tiny.
Explicit shared preprocessing selects TabKit's common member recipe and
changes the prediction procedure. CPU and CUDA random draws can differ.
BF16 output can vary with attention kernels and group sizes.

## Evaluation

Both sizes completed all 51 [TabArena Lite](../../benchmarks/tabarena/README.md#tabarena-lite-results)
`r0f0` splits with eight validation folds and a full refit. Each model was
added separately to the linked 117-method snapshot. These measurements
predate the nonzero-seed multiclass update. The upstream adapter does
not include either 1.1 model.

| TabKit native | Members | Elo ↑ | Fit s/1k ↓ | Infer s/1k ↓ | Fit total (s) ↓ | Infer total (s) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lattice-1.1-Small | 8 | 1896.00 | 0.4909 | 0.04654 | 461.85 | 25.16 |
| Lattice-1.1-Tiny | 4 | 1715.68 | 0.2481 | 0.01939 | 147.53 | 7.38 |

At the same ensemble sizes, median inference time per 1,000 rows fell
from 0.06013 s for Lattice 1.0 to 0.04654 s for 1.1 Small (22.6%) and
from 0.02598 s for 1.0 Tiny to 0.01939 s for 1.1 Tiny (25.4%).

The runs used an RTX PRO 6000, 32 CPUs, BF16, PyTorch 2.13.0+cu130 and
Triton 3.7.1. Times per 1,000 rows are medians across splits. Prediction
includes CPU-to-GPU cache transfers. Each split ran in a fresh process
and used synthetic warmup outside the timers. Each model started with
an empty compilation cache and reused it across splits.

To run Tiny with a local checkpoint directory, use the native backend.
For Small, change the model name to `Lattice-1.1-Small` and use a new output directory.

```bash
python -m benchmarks.tabarena.main --model Lattice-1.1-Tiny --backend native \
    --weights-dir "$WEIGHTS_DIR" --cache-root "$CACHE_ROOT" \
    --subset lite --all-datasets --output results/lattice-1.1-tiny
```

## Source and terms

The reference implementation is [Hachure AI's Lattice 1.1](https://github.com/hachure-ai/Lattice/tree/f0717cd7f2176b77b328da5759d20b114b2a1fc7).
See the [1.1 notice](../../src/tabkit/models/lattice_v1_1/NOTICE), [source license](../../src/tabkit/models/lattice/LICENSE) and
[third-party notices](../../THIRD_PARTY_LICENSES.md). The integration does
not distribute checkpoints. Obtain the weights and their usage terms from
the publisher. Training data provenance and evaluation-set overlap have
not been independently verified.

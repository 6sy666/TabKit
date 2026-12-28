# Lattice 1.1

`Lattice-1.1` selects Small. `Lattice-1.1-tiny` selects Tiny. Both support
single-target classification and regression. The existing `Lattice` and
`Lattice-tiny` entries still select version 1.0.

## Load a local checkpoint

Install the `lattice` extra from this checkout. Pass a local 1.1 checkpoint
to `weights`, or a directory with `cls.ckpt` and `reg.ckpt`. A directory
containing both sizes uses `default/` for Small and `tiny/` for Tiny.

```python
import tabkit as tk

model = tk.AutoModel.from_name(
    "Lattice-1.1", task="classification", weights="weights/default/cls.ckpt",
    random_state=0,
)
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
```

For regression, use `task="regression"`, `reg.ckpt` and `model.predict(X_test)`.
The loader checks the 1.1 implementation, task and size, maps the published
layer names and loads all parameters strictly. No upstream SDK is required.

## Inference

The default ensemble has eight members. Four standardize numerical features
directly and four standardize after a signed cube root. The transforms,
category mappings and empirical ranks use support rows only. Members shuffle
features and transform labels with the public seed. Classification aligns
and averages logits before softmax. Regression reverses each target sign and
scale and averages over members and the 999 outputs in original units.

The [native network](../../src/tabkit/models/lattice_v1_1/modeling_lattice_v1_1.py)
uses shared grouped Fourier projections, interleaved row and column attention,
SwiGLU and projected KV storage. Small uses four encoder stages and a
512-channel ICL stack. Tiny uses two stages and projects to 256 channels.
Both mix residuals over two-layer blocks. More than ten classes use a
hierarchical prediction over fitted support, without KV reuse.

Use `cache_device="cpu_members"` to stage cached groups at query time.
Setting `num_estimators` from 1 to 7 selects a prefix of the default ensemble.
Explicit shared preprocessing selects TabKit's common member recipe and
changes the prediction procedure. CPU and CUDA random draws can differ.
BF16 output can vary with attention kernels and group sizes.

## Evaluation

Run [TabArena Lite](../../benchmarks/tabarena/README.md#run-a-benchmark) with
a local checkpoint directory and the native backend.

```bash
python -m benchmarks.tabarena.main --model Lattice-1.1 --backend native \
    --weights-dir "$WEIGHTS_DIR" --cache-root "$CACHE_ROOT" \
    --all-datasets --output results/lattice-1.1
```

## Source and terms

The reference implementation is [Hachure AI's Lattice 1.1 branch](https://github.com/hachure-ai/Lattice/tree/b4808e7fe200e8ebde786b4cdfb6fe82f0dc78b2).
See the [source license](../../src/tabkit/models/lattice/LICENSE) and
[third-party notices](../../THIRD_PARTY_LICENSES.md). The integration does
not distribute checkpoints. Obtain the weights and their usage terms from
the publisher. Training data provenance and evaluation-set overlap have
not been independently verified.

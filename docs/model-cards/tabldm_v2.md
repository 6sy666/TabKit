# Xiaomi-TabLDM-2

Use `Xiaomi-TabLDM-2` for classification or regression with labeled support rows.
[TabKit's PyTorch implementation](../../src/tabkit/models/tabldm_v2/) follows
[Xiaomi Research's v2 release](https://github.com/xiaomi-research/xiaomi-tabldm/tree/544706e57aa051548304a3aa89db5b0b47653796/tabldm/v2)
and the inductive classifier settings in [TabArena submission 813](https://github.com/autogluon/tabarena/pull/813).

## Model and weights

The [code](../../src/tabkit/models/tabldm/LICENSE-Xiaomi.txt) and
[weights](https://huggingface.co/occams/Xiaomi-TabLDM) are distributed under Apache 2.0.
TabKit loads the published checkpoints without further training. See the
[upstream notices](../../src/tabkit/models/tabldm_v2/NOTICE) and
[technical report](https://arxiv.org/abs/2609.03880) for background.
The report predates this integration. Use the pinned release for v2-specific details.

| Task | Parameters | File in `occams/Xiaomi-TabLDM` at `c93f4fefab4994b6abab8e1f6ef8099ad1cd5ae5` |
|---|---:|---|
| Classification | 280,842,651 | `checkpoints/v2/clf_v2.ckpt` |
| Regression | 282,857,592 | `checkpoints/v2/reg_v2.ckpt` |

Local and wider groups share periodic projections. Six 256-wide blocks with four heads
combine column and row representations. The 24 context layers use width 1,024,
16 heads and two query-time KV heads. The last eight layers combine a shared expert
with one of two routed experts. Classification uses ten logits with error-correcting
codes for larger label spaces. Regression returns a mean and a 999-quantile distribution.

## Quickstart

Install `tfmkit[tabldm-v2]` from this checkout. With local weights, pass the directory
containing `checkpoints/` as `weights_dir`.

```python
import tabkit as tk
from sklearn.datasets import load_wine

X, y = load_wine(return_X_y=True, as_frame=True)
model = tk.AutoModel.from_name("Xiaomi-TabLDM-2", task="classification")
model.fit(X.iloc[:-5], y.iloc[:-5])
print(model.predict_proba(X.iloc[-5:]).shape)  # (5, 3)
```

## Inference and limits

- Statistics, vocabularies and the normal-quantile transform use support rows only.
  Multiclass processing also expands text features with three to ten levels.
  The three views contribute 16 members each. Averaging aligned logits implements a
  normalized geometric mean of their probabilities. Other tasks use 16 members.
- The recipe retains up to 500 transformed features per member. On mixed tables
  TabKit uses the fitted text vocabulary and leaves remaining numeric columns numeric.
  This avoids assigning another column's type after filtering out text columns in the
  upstream SDK. On numeric-only tables with at least 151 rows it infers two- and
  three-level features. These rules can differ on mixed tables with low cardinality.
- Prediction does not reuse pseudo-labels, match batch priors or shift regression
  predictions according to other queries. The classifier's sklearn view preprocessing
  does not support gradients through fitted tensor queries. The encoded PyTorch
  forward supports gradients. Validation and refit both use cached attention.
- The six-split [TabArena comparison](paired-evaluation.md) covers only a subset of
  workloads. Check memory and performance separately for wide tables, many classes
  and long contexts.

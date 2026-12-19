# EXAONE-Tabular-1.5

[TabKit's native implementation](../../src/tabkit/models/exaone_tabular_1_5/) uses the
standard LG AI Research classification and regression checkpoints.
See the [upstream release](https://github.com/LGAI-Research/EXAONE-Tabular/tree/4e9b5fba73cf1bd3832cb93a9552b46a3448921a)
and [TabArena integration](https://github.com/autogluon/tabarena/pull/798) for the
exact ensemble settings. The [technical report](https://arxiv.org/abs/2608.25774)
provides background on the earlier model.

## Model and weights

LG's [code license](../../src/tabkit/models/exaone_tabular_1_5/LICENSE) and
[third-party notices](../../src/tabkit/models/exaone_tabular_1_5/NOTICE) accompany
the implementation. The [weights](https://huggingface.co/LG-AI-Research/EXAONE-Tabular)
use the EXAONE AI Model License Agreement 1.2 - NC for non-commercial research
and education. TabKit loads LG's published weights without further training.

| Task | Parameters | File in `LG-AI-Research/EXAONE-Tabular` at `cc9242c2aaec27ebe0aea5cf6016260bd4e976a3` |
|---|---:|---|
| Classification | 216,263,930 | `v1.5/exaone-tabular-classifier-v1.5_default.safetensors` |
| Regression | 217,266,135 | `v1.5/exaone-tabular-regressor-v1.5_default.safetensors` |

The encoder combines periodic values, empirical ranks and missing indicators.
Six layers of eight-head column and row attention use width 256. Eight learned
column tokens control the scale of the final features. Four readout tokens feed
24 context layers of width 1,024 with 16 heads. The residual head returns ten
class logits or 999 regression quantiles. TabKit reuses error-correcting codes
for more than ten classes.

## Quickstart

Install `tfmkit[exaone-tabular-1-5]` from this checkout. For local inference set
`weights_dir` to the directory containing `v1.5/`.

```python
import tabkit as tk
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True, as_frame=True)
model = tk.AutoModel.from_name("EXAONE-Tabular-1.5", task="regression")
model.fit(X.iloc[:-5], y.iloc[:-5])
print(model.predict(X.iloc[-5:]).shape)  # (5,)
```

## Inference and limits

The standard preset averages two groups of 16 members with consecutive seeds.
Within each group, four members use power transforms, four use identity transforms
and eight use robust scaling. Classification averages logits within a group and
probabilities across groups. Regression averages all members in original units.
The automatic GPU batch planner limits one forward to eight members and reduces
the batch under memory pressure.

Each member uses up to 500 transformed features. The upstream context limit is
100,000 rows. Wide and long tables may exhaust memory earlier. The
[six-split comparison](paired-evaluation.md) covers short contexts only.
The Fast checkpoints and LG's adaptive ensemble are outside this preset.

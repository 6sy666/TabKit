# Sample support rows, explain deletions and compare predictions

Run these examples together on CPU. They use a local dataset and a cloneable
classifier. Replace the classifier with a TabKit model for the same task.
Keep evaluation rows outside sampling, preprocessing and model selection.

## Sample the training table

```python
import tabkit as tk
from sklearn.datasets import load_iris
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True, as_frame=True)
train, test, labels, truth = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=7
)
policy = tk.KMeansContext(48, seed=7)
rows = policy.fit(train, labels).select()
support, targets = train.iloc[rows], labels.iloc[rows]
base = ExtraTreesClassifier(n_estimators=50, random_state=7)
sampled = base.fit(support, targets)
probabilities = sampled.predict_proba(test)
```

For TabKit models, pass the policy directly as `context_selector=policy`
or replay frozen positions with `tk.IndexContext(rows)`. Both new selectors
use the in-memory [fit interface](../inference.md). They return distinct
positions in input order. Neither supports streaming.

Pass only training rows and matching targets. Slice a joint `TabTensor`
at `support_rows` before sampling or explaining deletions. An explicit
query suffix or misaligned target index raises an error. Plain arrays
carry no split information. In cross-validation pass the sampling policy
to the model so each fold selects from its own training rows. Freezing
positions on the full table can use validation targets during selection.

- `KMeansContext(size, seed=None)` clusters the training features on CPU.
  Classification first allocates proportional class quotas with at least
  one slot per class and clusters within classes. Regression uses one pool.
  We standardize median-filled numerical columns and one-hot encode
  categorical columns with at most 64 levels per column. Mark integer
  categories with a categorical dtype before sampling. Tensor inputs move
  to the host for clustering. Each pool uses up to 512 mini-batch k-means
  clusters. Draw one random row per occupied cluster and fill any remaining
  slots uniformly without replacement. Clustering costs more than random
  sampling and may change the feature distribution.
- `QuantileContext(size, seed=None, bins=10)` uses training target quantiles
  for regression. Call `policy.fit(X, y, task="regression")` to freeze it.
  Equal targets stay together. Empty bins disappear and constant targets
  give a single pool. Sampling is proportional within the available budget.

## Explain individual support rows

```python
effects = tk.context_influence(
    base, support, targets, test.iloc[:3], positions=[0, 4, 7], class_label=2
)
effects["training_position"] = rows[effects.context_position.to_numpy()]
print(effects[["training_position", "query_position", "baseline", "prediction", "change"]])
```

Supply the exact support table and a model without another selector,
including inside pipelines and ensemble members. For a calibrator or
ensemble with internal group splits, pass `groups=` aligned to this
support. Each refit removes the matching group entry together with the
row. The estimator must accept `groups` in `fit`. A deletion can leave
too few groups or examples for an internal split.
The function clones the estimator and fits the full support once, then
refits without each requested row. The original estimator keeps its state.
Keep the seed fixed and use the same query batch throughout. Omitting
`positions` can be expensive because it requests every support row.
Both position columns are zero-based offsets into the supplied tables.

`change` equals the reduced prediction minus the baseline. Specify a class
label for multiclass predictions. The default binary label is the second
sorted class. Regression uses point predictions in target units. A removal
that loses a class sets `missing_class` and leaves the reduced score and
change undefined. Other fit or prediction errors propagate. Changes include
refitted preprocessing and any internal model sampling. They describe
sensitivity to this deletion, without establishing causal effects.

## Compare two sets of predictions

```python
full = ExtraTreesClassifier(n_estimators=50, random_state=7).fit(train, labels)
result = tk.paired_comparison(
    truth, probabilities, full.predict_proba(test),
    classes=full.classes_, metric="log_loss", n_resamples=2000, random_state=7,
)
print(result.difference, result.lower, result.upper, result.n_valid)
```

The difference is **first minus second**. Negative differences favor the
first model for `log_loss`, `brier`, `mae` and `rmse`. Positive differences
favor it for `accuracy` and binary `roc_auc`. Brier sums over all classes.
The default interval uses the 2.5th and 97.5th percentiles of paired draws.

Use one-dimensional regression predictions, labeled probability DataFrames,
or probability matrices with a shared `classes=` order. When comparing
an OOF result with a matrix, supply the matrix's class order. The OOF
result keeps its own labels and its columns are aligned before scoring.
For accuracy, the first maximum in the common order wins a tie. If labeled
inputs have different orders, ties use sorted labels unless you specify
`classes=`. This keeps tie resolution independent of argument order.
Indexed inputs need unique row
identifiers matching in order. For repeated measurements, give each row
its own identifier and pass the entity IDs as `groups`. Arrays are
positional. Complete [OOF results](oof.md) also carry class labels.
Compare predictions for the same evaluation rows and training protocol.

By default each row is a sampling unit. For repeated observations of an
independent entity, pass `groups=` with one entity ID per row. A draw
resamples whole entities and gives each included row equal weight per
occurrence. At least two units are required. With few independent units the
interval can be unstable. For binary AUC both classes must occur in the
original sample. Single-class draws reduce `n_valid`. Bounds are NaN below
90% valid draws, a reporting guard rather than a coverage guarantee.

Intervals condition on fixed predictions. They omit uncertainty from
retraining, overlapping OOF training sets and model selection. The function
warns when an entity spans multiple OOF validation folds. To evaluate
unseen entities, keep groups together during fitting as well as resampling.
Fold IDs alone cannot verify training isolation or how preprocessing was
fitted. For time dependence use a resampling scheme appropriate to the series.

## References

- TabTune's [regression bins](https://github.com/Lexsi-Labs/TabTune/blob/b784028c95f66d8d6ba28986a67854f527d1559a/tabtune/resampling/context_sampling.py#L281-L312)
  and [cluster sampling](https://github.com/Lexsi-Labs/TabTune/blob/b784028c95f66d8d6ba28986a67854f527d1559a/tabtune/resampling/context_sampling.py#L445-L499)
  motivate both selectors. TabKit uses its own class quotas, numerical
  scaling, bounded category encoding and sampling without replacement.
- [TFM Toolkit](https://github.com/nums-ai/tfm-toolkit/blob/b604bf79d7a41ce79d8c223a28b78af510dbd90f/src/tfm_toolkit/interpretability/context_effects.py#L33-L56)
  measures individual context removals. TabKit refits clones on explicit
  support rows and scores the entire query batch.
- NVIDIA Structured Data Models' [storm outage example](https://github.com/NVIDIA/structured-data-models/blob/2054038a3c9f83537459b1b58fe1b8091f5b92cc/examples/tabular/tlp/storm_outages.py#L221-L272)
  compares methods with the same event draws. TabKit accepts stored
  predictions and draws rows or groups for classification and regression.

[All extensions](README.md)

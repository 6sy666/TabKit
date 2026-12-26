# Evaluation audits

Start with the question you want to answer. All four checks return JSON-compatible
summaries. Keep audit runs separate from benchmark timing. Use diagnostic splits
for investigation and reserve new data for measuring any changes you make.

| Question | What the check changes | Input |
|---|---|---|
| [Does presentation order matter?](prediction-order.md) | Training rows, query rows and columns, separately and together | An unfitted estimator, training data and query features |
| [Can test labels reach predictions?](#replace-test-labels) | Labels at the evaluation entry point | A callback that reruns the evaluation |
| [Can neighboring queries change a prediction?](#check-batch-independence) | The composition and order of a batch | A fitted model and query features |
| [Does the published column order give unusual performance?](#screen-for-contamination) | Feature order, jointly for training and test data | A cloneable estimator and labeled splits of several datasets |

The examples run on CPU with the base installation. Use fixed model seeds.
The audit seed controls the interventions, independently of model randomness.

## Replace test labels

Replace the labels **before** loading features, fitting, selecting a checkpoint
or computing predictions. Return row-level predictions before scoring. The
test labels belong in the evaluation harness. Keep them out of model inputs.

```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_iris(return_X_y=True, as_frame=True)
train, query, labels, truth = train_test_split(X, y, stratify=y, random_state=7)

def evaluate(test_labels):
    # Recreate the input tables as the benchmark would receive them.
    fit_table = train.assign(target=labels)
    test_table = query.assign(target=test_labels)
    model = LogisticRegression(max_iter=500)
    model.fit(fit_table.drop(columns="target"), fit_table.target)
    p = model.predict_proba(test_table.drop(columns="target"))
    return pd.DataFrame(p, index=test_table.index, columns=model.classes_)

report = tk.audit_test_label_leakage(evaluate, truth, seed=7)
print(report["status"], report["unchanged_labels"])
```

A callback that ignores the replacement and reads an original label file or
a previously fitted snapshot can pass even when the evaluation leaks. Check
that the callback really loads the replacement. Test the wiring with a
positive control, for example `lambda labels: labels.to_numpy()` for numeric
targets. Fit preprocessing on training rows inside every call.

Use a Series with unique row IDs or a positional vector. Return one numeric
prediction per row for regression. For classification, return a probability
DataFrame with class labels as columns, a `ClassificationPrediction`, or
supply `classes=` for an array of probabilities or hard labels. Keep the
original row order and use the same output format for every run.

The first shuffle changes as many target values as their counts allow.
Subsequent shuffles are seeded. The additional `marginal` probe changes
target frequencies with values already present. This can expose a dependency
on the test class proportions or target mean that permutations preserve.
Set `change_marginal=False` for a permutation-only check. Constant labels
give a skipped result. With three shuffles and the frequency probe, the
callback runs eleven times, including three unmodified runs.

## Check batch independence

```python
fitted = LogisticRegression(max_iter=500).fit(train, labels)
batch = tk.audit_batch_independence(fitted, query, singles=5, seed=7)
print(batch["status"], batch["checks"]["decoys"])
```

The probes compare a full batch with reversed rows, alternate rows, every
tenth row and individual predictions on evenly spaced queries. Decoys
independently shuffle each feature and double the batch size. One probe
mixes decoys into the batch. A second appends them so each original row
keeps its position. Only predictions on the original rows are compared.

Use a fitted probability classifier, a label predictor with `classes_`, or
a point regressor. The check uses the same predictor throughout. Pass a
disposable copy if prediction changes state. A predictor that legitimately
uses other queries can fail this test. Interpret that result against the
benchmark's transduction rules. Use `temporal=True` to skip ordered tasks
and test their information boundaries in a chronological evaluation.
Automatic timestamp detection has the [same limits as the order check](prediction-order.md#respect-groups-and-time).

### Interpret changes

For label and batch probes, `mean` measures mean absolute probability
change, label disagreement rate, or mean absolute regression change in
standard deviations of the full original predictions. Constant predictions
use a scale of one. `peak` measures the largest change on that scale.

The default absolute floors are 1e-6 for label access and 0.01 for batch
effects. Inspect both the absolute floor and the measured repeat noise.

| Status | Meaning |
|---|---|
| `unstable` | Even unchanged controls exceeded a floor. Check state, randomness and numerical precision first. |
| `fail` | The same probe exceeded the mean floor and three times the repeat noise twice. |
| `warn` | A change was localized or did not repeat consistently. Inspect the affected probe. |
| `pass` | No sampled contrast exceeded its limits. |
| `skipped` | No usable comparison. Check the reason. |

Invalid predictions and failed fits raise errors. Keep errors and skips
separate from passes when summarizing results.

## Screen for contamination

This probe looks for a specific type of memorization. A pretrained model
may have seen labeled test rows in their original feature order. Reordering
the columns can then remove an unusual advantage on an individual table.
The [order check](prediction-order.md) measures prediction changes alone.
Here the audit compares **errors** against held-out labels.

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge

def example_splits(seed):
    X, y = make_regression(n_samples=180, n_features=6, noise=10, random_state=seed)
    for split in (1, 2, 3):
        a, b, c, d = train_test_split(X, y, random_state=split)
        yield tk.TabTask(a, c, b, y_query=d)

tables = {f"example-{i}": list(example_splits(i)) for i in range(6)}
screen = tk.audit_contamination(Ridge(), tables, seed=7)
print(screen["flagged"], screen["skipped"])
print(screen["datasets"]["example-0"]["reason"])
```

Use several distinct tables, one estimator configuration and either
classification or regression per call. Use the original feature order and
consistent schemas across splits. Carry out the benchmark's splits first.
Only the scorer reads `y_query`. Specify `categorical_columns` in the
`TabTask` for estimators that accept the argument in `fit`.

For a TFM, configure a single member without feature shifts or other
test-time augmentation when possible. TabKit leaves that choice with the
caller. An estimator that internally sorts columns or averages many column
orders can hide the signal. Recheck any suspect table with the released
configuration. Keep model versions, weights and split IDs with the report.
Use non-sensitive dataset names, since the report includes the names.

1. Screen the first split per table. Fit fresh clones with the published
   order twice, reversed order and three distinct random orders when
   available. A change in log error above 0.03 on identical refits makes
   that table `unstable`. Use 1 − ROC AUC for binary classification, log
   loss for multiclass classification and RMSE for regression.
2. Compare log error ratios relative to the published order. The denominator
   and numerator have a common floor of 0.001 for classification or a
   millionth of the test-target standard deviation for regression, using a
   spread of one for constant targets. Aggregate each order across splits.
   `d_mean` is the mean over alternative orders and `d_low` their lower
   quartile. `rank_p` is the mean tie-adjusted rank of the published order
   divided by the number of orders. It is a rank fraction.
3. Require five usable tables. Use a metric-specific center with five
   tables of that kind, otherwise the pooled center. Scale deviations from
   the median by 1.4826 times the median absolute deviation, floored at 0.03.
   A median of 0.12 or more triggers a warning about the comparison pool.
4. Recheck a table on all supplied splits with up to nine random orders
   when `d_low` reaches 0.25 or when `d_mean` reaches 0.12 and is at least
   three scaled deviations above the center. Inspect `screen` in the
   resulting record to see the original trigger.
5. A `fail` requires at least three distinct test sets, a rank fraction at
   most 0.2, a deviation of at least three, `d_low` at least 0.12 and
   positive lower quartiles on every split. Exact train/test feature
   matches block promotion to failure. Check `overlap_rows` separately.
   Duplicate test sets cannot supply extra confirmations.

A large signal with insufficient confirmation can produce `warn`.
An initial advantage that disappears gets `info`, as do low-power runs
where most tables barely move with order. A single table supplies raw
measurements with a skipped calibration verdict. A narrow table may have
too few orders for the rank cutoff. A failure is a lead for reviewing
pretraining provenance. A curated order can help a legitimate model.
Memorization independent of column order can pass unnoticed.

## Sources

These checks follow TabArena's [certification checks](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/certify/checks.py),
[prediction distances](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/certify/probe.py)
and [contamination audit](https://github.com/autogluon/tabarena/blob/149be1ed1b9bb106bce5395423585945b0de04d4/packages/tabarena/src/tabarena/tools/audit_contamination.py).
TabKit adds frequency perturbations, appended decoys, repeated contrasts
and stricter confirmation requirements. These reports do not issue a
TabArena certificate.

[All extensions](README.md)

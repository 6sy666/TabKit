# Check prediction order

Use `tk.audit_prediction_order` to ask whether the same examples get different
predictions when only their presentation order changes. It accepts a cloneable
probability classifier or point regressor, including a TabKit estimator.
Use a development split and set tolerances before inspecting results.

## Rebuild features from raw rows

Run this example on CPU without downloading weights. To check a TabKit model,
replace `LogisticRegression()` with a [classifier](../inference.md) and keep its
seed fixed.

```python
import tabkit as tk
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True, as_frame=True)
train, query, labels, _ = train_test_split(X, y, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression())
report = tk.audit_prediction_order(model, train, labels, query, seed=7, repeats=2)
print(report["status"])
for axis, runs in report["checks"].items():
    print(axis, max(run["max_abs_change"] for run in runs))
```

Pass raw data and put feature generation inside the pipeline. Each fit gets
a fresh clone, training rows and their corresponding targets. The check disables
scikit-learn pipeline caching on the clone. Fit statistics on training data
only and keep the transform row preserving. External caches, precomputed
features and target leakage inside a custom transformer are outside this check.

Use matching DataFrames or two positional arrays. Named columns align to the
training schema. Mark categorical columns with a categorical dtype. For
estimators that accept `categorical_columns` in `fit`, you can pass column
names for frames or positions for arrays. The check remaps positions when
columns move. Configure positional selectors inside custom pipelines with
care, since the audit cannot rewrite their definitions. The check
rebuilds a positional index before each fit and prediction, so keep meaningful
row attributes in the input columns. It restores query positions even with
duplicate indices. It never takes query labels. Choose disjoint splits first.

## Respect groups and time

- Pass `groups=train_ids` and `query_groups=query_ids` to restrict shuffles
  to rows sharing an ID on each side. A side without IDs shuffles as one group.
  IDs must be complete and aligned with their rows. Estimators declaring
  `groups` in `fit` receive the corresponding training IDs for internal
  splits. Query IDs only restrict shuffles. Singleton groups stay fixed.
- Set `temporal=True` for any ordered task, including a time split with
  timestamps removed or encoded as anonymous numbers. The whole task is
  skipped before fitting. The default `temporal=None` checks both tables and
  their indices for date or time types, common names and date strings such as
  `2024-06-01`. These hints can miss encoded time or flag an unrelated feature.
  Use `temporal=False` only after confirming that the rows are exchangeable.
- The audit holds the split fixed. Use the original chronological evaluation
  for forecasting. A skipped task supplies no evidence of stability.

## Read the report

The audit compares the original fit with unchanged refits before and after
the probes. Each repeat checks training rows, query rows, columns and their
joint permutation when possible. The first draw moves every position in each
non-singleton group and every movable column. Later shuffles can leave some
positions fixed. This takes at most `3 + 4 * repeats` fits. The same column permutation applies
to both tables. Each feature travels with its name and values. For a different
question about the predictive value of features, use
[grouped permutation importance](grouped-permutation-importance.md).

The report includes the protocol and package versions, permutation seed,
tolerances, skipped axes and input missing fractions. The seed controls
shuffles. Set the estimator's own seed separately.

| Field | Interpretation |
| --- | --- |
| `max_abs_change`, `mean_abs_change` | Differences across all probability entries aligned by class, or point predictions in target units |
| `changed_fraction` | Fraction of query rows where any absolute difference exceeds `atol + rtol * abs(original)` |
| `argmax_flip_fraction` | Fraction of rows where the highest probability class changes in the common class order. Null for regression |
| `flagged` | A tolerance violation or an argmax flip, even near a tie |

The report includes `flagged_repeats` per axis. The `flip_only` list marks
axes where winners changed while probabilities stayed within tolerance.
Check such ties before interpreting a change. See [evaluation audits](evaluation-audits.md)
for test-label isolation, batch dependence and the separate comparison of
prediction errors under different column orders.

`stable` means no sampled check fired. `sensitive` means at least one did.
If either `control` or `final_control` fires, `unstable` takes precedence. Investigate
randomness and numerical precision before attributing changes to ordering.
`skipped` includes a reason, such as a time attribute or no movable axis.

For a row alert, inspect cumulative features, implicit row numbers and
context sampling. For a column alert, check positional selectors and model
feature encodings. A model can be order-sensitive by design. An alert alone
cannot establish leakage, and a stable result cannot rule it out.

## Audit a batch

From a repository checkout, run this after the first example. Supply a unique
ID per model and split, a version that identifies the evaluation recipe and
an unused directory. Keep these checks outside [benchmark timing](../../benchmarks/README.md).

```python
from benchmarks.order_audit import run_order_audit

def load_task(name):
    return dict(estimator=model, X=train, y=labels, X_query=query)

summary = run_order_audit(
    ["iris-split-42"], load_task, version="iris-v1", output="results/iris-order", seed=7
)
print(summary["flagged"], summary["failed"])
```

The runner continues after load or prediction errors, writes `order_audit.json`
with task IDs and exception types, then raises if any task failed. It omits raw
rows, individual predictions and exception messages. Use non-sensitive IDs.
The runner leaves failed tasks unfilled, so its score imputation fraction is
zero even on a partial run. The two input missing fractions measure missing
cells before preprocessing. They cannot tell how a model handled those cells.

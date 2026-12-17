# Run extra models on selected rows

Use `predict_adaptive` to reserve expensive models for selected rows. Fit every model on the same input schema. Place the models that should see all rows first. Their [disagreement](ensemble-disagreement.md) determines which rows the remaining models receive.

Routing reduces query work only. Use `predict` or `predict_proba` to run the full ensemble on every row.

## Classification with a fixed batch budget

The examples run on CPU with scikit-learn. For a three-family setup, the
same call works with fitted Causilo-1.5, Kumo-Large and TabPFN-3.5 models
in that order. The third family receives the selected rows.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from tabkit.ensemble import FittedClassifierEnsemble

X, y = load_iris(return_X_y=True, as_frame=True)
X_fit, X_test, y_fit, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
models = [
    LogisticRegression(max_iter=1000).fit(X_fit, y_fit),
    KNeighborsClassifier().fit(X_fit, y_fit),
    ExtraTreesClassifier(random_state=42).fit(X_fit, y_fit),
]
ensemble = FittedClassifierEnsemble(models, weights=[6, 3, 1])
result = ensemble.predict_adaptive(
    X_test, first_stage=2, fraction=0.2, random_state=42
)
print(X_test.index[result.routed])
print(result.classes, result.probabilities[:3])
print(np.mean(result.predictions == y_test.to_numpy()))
```

The first two classifiers produce probabilities on all 30 rows. Six rows
with the highest weighted Jensen-Shannon divergence get the 6/3/1 blend.
The others get the 6/3 blend. Each classifier runs once. The subset keeps
its original order and DataFrame index, including duplicate labels.

## Regression with a score threshold

To let the number of routed rows vary, choose a threshold on a separate
representative batch. Here the cutoff is the 80th percentile of the
first-stage population standard deviation in target units.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor

from tabkit.ensemble import FittedRegressorEnsemble

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
X_fit, X_policy, y_fit, _ = train_test_split(X_train, y_train, random_state=42)
models = [
    Ridge().fit(X_fit, y_fit),
    KNeighborsRegressor().fit(X_fit, y_fit),
    ExtraTreesRegressor(random_state=42).fit(X_fit, y_fit),
]
weights = [6, 3, 1]
pair = FittedRegressorEnsemble(models[:2], weights=weights[:2])
spread = pair.predict_disagreement(X_policy).standard_deviation
cutoff = np.quantile(spread, 0.8)

ensemble = FittedRegressorEnsemble(models, weights=weights)
result = ensemble.predict_adaptive(X_test, first_stage=2, threshold=cutoff)
print(result.routed.sum(), result.predictions[:3])
```

## Selection and outputs

Set `first_stage` to the number of leading models, counting zero-weight entries. Keep at least one model in each group and a positive weight in the first. A single active first-stage model gives every row zero disagreement.

| Policy | Selection |
|---|---|
| `fraction` | Select `round(fraction * len(X))` rows, with half-integers rounded to even. Ties use a seed (default 0). Order and batch composition matter. A one-row request at 0.2 routes no rows. |
| `threshold` | Select scores strictly above a finite nonnegative cutoff. Works for a single row. Recheck the cutoff after changing models or weights. |

Choose one policy. Pass [learned weights](ensemble-weights.md) in model order, including zeros. Each stage renormalizes its active weights. Zero-weight models receive no calls.

`AdaptivePrediction` returns `predictions`, a Boolean `routed` mask and first-stage `disagreement` in input order. Classification reports disagreement in nats and adds `probabilities` and `classes`. Regression reports spread in target units.

Evaluate routing, the first stage and the full blend on held-out data. Measure latency as well as quality. Some models depend on query composition, and small batches can still incur most of the full cost.

[All extensions](README.md)

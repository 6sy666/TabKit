# Measure disagreement across fitted models

Two classifiers can each predict 50% for an outcome. Two others can predict
0% and 100%. With equal weights both pairs produce the same probability,
but only the second pair disagrees. Use `predict_disagreement` to see the
difference and get the ordinary ensemble prediction in the same call.

The members here are the fitted models in a [fitted ensemble](fitted-ensemble.md).
A model with four internal estimators still contributes one prediction.
Weights may be fixed or [learned on a holdout](ensemble-weights.md).
No extra labels or model fitting are required for the diagnostics.

## Classification

Both examples run on CPU with the base package installed. The first selects
the 20% of query rows with the largest disagreement for inspection.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from tabkit.ensemble import FittedClassifierEnsemble

X, y = load_iris(return_X_y=True, as_frame=True)
X_fit, X_query, y_fit, y_query = train_test_split(
    X, y, stratify=y, random_state=42
)
models = [
    LogisticRegression(max_iter=1000).fit(X_fit, y_fit),
    ExtraTreesClassifier(random_state=42).fit(X_fit, y_fit),
]
ensemble = FittedClassifierEnsemble(models, weights=[2, 1])
result = ensemble.predict_disagreement(X_query, return_members=True)

labels = result.classes[result.probabilities.argmax(axis=1)]
review = np.argsort(-result.disagreement, kind="stable")[:round(0.2 * len(X_query))]
print(X_query.index[review], labels[review])
print(result.member_probabilities[review[0]])
print(result.ensemble_entropy[review], result.disagreement[review])
```

For each row, `ClassificationDisagreement` reports entropies in nats.
With probabilities `p_i` and normalized weights `w_i`, the ensemble
distribution is `p = sum(w_i * p_i)`. Entropy uses natural logarithms
with zero contributions for zero probabilities.

| Field | Meaning |
|---|---|
| `classes` | Class order of the first active model |
| `probabilities` | Ordinary ensemble probabilities, shaped (rows, classes) |
| `ensemble_entropy` | Entropy of the mixture, H(p) |
| `mean_member_entropy` | Weighted mean of individual entropies, sum(w_i * H(p_i)) |
| `disagreement` | Weighted Jensen-Shannon divergence, H(p) minus the mean member entropy |
| `member_probabilities` | Optional aligned model outputs, shaped (rows, active models, classes) |

The wrapper normalizes after pooling. For small row-sum deviations from
rounding, the calculation normalizes each member distribution and adjusts
its contribution in proportion to its original row sum. This preserves
the wrapper's pooled probabilities. Member outputs retain the original
values in aligned column order.

## Regression

```python
from sklearn.datasets import load_diabetes
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from tabkit.ensemble import FittedRegressorEnsemble

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_fit, X_query, y_fit, y_query = train_test_split(X, y, random_state=42)
models = [
    Ridge().fit(X_fit, y_fit),
    ExtraTreesRegressor(random_state=42).fit(X_fit, y_fit),
]
ensemble = FittedRegressorEnsemble(models)
result = ensemble.predict_disagreement(X_query)
print(result.mean[:5], result.standard_deviation[:5])
```

`RegressionDisagreement` returns the ordinary prediction in `mean`.
The population `variance` is `sum(w_i * (prediction_i - mean) ** 2)`.
The `standard_deviation` uses the original target units. With
`return_members=True`, `member_predictions` has shape (rows, active models).

## Interpreting the scores

- Both results expose normalized `weights` in positive-weight input order.
  Zero-weight models are skipped. With one active member, spread is zero.
- Each active model predicts once. The optional member arrays default to
  `None`. Keep them disabled for large queries. The summaries are computed
  incrementally without stacking all predictions.
- Agreement can coexist with a confident mistake. To assess error detection,
  compare disagreement against low confidence on held-out labels.
- A regression spread of zero means the models agree on a point prediction.
  It does not measure within-model noise. For coverage guarantees under
  exchangeability, see [conformal prediction](conformal-prediction.md).
- To reserve a third model for selected rows, rank using only the first two.
  See [adaptive inference](adaptive-ensemble.md) for both routing policies.
  Evaluate the selection rule and the actual subset latency separately.
  A smaller query can still incur most of the cost of a full batch.

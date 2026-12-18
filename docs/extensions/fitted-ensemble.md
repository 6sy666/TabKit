# Fitted ensembles

Combine models that already predict the same target. Fit each model once, then change the blend without refitting. Each model contributes one prediction per row, regardless of its internal ensemble size.

## Run the examples

Install the [Quickstart](../quickstart.md#install-tabkit) extras with `python -m pip install 'tfmkit[kumo,lattice]'`. Both examples run on CPU. To try another family, install its [extra](../models.md) and change the model name.

### Classification

On Iris, compare an equal blend with one that gives Kumo-Small twice the weight of Lattice-tiny. Both wrappers use the same fitted classifiers.

```python
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

import tabkit as tk
from tabkit.ensemble import FittedClassifierEnsemble

X, y = load_iris(return_X_y=True, as_frame=True)
X_fit, X_val, y_fit, y_val = train_test_split(X, y, stratify=y, random_state=42)
models = [
    tk.AutoModel.from_name(name, task="classification", device="cpu").fit(X_fit, y_fit)
    for name in ("Kumo-Small", "Lattice-tiny")
]
for weights in (None, [2, 1]):
    ensemble = FittedClassifierEnsemble(models, weights=weights)
    proba = ensemble.predict_proba(X_val)
    print(weights, log_loss(y_val, proba, labels=ensemble.classes_))
```

Classifiers must cover the same labels. TabKit aligns probabilities to the first active model's `classes_`. For ties, `predict` selects the first label in that order.

### Regression

Fit both regressors on the same target scale. The ensemble returns the weighted mean of their point predictions. To combine predictive distributions, use [`mix_distributions`](../predictions.md#sampling-and-mixtures).

```python
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

import tabkit as tk
from tabkit.ensemble import FittedRegressorEnsemble

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_fit, X_val, y_fit, y_val = train_test_split(X, y, random_state=42)
models = [
    tk.AutoModel.from_name(name, task="regression", device="cpu").fit(X_fit, y_fit)
    for name in ("Kumo-Small", "Lattice-tiny")
]
ensemble = FittedRegressorEnsemble(models)
print(mean_absolute_error(y_val, ensemble.predict(X_val)))
```

## Choose members and weights

- Omit `weights` for equal shares, or supply one finite nonnegative weight per model in list order. TabKit normalizes the weights and skips zero-weight models. At least one must be positive.
- To [learn weights](ensemble-weights.md), use separate validation data. Evaluate the chosen blend on untouched test rows.
- `num_estimators` controls the members **inside** a model. Set it before fitting. Changing a positive blend weight leaves the model's inference cost unchanged.
- Each active model receives the same query table in order. Arrays use positional rows. Pandas outputs must preserve the query index. Probability DataFrames need unique class labels as columns.
- Keep all fitted models and caches in memory. Rebuild the wrapper after refitting a member.

Use [`predict_disagreement`](ensemble-disagreement.md) to inspect the spread across models or [`predict_adaptive`](adaptive-ensemble.md) to run extra models only on selected rows.

[All extensions](README.md)

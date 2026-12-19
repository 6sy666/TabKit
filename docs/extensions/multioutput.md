# Multi-output classification and regression

Predict several targets from the same feature table. Pass a two-dimensional
target table with one column per output. Each target gets an independent fit.
Both wrappers keep DataFrame column order in `target_names_` and return
`(rows, outputs)` from `predict`, even for a single output.

| Targets | Wrapper | Additional outputs | Default score |
|---|---|---|---|
| Categorical targets or binary label indicators | `tk.MultiOutputClassifier` | Per-target probabilities and categorical distributions | Fraction of rows with every label correct |
| Numerical targets | `tk.MultiOutputRegressor` | Per-target distributions and tensor predictions when supported | Mean R² across targets |

Run the examples on CPU with the [Kumo extra](../installation.md). TabKit
downloads the classifier and regressor weights on first use.

## Classification

Each target can have its own labels and class count. For multilabel
classification, supply one binary column per label.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tabkit as tk

X = np.random.default_rng(7).normal(size=(160, 4))
Y = pd.DataFrame({
    "direction": np.where(X[:, 0] > 0, "up", "down"),
    "level": np.digitize(X[:, 1] + X[:, 2], [-1, 1]),
})
train, query, targets, truth = train_test_split(X, Y, random_state=7)
base = tk.AutoModel.from_name("Kumo-Small", task="classification", device="cpu")
model = tk.MultiOutputClassifier(base).fit(train, targets)
print(model.predict(query).shape, model.target_names_)
for name, classes, p in zip(model.target_names_, model.classes_, model.predict_proba(query)):
    print(name, classes, p.shape)
direction, level = model.predict_distribution(query)
print(direction.log_prob(truth["direction"]))
print(model.score(query, truth))
model.clear()
```

Column `j` in probability matrix `i` corresponds to `classes_[i][j]`.
The predicted label has the highest probability, with ties going to the
first class. Mixed labels can produce an object array. A target with a
single observed class has one column of ones. Look up the positive label
before indexing a binary probability matrix.

Each target must fit the base classifier's class limit. To run this example
without weights, replace the base with `sklearn.linear_model.LogisticRegression()`.
Other classifiers must be cloneable and expose `fit`, `predict_proba` and
fitted `classes_`. Put any required encoding inside the estimator.

## Regression

Use a TabKit regressor. The following example predicts two numerical
targets on their original scales.

```python
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import tabkit as tk

X, Y = make_regression(n_samples=160, n_features=4, n_targets=2, random_state=7)
train, query, targets, truth = train_test_split(X, Y, random_state=7)
base = tk.AutoModel.from_name("Kumo-Small", task="regression", device="cpu")
model = tk.MultiOutputRegressor(base).fit(train, targets)
print(model.predict(query).shape, model.target_names_)
first, second = model.predict_distribution(query)
print(first.mean[:3], second.mean[:3])
print(model.score(query, truth))
model.clear()
```

Point-only regressors support `predict`. For models with a differentiable
tensor interface, `predict_tensor(X).scores` stacks the point predictions
along the output axis.

## Keep targets and splits separate

- Split rows once for all targets. Pass only training rows to `fit`. Keep
  target columns and features derived from them out of `X`. Fit learned
  transformations inside each training fold.
- Named inputs require matching row indices in order. Keep the fitted
  target order when scoring. Both scores accept optional row weights.
  A joint `TabTensor` with a query suffix is rejected during fitting.
  Arrays carry no split information. The wrappers cannot identify arbitrary
  target proxies, repeated entities or features computed using future data.
- TabKit models use separate contexts for each fitted target. Compatible
  contexts share frozen weights. Memory and prediction time can grow with
  the number of outputs. `predict_distribution` returns a tuple of marginal
  [predictions](../predictions.md) and does not model dependencies between targets.
- Call `clear()` to release contexts. A failed refit preserves the previous
  fit. After changing parameters with `set_params`, fit again.

## References

The interfaces follow scikit-learn's
[MultiOutputClassifier and MultiOutputRegressor](https://github.com/scikit-learn/scikit-learn/blob/f159b78dc59f250cdde8fe391a21f0bc871960ad/sklearn/multioutput.py)
and the [classification and regression example in TabPFN Extensions](https://github.com/PriorLabs/tabpfn-extensions/blob/531017cc4f922aed83437d191b77d9a04c8c7ff0/examples/multioutput/multioutput_prediction.py).
TabKit implements both wrappers with its own prepared contexts and prediction objects.

[All extensions](README.md)

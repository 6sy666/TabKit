# Multi-output classification

Use `tk.MultiOutputClassifier` when a row has several categorical targets.
Each target can have its own labels and class count. For multilabel prediction,
supply one binary column per label. For numerical targets, see
[MultiOutputRegressor](../inference.md#predict-multiple-targets).

## Fit independent targets

This example runs on CPU without downloading weights. Replace the base
classifier with `tk.AutoModel.from_name("Kumo-Small", task="classification")`
to use a TabKit model with the [Kumo extra](../installation.md).

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import tabkit as tk

X = np.random.default_rng(7).normal(size=(160, 4))
Y = pd.DataFrame({
    "direction": np.where(X[:, 0] > 0, "up", "down"),
    "level": np.digitize(X[:, 1] + X[:, 2], [-1, 1]),
})
train, query, targets, truth = train_test_split(X, Y, random_state=7)
model = tk.MultiOutputClassifier(LogisticRegression()).fit(train, targets)
labels = model.predict(query)
probabilities = model.predict_proba(query)
print(labels.shape, model.target_names_)
for name, classes, p in zip(model.target_names_, model.classes_, probabilities):
    print(name, classes, p.shape)
print(model.score(query, truth))
direction, level = model.predict_distribution(query)
print(direction.log_prob(truth["direction"]))
model.clear()
```

## Read the results

- `predict` returns an array of shape `(rows, outputs)` in training column
  order. It uses the highest probability in each output, with ties going to
  the first class. Mixed label types can produce an object array.
- `predict_proba` returns a list of matrices. Column `j` in matrix `i`
  corresponds to `classes_[i][j]`. A target with one observed class has
  one column of ones. Look up the positive label before indexing a binary
  probability matrix.
- `predict_distribution` returns a tuple of marginal
  [classification predictions](../predictions.md). The wrapper fits targets
  independently and does not estimate a joint distribution.
- `score` measures the fraction of rows where **all** targets are correct.
  It accepts optional row weights.

## Keep training rows separate

Split rows before fitting. Pass only training features in `X` and a complete
two-dimensional training label table in `y`. Keep all target columns and
features derived from them out of `X`. A joint `TabTensor` with a query suffix
is rejected. For named tables the row indices must match in order. Arrays
carry no split information, and the wrapper cannot detect arbitrary proxies
for a target. Fit learned transformations inside each training fold.

TabKit models prepare a separate context for each nonconstant target.
Compatible contexts share frozen weights. Each context has its own preprocessing,
support labels and cache, so memory and prediction time can grow with the
number of targets. Each target must fit the base classifier's class limit.
Call `clear()` to release all contexts. A failed refit preserves the previous fit.

Other classifiers must be cloneable and expose `fit`, `predict_proba` and fitted
`classes_`. Each receives a fresh fit with one column of labels. Put any
required encoding inside the estimator. The wrapper forwards `categorical_columns`
to estimators that declare it in `fit`.

## References

The interface follows scikit-learn's
[MultiOutputClassifier](https://github.com/scikit-learn/scikit-learn/blob/f159b78dc59f250cdde8fe391a21f0bc871960ad/sklearn/multioutput.py)
and the [multilabel example in TabPFN Extensions](https://github.com/PriorLabs/tabpfn-extensions/blob/531017cc4f922aed83437d191b77d9a04c8c7ff0/examples/multioutput/multioutput_prediction.py).
TabKit implements the wrapper using its own prepared contexts, class alignment
and prediction objects.

[All extensions](README.md)

# Imbalanced classification

When a small support set leaves too few examples of a rare class, use
`BalancedContext` to give it more room. If you need probabilities on the
original training scale, wrap a classifier with `PriorCorrectionClassifier`.
Both support binary and multiclass labels.

## Choose training rows

Run the examples together on CPU. They use a local dataset and a
scikit-learn classifier. You can substitute a TabKit classifier.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split

import tabkit as tk

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
train, test, labels, truth = train_test_split(
    X, y, stratify=y, random_state=7
)
policy = tk.BalancedContext(128, seed=7)
rows = policy.fit(train, labels).select()
print(labels.iloc[rows].value_counts())
```

With class counts of 4, 30 and 100 and a budget of 24, the selector
keeps the four rare examples and draws ten rows from each other class.
It samples without replacement and returns positions in input order.
Extra slots go to eligible classes in sorted label order. The budget
must cover every class. A budget at least as large as the training table
keeps every row.

For sampling alone, pass `context_selector=policy` to a TabKit classifier.
You can also use `{"kind": "balanced", "size": 128, "seed": 7}`.
Like the [other in-memory selectors](context-tools.md), this policy
requires the training table at fit time. With no explicit policy seed,
native models use the model seed. Standalone selection and the wrapper
below default to zero.

## Restore training priors

```python
base = ExtraTreesClassifier(n_estimators=50, random_state=7)
model = tk.PriorCorrectionClassifier(base, context_selector=policy)
model.fit(train, labels)
np.testing.assert_array_equal(model.context_indices_, rows)
print(model.classes_, model.class_prior_, model.context_prior_)
probabilities = model.predict_proba(test)
np.testing.assert_allclose(probabilities.sum(axis=1), 1)
print(model.score(test, truth))
```

Pass a cloneable classifier with `predict_proba` and fitted `classes_`.
Set the selector only on the wrapper. Each fit selects rows, fits a fresh
clone on those rows and stores it as `estimator_`. Put preprocessing
inside the wrapped pipeline so it sees only the selected support.
For a TabKit classifier you can pass `categorical_columns` to `fit`.

The wrapper accepts `BalancedContext` and `StratifiedContext`. It computes
the actual proportions in the training table and selected context, both
in `classes_` order. For each query, it multiplies each class probability
by `class_prior_ / context_prior_` and normalizes the row to sum to one.
It never estimates priors from queries.

This adjustment assumes selection preserves the feature distribution
within each class and the training proportions represent deployment.
Avoid a second sampler, internal class reweighting or another prior
correction. The wrapper cannot detect all such changes inside a model.
Check probability quality on held-out rows. For binary predictions the
correction preserves score order but may change decisions at a fixed
[threshold](binary-decision-threshold.md).

## Optional SMOTE

Install `tfmkit[smote]` or run `python -m pip install -e '.[smote]'` from
the repository root. The default uses only real rows. To fill a shortfall
in a balanced context, enable oversampling on the wrapper.

```python
augmented = tk.PriorCorrectionClassifier(
    base, tk.BalancedContext(384, seed=7), oversampling="smote", k_neighbors=5
)
augmented.fit(train, labels)
assert len(augmented.context_indices_) + augmented.n_synthetic_ == 384
print(augmented.n_synthetic_, augmented.context_prior_)
```

The total budget is capped at the training row count. With class counts
of 4, 30 and 100 and a budget of 24, the wrapper retains 4, 8 and 8
real rows, then adds four synthetic examples of the first class. It
prefers real rows when distributing any remainder. If the selected counts
already differ by at most one, it keeps the original selection.
`context_indices_` lists only the retained real positions. The correction
uses the proportions after synthesis.

The wrapper uses imbalanced-learn on CPU. It selects SMOTE for numeric
features, SMOTENC for mixed tables and SMOTEN for categorical tables.
Declare integer-coded categories with `categorical_columns`. Numeric
features are standardized using only retained rows for neighbor search.
Synthetic values return to the original scale and can be fractional.
Each oversampled class needs at least two real examples. The neighbor
count is capped at the smallest such class size minus one. Impute missing
values within each training fold before calling the wrapper.

Synthetic examples can change the distribution within a class. Prior
correction cannot undo that change. Compare both settings on untouched
validation rows, especially when probability quality matters.

## Keep validation labels out of sampling

Split the original table before sampling. For [out-of-fold predictions](oof.md),
pass the wrapper itself so every fold computes both priors from its own
training rows. Pass groups for related observations and use a time-aware
split when order matters. Keep a separate test set for final evaluation.
Apply calibration or cross-validation outside the wrapper. An internal
split after synthesis could put an example and its neighbors on opposite
sides of the split. Avoid models that create hidden validation sets.
Group splits can be applied before sampling. If the base classifier
requires training groups, use real rows only because synthetic rows
have no group assignment.

```python
result = tk.oof_predict(model, train, labels, cv=3, random_state=7)
print(result.predictions.shape)
```

## References

TabPFN's [majority downsampling and prior correction](https://github.com/PriorLabs/TabPFN/blob/711dba400013ee4e4a8f5e850c4399f7191882e8/src/tabpfn/downsample_correction.py)
inspired these tools. TabKit allocates a fixed budget across all classes
and uses the realized proportions of one shared support set.

The optional sampler calls [imbalanced-learn's SMOTE implementations](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/0.14.2/imblearn/over_sampling/_smote/base.py).
See its [guide to avoiding leakage](https://imbalanced-learn.org/stable/common_pitfalls.html#data-leakage).

[All extensions](README.md)

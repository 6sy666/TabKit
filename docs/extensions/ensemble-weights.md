# Learn ensemble weights on a holdout

Pass fitted models and separate validation rows to `learn_ensemble_weights`. It calls each model once and optimizes nonnegative weights on CPU. The weights sum to one.

Respect time and group boundaries when splitting data. Use untouched test rows to compare the learned blend with fixed weights.

## Classification with a prior

Both examples use CPU and scikit-learn datasets. This classifier ensemble starts with relative weights of 6, 3 and 1.

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from tabkit.ensemble import FittedClassifierEnsemble, learn_ensemble_weights

X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)
models = [
    LogisticRegression(max_iter=1000),
    ExtraTreesClassifier(random_state=42),
    KNeighborsClassifier(),
]
for model in models:
    model.fit(X_fit, y_fit)

result = learn_ensemble_weights(
    models, X_val, y_val, task="classification",
    prior_weights=[6, 3, 1], regularization="auto",
)
print(result.weights, result.regularization)
print(result.metric, result.uniform_loss, result.prior_loss, result.fitted_loss)

# Optional full refit. Keep model order fixed and build the wrapper afterwards.
for model in models:
    model.fit(X_train, y_train)
for label, weights in [("prior", result.prior_weights), ("learned", result.weights)]:
    clf = FittedClassifierEnsemble(models, weights=weights)
    print(label, log_loss(y_test, clf.predict_proba(X_test), labels=clf.classes_))
```

To use TabKit, replace the `models` list before the first fit with three classifiers from `tk.AutoModel.from_name`. Keep all classes in the fit split and preserve model order when applying the weights. Each classifier keeps its internal aggregation. See [fitted ensembles](fitted-ensemble.md).

## Regression with a fixed penalty

This example keeps the original fitted models and uses an equal prior.

```python
from sklearn.datasets import load_diabetes
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from tabkit.ensemble import FittedRegressorEnsemble, learn_ensemble_weights

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, random_state=42)
models = [Ridge().fit(X_fit, y_fit), ExtraTreesRegressor(random_state=42).fit(X_fit, y_fit)]
result = learn_ensemble_weights(
    models, X_val, y_val, task="regression", regularization=0.01
)
reg = FittedRegressorEnsemble(models, weights=result.weights)
print(result.weights, mean_squared_error(y_test, reg.predict(X_test)))
```

## Choose the penalty and interpret the result

The objective adds `regularization * sum((weights - prior_weights) ** 2)`
to the validation loss. Classification normalizes each probability row and
floors each model's true-class probability at float64 machine epsilon
before mixing. Both optimization and reporting use this convention.
Clipping only the final ensemble probabilities can change the score near zero.

Regression uses point predictions on the original target
scale and divides MSE by the mean individual model MSE for optimization.
This keeps the penalty comparable when target units change.

| Setting | Effect |
|---|---|
| `prior_weights=None` | Use equal shares. Otherwise, supply one finite nonnegative value per model with a positive total. |
| `regularization="auto"` | Use `10 / len(y_val)`. This heuristic gives 0.1 at 100 rows and 0.01 at 1,000 rows. |
| Positive number | Use a fixed penalty. Larger values keep the blend closer to the normalized prior. |
| Zero | Disable the penalty. Identical predictions yield equal weights in this mode. |

A zero prior still allows the model to gain weight. To exclude a model from
validation, leave it out of the list. The fitted wrapper skips prediction
only for zero **final** weights.

`EnsembleWeights` reports the normalized prior, learned weights, resolved
penalty and metric name. Its `uniform_loss`, `prior_loss` and `fitted_loss`
are unpenalized validation log loss or MSE. A prior can trade some fit for
stability. Changing models, preprocessing or data distribution can change
which weights work well. Learn weights again for a new candidate set.

[Prediction and alignment rules](fitted-ensemble.md) · [All extensions](README.md)

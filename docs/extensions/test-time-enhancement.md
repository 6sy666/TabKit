# Enhance classification at prediction time

`tk.EnhancedClassifier` wraps a cloneable classifier with `fit`, `classes_` and
`predict_proba`. It accepts binary and multiclass targets. All three strategies
are opt-in. Ordinary TabKit predictions are unchanged.

**Confidence reuse and prior matching use the whole query batch.** Call
`predict_proba` once per evaluation split. Adding, removing or regrouping rows
can change a prediction. Keep these options off for independent online requests
and report transductive runs separately. Neither option takes query labels.

Prior matching assumes that the batch represents the training class mix.
Avoid it on queues sorted by predicted risk, customer segments, time windows
with drift, or any other batches whose class proportions can differ. It can
change correct decisions even when the probabilities already look confident.
Evaluate the actual batching policy on validation data before enabling it.
For single-row requests the default dead zone does nothing, while exact
matching replaces the prediction with the training prior.

## Compare three strategies on one split

Run this example from a checkout containing the extension. It needs no weights.

```python
import tabkit as tk
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True, as_frame=True)
X["sepal_bin"] = (X["sepal length (cm)"] // 1).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=42
)
base = LogisticRegression(max_iter=1000)
views = ("original", "quantile", "onehot")
reuse = tk.ConfidenceReuse()
for options in [
    {},
    dict(confidence_reuse=reuse),
    dict(views=views),
    dict(prior_matching="deadzone"),
    dict(views=views, confidence_reuse=reuse, prior_matching="deadzone"),
]:
    model = tk.EnhancedClassifier(base, **options)
    model.fit(X_train, y_train, categorical_columns=["sepal_bin"])
    p = model.predict_proba(X_test)
    labels = model.classes_[p.argmax(axis=1)]
    print(options, (labels == y_test).mean(), model.reuse_info_)
```

For a TabKit model, install the relevant [extra](../models.md) and replace
`base` with `tk.AutoModel.from_name("Kumo-Small", task="classification")`.
Use another model name to switch families. The underlying classifier must
accept the data in every selected view. Each clone keeps its own fitted
context. Account for its memory, the expanded feature count and the extra
support rows when selecting a model.

## How the options compose

1. **Views.** Fit one clone per selected view on the original training data.
   `original` keeps every column. `quantile` maps numerical features to normal
   scores using a training-only empirical transform. `onehot` expands categorical
   features with 3–10 observed levels including missingness. Unseen levels
   produce all-zero indicators. Declare numeric category codes explicitly.
   Use DataFrame column names or array column positions. If a view transforms
   no columns, it still receives one vote.
2. **Confidence reuse.** For each query, average the maximum probability of each
   view. Add confident queries to a temporary copy of each view's training
   context using that view's own predicted labels. Predict only the uncertain
   rows again. Blend first and second log probabilities, then normalize. Other
   rows keep their first-pass results at this stage. The original fitted
   estimators remain available for the next request.
3. **Pooling.** Align class columns, take the geometric mean of the view
   probabilities and normalize each row. Logarithms use a probability floor
   of `1e-12`.
4. **Prior matching.** Reweight class columns while keeping row sums at one.
   `"exact"` targets the training class frequencies. `"deadzone"` allows a
   deviation of one expected row per class and skips adjustment inside this
   band. Leave it off if query frequencies may shift. This step can change
   every row, including those skipped by the second pass.

To adjust existing probabilities alone, call
`tk.match_class_prior(p, prior, mode="deadzone")` with positive training
frequencies in the same class order as `p`. Matching uses iterative proportional
fitting with a log-weight optimization step for slow convergence. It raises
if the maximum marginal error exceeds `1e-7`.

## Control the second pass

| Parameter of `tk.ConfidenceReuse` | Default | Behavior |
|---|---:|---|
| `high_threshold` | 0.85 | Inject rows at or above this confidence. |
| `low_threshold` | 0.60 | Recompute rows strictly below this confidence. |
| `blend` | 0.40 | Weight of the second prediction in log space. |
| `max_inject` | 0.5 | Fraction below one, rounded down with a minimum of one for positive fractions, or an integer count. Keep the highest scores first. |
| `min_samples` | 50 | Skip reuse below this many training rows. |
| `gate` | 30000 | Skip reuse at or above this training size. Zero disables the upper limit. |

Zero blend, zero budget or an empty selection skips the refit.
`reuse_info_` records the last request's injected and re-inferred row positions.
After a failed prediction, `reuse_info_` is cleared. Changing parameters with
`set_params` or starting a new fit invalidates the previous fitted state,
including stored support rows. Fit again before predicting.

A tie at the budget boundary favors earlier rows. Set thresholds on development
data only. Incorrect pseudo-labels can amplify errors.

## Relation to Xiaomi-TabLDM

The design draws on [Xiaomi-TabLDM v2's inference enhancements](https://github.com/xiaomi-research/xiaomi-tabldm/blob/13cc68eb5f6053eeda40568790f8d46043a0e9ba/tabldm/v2/_sklearn/enhance.py).
TabKit treats each view's public classifier output as one member. A single
view thus uses the classifier's pooled confidence. The view transforms stay
fixed, while a temporary clone can refit its internal preprocessing on the
augmented context. Xiaomi's native binary implementation can access individual
internal members and freeze their processing. Results can differ. For routing
uncertain rows to additional models without pseudo-labels, see
[adaptive ensembles](adaptive-ensemble.md).

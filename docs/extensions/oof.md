# Out-of-fold predictions, probability calibration and ensembles

Each out-of-fold (OOF) prediction comes from a fresh model fitted without that row.
Use these predictions to train a calibrator or learn ensemble weights. Reserve an
independent test set for measuring the result. These examples run on CPU without
downloading weights.

## Predict held-out rows

```python
import tabkit as tk
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = load_iris(return_X_y=True, as_frame=True)
train, test, labels, truth = train_test_split(
    X, y, stratify=y, test_size=0.25, random_state=17
)
base = LogisticRegression(max_iter=500)
oof = tk.oof_predict(base, train, labels, cv=3, random_state=7, refit=True)
print(oof.predictions.shape, oof.classes, oof.fold_ids)
```

Pass a cloneable classifier with `predict_proba` and `classes_` or a regressor
with one point prediction per row. Specify `task="classification"` or
`task="regression"` if the estimator has no sklearn task tags. A TabKit model
can replace the sklearn estimator, for example
`tk.AutoModel.from_name("Kumo-Small", task="classification")` with its
[model dependencies](../models.md). Supply raw features and put learned
transformations inside the estimator or pipeline. The optional
`categorical_columns` argument goes to models that declare it in `fit`.
Configure other models' categorical encoders independently.

Every fold needs fresh estimators. A normal fitted sklearn template is cloned
without its learned state. Frozen estimators that survive cloning are rejected,
including inside pipelines. Custom clone and fit methods must discard any
previously learned state. Keep all data-dependent preprocessing inside the
fold. After fitting, leave member models and class labels unchanged. Refit
the entire wrapper when changing a member.

- `predictions` follows the input row order. Classification produces one column
  per label in `classes` order. Regression produces a vector and `classes=None`.
- The original estimator stays untouched. `refit=True` returns a separate
  full-data clone as `estimator`. Check its class order before using raw outputs.
- For models with [query embeddings](../predictions.md#query-embeddings), pass
  `return_embeddings=True` to collect a second matrix in `embeddings`. Each
  fold must return the same width. Check that coordinates are comparable across
  fits before combining them as features. Embeddings are disabled by default.

## Calibrate classification probabilities

```python
from sklearn.metrics import log_loss

calibrated = tk.CalibratedClassifier(base, method="temperature", cv=3, random_state=7)
calibrated.fit(train, labels)
print(calibrated.calibrator_.temperature_)
print(log_loss(truth, calibrated.predict_proba(test)))

# Reuse existing predictions without fitting the classifier again.
scale = tk.ProbabilityCalibrator().fit(oof.predictions, labels, classes=oof.classes)
raw = oof.estimator.predict_proba(test)
print(log_loss(truth, scale.transform(raw)))
```

The wrapper learns the mapping from OOF probabilities and applies it to a
full-data refit. With an independent calibration split you can instead pass its
probabilities and labels to `ProbabilityCalibrator.fit`. Include all classes.
Arrays must follow the same class order at fit and transform. Specify `classes`
explicitly for arrays unless columns follow sorted labels. DataFrame column
labels are aligned automatically. The output follows `classes_`.

Four methods are available. `temperature` multiplies log probabilities by a
positive scalar and applies softmax. It preserves the largest class up to ties
and rounding. For binary problems, `method="platt"` also learns an intercept on
the log odds of the second class. Both minimize log loss with scale bounded to
[0.05, 20] and intercept to [−30, 30]. `method="isotonic"` fits one increasing
one-vs-rest isotonic regression per class on the calibration probabilities and
renormalizes each row; a row whose calibrated scores all vanish keeps its input
probabilities. `method="vector"` learns a positive log-probability scale and a
bias per class in `softmax(w * log p + b)`, with the first class bias fixed at
zero, scales bounded to [0.05, 20] and biases to [−30, 30]. The wrapper
`CalibratedClassifier` accepts every method. Isotonic and vector calibration
add more parameters, may change the largest class and need more calibration
rows; compare all methods on independent data by log loss and Brier score
rather than assuming a more flexible map is better. Probabilities are floored
at float64 epsilon before taking logs. Recalibrate after changing the estimator
or the fitting protocol.

## Learn ensemble weights

```python
from sklearn.datasets import load_diabetes
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import Ridge

blend = tk.OOFClassifierEnsemble(
    [base, ExtraTreesClassifier(n_estimators=32, random_state=0)], cv=3
).fit(train, labels)
print(blend.weights_, log_loss(truth, blend.predict_proba(test)))

Xr, yr = load_diabetes(return_X_y=True)
reg = tk.OOFRegressorEnsemble(
    [Ridge(), ExtraTreesRegressor(n_estimators=32, random_state=0)], cv=3
).fit(Xr[:-20], yr[:-20])
print(reg.weights_, reg.predict(Xr[-20:]))
```

Each candidate uses the same folds. The solver uses the
[holdout weighting objective](ensemble-weights.md) with the same
`prior_weights` and `regularization` options. It learns a nonnegative blend
that sums to one. A K-fold run fits each estimator K + 1 times including its
full-data refit. Budget memory for all refitted `estimators_` and the
`oof_predictions_` array, shaped (rows, models, classes) for classification
or (rows, models) for regression. Model order matches the input list.
`weight_result_` reports fitting losses. Learned weights use every OOF target,
so evaluating that blend on the same OOF rows is optimistic. To calibrate a
learned ensemble, reserve a separate calibration set or cross-fit the entire
ensemble in an outer loop.

## Choose folds

An integer `cv` selects shuffled stratified folds for classification and
shuffled ordinary folds for regression. Passing `groups` to `fit` or
`oof_predict` selects GroupKFold for an integer fold count. A custom splitter
or an iterable of positional training and validation pairs can replace the
integer. Groups must be disjoint within each split. All training folds must
include every class. Split seeds control the folds only. Set each member's
own seed for reproducible predictions.

Features, labels, group IDs and Boolean Series masks must agree in index
order whenever indexed. Integer split arrays always refer to positions.
Use the same group or time constraints for any inner model selection.
When an estimator explicitly accepts `groups` in `fit`, it receives only
the training groups for that fold and all groups at the final refit.
This also applies to nested TabKit ensembles and calibrated classifiers.
Choose an inner fold count that fits the groups left in each training split.
For pipelines that require special routing, configure and check the inner
splitter separately. Time constraints still need explicit splitters.

Validation folds must cover each row once. Only `oof_predict` accepts
`allow_partial=True`, for example with a time-series splitter. Uncovered
rows receive `fold_ids == -1` and NaN outputs. Exclude them from downstream
fits and ensure the splitter respects time order and any required gap.

Use the complete result to [review labels or train a student](prediction-tools.md).
For indexed inputs, `index` records the original row order.

## References

- **Out-of-fold predictions and embeddings.** Google Research's TabFM computes
  [classification probabilities](https://github.com/google-research/tabfm/blob/e546c6c5305ca589091d3836947e2a8508b4b0ee/tabfm/src/classifier_and_regressor.py#L3072)
  and [regression predictions](https://github.com/google-research/tabfm/blob/e546c6c5305ca589091d3836947e2a8508b4b0ee/tabfm/src/classifier_and_regressor.py#L3998)
  on held-out folds. Prior Labs' [TabPFN Extensions](https://github.com/PriorLabs/tabpfn-extensions/blob/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/src/tabpfn_extensions/embedding/tabpfn_embedding.py#L30-L41)
  pairs out-of-fold embeddings with a full-data refit. TabKit exposes these
  operations through one interface for cloneable estimators.
- **Probability calibration.** [TabPFN](https://github.com/PriorLabs/TabPFN/blob/711dba400013ee4e4a8f5e850c4399f7191882e8/src/tabpfn/inference_tuning.py#L469)
  tunes temperature on logits. [TabFM](https://github.com/google-research/tabfm/blob/e546c6c5305ca589091d3836947e2a8508b4b0ee/tabfm/src/classifier_and_regressor.py#L3172-L3217)
  supports binary Platt scaling. [TabTune](https://github.com/Lexsi-Labs/TabTune/blob/99dd3c1f5c02672d826c0c1359d0b4e47b089c5c/tabtune/uncertainty/recalibration.py)
  adds per-class isotonic recalibration and [Guo et al. (2017)](https://arxiv.org/abs/1706.04599)-style
  vector scaling. TabKit fits all four methods from probabilities, so callers
  can reuse saved predictions without access to model logits.
- **Ensemble weighting.** [TabFM](https://github.com/google-research/tabfm/blob/e546c6c5305ca589091d3836947e2a8508b4b0ee/tabfm/src/classifier_and_regressor.py#L2650-L2684)
  learns weights for its members from out-of-fold predictions using nonnegative
  least squares. TabKit shares folds across models and reuses its existing
  [weight solver](ensemble-weights.md), adapted from
  [Lattice](https://github.com/hachure-ai/Lattice/blob/d14fd7981e04546da50b53a1909b747dc80945a5/src/lattice/ensemble/ensemble_weights.py).

[All extensions](README.md)

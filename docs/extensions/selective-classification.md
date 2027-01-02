# Selective classification

Use `SelectiveClassifier` when a fitted probability classifier should abstain
on uncertain rows instead of returning every prediction. It keeps the
classifier fixed, scores each row with its largest class probability or the
gap between the two largest probabilities, and accepts rows at or above a
threshold. Supply a manual threshold or calibrate one on separate labeled rows.

## Calibrate on held-out rows

Keep training, calibration and test rows disjoint. The example runs on CPU
without downloads.

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from tabkit.decisions import (
    SelectiveClassifier,
    risk_coverage_curve,
    selective_metrics,
)

X, y = make_classification(
    n_samples=800, n_informative=4, n_redundant=0,
    weights=[0.7, 0.3], random_state=8,
)
X_fit, X_rest, y_fit, y_rest = train_test_split(X, y, stratify=y, random_state=8)
X_cal, X_test, y_cal, y_test = train_test_split(
    X_rest, y_rest, stratify=y_rest, random_state=8,
)
model = LogisticRegression(max_iter=500).fit(X_fit, y_fit)

rule = SelectiveClassifier(model, confidence="confidence")
rule.calibrate(X_cal, y_cal, max_error=0.05, delta=0.1)
print(rule.threshold_, rule.calibration_)

result = rule.predict(X_test)
print(result.labels[:5], result.confidence[:5], result.accepted[:5])
print(selective_metrics(y_test, result.labels, result.accepted))
print(risk_coverage_curve(y_test, result.labels, result.confidence).head())
```

`confidence="confidence"` scores a row by its largest class probability;
`confidence="margin"` uses the difference between the two largest class
probabilities. Both scores lie in [0, 1]. A manual threshold admits scores at
or above it, including ties. `predict` returns a `SelectivePrediction` with
`labels`, `confidence` and Boolean `accepted`; `predict_proba` returns the
wrapped classifier's probabilities in `classes_` order. The classifier is
never modified. Rebuild the wrapper after refitting or changing class order.

## What the calibration guarantees

`calibrate` evaluates a fixed grid of candidate thresholds (21 evenly spaced
values from 0 to 1 by default). Each candidate receives a one-sided exact
Clopper-Pearson upper bound on the error rate among its accepted calibration
rows, with a Bonferroni correction across the grid at level `delta`. The
lowest threshold whose bound is at most `max_error` is selected, maximizing
calibration coverage among qualifying rules. If no threshold qualifies,
`threshold_` is `None` and every future row is rejected. Thresholds that
accept no row or only errors cannot qualify.

If calibration rows and future deployment rows are independent and identically
distributed, and the fitted classifier and candidate grid were fixed without
looking at calibration labels, the selected rule's error rate among accepted
rows is at most `max_error` with probability at least `1 - delta`, in
expectation over the calibration draw. This is a population guarantee, not a
bound for one finite test batch; the realized test error can exceed
`max_error`, especially on small batches. The guarantee does not survive
distribution shift or reuse of training rows for calibration. Scores depend
only on the classifier's probabilities, not calibration labels, so accepted
rows stay exchangeable within a threshold.

`calibration_` stores `threshold`, `n_samples`, `n_accepted`, `n_errors`,
`error_upper_bound` and `coverage` on the calibration rows. The selected
threshold can differ from a manually supplied one.

## Evaluate coverage and risk

`selective_metrics(y_true, predictions, accepted)` returns `sample_count`,
`accepted_count`, `coverage`, `errors` and `risk`, the error rate among
accepted rows. `risk` is `None` when no row is accepted. The acceptance mask
must be one Boolean per row; integer or float masks are rejected.

`risk_coverage_curve(y_true, predictions, confidence, thresholds=None)`
returns a table with columns `threshold`, `accepted`, `coverage`, `errors`
and `risk` at each cutoff. Accepted scores are at or above the threshold.
`risk` is NaN where `accepted` is zero. Pass fixed thresholds before looking
at test labels when choosing a rule; the curve describes the supplied rows.
Use it on held-out rows to compare models or confidence scores, not to choose
a threshold and claim the same rows as evaluation.

## Practical notes

- Keep calibration rows out of model fitting, feature selection and any other
  data-dependent choice before calibration. Calibration labels must cover every
  fitted class. If the model or class order changes, calibrate again on fresh
  held-out rows.
- For multiclass classifiers, both scores are computed from the full
  probability row. Tied top probabilities give a margin of zero.
- `max_error` and `delta` must lie strictly between 0 and 1. Smaller values
  need more calibration rows or fewer accepted rows.
- To evaluate predictions from another classifier or existing arrays, call
  `selective_metrics` and `risk_coverage_curve` directly.

## References

- [TabTune selective classification](https://github.com/Lexsi-Labs/TabTune/blob/99dd3c1f5c02672d826c0c1359d0b4e47b089c5c/tabtune/uncertainty/selective.py)
  uses Learn-then-Test for selective risk control over top-label confidence.
- [Lattice calibrated abstention](https://github.com/hachure-ai/Lattice/blob/9b96ca8f61f70a58a7697852dc9418e6854db2ca/src/lattice/decisions/abstention.py)
  applies one-sided Clopper-Pearson bounds with a grid correction and reports
  accepted labels, confidence and coverage. TabKit follows that grid-bound
  route and adds reusable coverage-risk metrics.

[All extensions](README.md)

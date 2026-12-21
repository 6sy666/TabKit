# Monotone prediction

Use `tk.MonotoneRegressor` to constrain point predictions or
`tk.MonotoneClassifier` to constrain the probability of `classes_[1]`.
For example, a pricing model may require that increasing floor area never
lowers the estimated price when every other input stays fixed.

Choose the directions from domain knowledge. A positive direction allows
flat segments. A constraint describes the model's behavior and does not
establish a causal effect.

## Fit and check a constraint

These examples run on CPU with the base installation. You can substitute a
cloneable TabKit estimator with the same prediction interface.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

import tabkit as tk

rng = np.random.default_rng(7)
X = pd.DataFrame({
    "area": rng.uniform(40, 160, 200),
    "age": rng.uniform(0, 50, 200),
    "distance": rng.uniform(0, 15, 200),
})
price = 3 * X.area - X.age - 2 * X.distance + rng.normal(size=len(X))
reg = tk.MonotoneRegressor(
    ExtraTreesRegressor(random_state=7),
    monotone_constraints={"area": 1, "age": -1},
)
reg.fit(X, price)
query = pd.DataFrame({"area": np.linspace(50, 150, 30), "age": 10, "distance": 4})
assert np.all(np.diff(reg.predict(query)) >= 0)
```

```python
clf = tk.MonotoneClassifier(
    ExtraTreesClassifier(random_state=7),
    monotone_constraints=[1, -1, 0],
)
clf.fit(X, (price > 250).astype(int))
print(clf.classes_)
assert np.all(np.diff(clf.predict_proba(query)[:, 1]) >= 0)
```

Use string column names or zero-based integer positions in a mapping.
A vector follows training column order. Use `1` for nondecreasing,
`-1` for nonincreasing and `0` for unconstrained features.
Provide at least one constraint. Each constrained column must be numeric,
finite and nonconstant during fitting. Declare integer-coded categories
with `categorical_columns` at fit time and leave them unconstrained.
Use the same input format at prediction time.

## How the guarantee works

Each fit clones the estimator and computes a separate grid of training
quantiles for each constrained feature. Fit the wrapper inside each
training fold. The fitted clone is available as `estimator_`, and
`grids_` maps feature positions to the distinct knots.

For a query, the wrapper fixes every constrained feature at the middle
knot of its grid. It varies one feature at a time while holding the free
features at their query values. It applies isotonic regression to the
resulting scores in the requested direction and interpolates linearly
between knots. Values beyond the training range use the nearest endpoint.
Binary scores are log odds of the second class, with probabilities clipped
to `[1e-12, 1 - 1e-12]` before conversion.

With one constraint the interpolated curve gives the score directly.
With several, the wrapper adds each curve's change from its reference
value to the base score at the shared reference. Changing one constrained
coordinate only changes its own monotone term. The inverse logit preserves
that ordering for binary probabilities.

The guarantee assumes deterministic, row-independent base scores and
fixed remaining features. Models that use other query rows, stochastic
inference or batch-dependent numerical kernels can produce differences
across calls. Check the deployed batch settings and precision. These
wrappers support binary probabilities and single-target point predictions.
Interactions between constrained features are omitted, which can reduce
accuracy. Check both quality and the frequency of flat predictions.

## Inference cost

The default `grid_size=9` requests nine knots per constrained feature.
Repeated quantiles collapse to one knot. Inspect `grids_` for gaps on
discrete or skewed columns. Choose the grid size on validation data.

A batch of unique reference rows requires up to
`1 + n_constraints * (grid_size - 1)` base scores per row.
Repeated reference rows within one call share their curves.
`batch_size=128` limits the number of reference rows per batch.
Reduce it to lower peak inference memory.

## References

The reference-row approach is inspired by the
[TabPFN Extensions monotone wrappers](https://github.com/PriorLabs/tabpfn-extensions/blob/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/src/tabpfn_extensions/monotone/monotone.py).
That implementation uses conditional reference values and constrained
splines. TabKit uses fixed training grid anchors and scikit-learn's
isotonic regression with piecewise linear interpolation.

[All extensions](README.md)

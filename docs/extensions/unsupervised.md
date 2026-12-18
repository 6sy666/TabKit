# Unsupervised learning with column predictors

Use `UnsupervisedModel` to fill missing values, generate rows or score outliers. For a single target and a fixed set of observed columns, see [conditional prediction](conditional-prediction.md).

Fit only on reference rows. Each column predictor uses rows where its target is observed. TabKit can reuse frozen weights through `TabConditionalPredictor`. External scikit-learn estimators use fresh clones. Each column order can require one fit per column.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from tabkit.unsupervised import UnsupervisedModel, simple_impute

train = pd.DataFrame({
    "size": [1., 2., 3., 6., 7., 8.],
    "group": ["a", "a", "a", "b", "b", "b"],
    "price": [2., 4., 6., 12., 14., 16.],
})
query = pd.DataFrame({"size": [2., 7.], "group": [None, "b"], "price": [np.nan, 15.]})
clf, reg = LogisticRegression(), Ridge()
model = UnsupervisedModel(clf, reg, random_state=42).fit(train)
filled = model.impute(query)
print(filled, model.outliers(filled))
print(model.generate_synthetic_data(5))
dag = {0: [], 1: [0], 2: [0, 1]}
print(model.generate_synthetic_data(5, dag=dag))
print(model.impute(query, sample=True, dag=dag))
print(simple_impute(train.replace(6., np.nan), classifier=clf, regressor=reg))
```

For native models use `tk.AutoModel.from_name("Kumo-Small", task=task,
num_estimators=1)` with `task="classification"` and `task="regression"`.
Install the Kumo extra first. Choose a classifier that supports the feature's
cardinality. String and Boolean columns are inferred. List integer-coded
categories in `categorical_features` by zero-based position. Categories are
encoded in reference order. Encode nominal predictors appropriately if your
model treats those codes as ordered numbers. Unknown categories are rejected.

- `simple_impute` uses the same table for fitting and filling. For evaluation,
  fit on training data only. Missing predictors start at the training median
  or mode. Imputation visits missing columns once and uses the other columns,
  including earlier fills. Use `sample=True` for a stochastic draw.
- Generation starts with an empirical marginal and conditions subsequent
  columns on earlier samples. A DAG maps **every** column position to its
  parent list, including empty lists for roots. With a DAG, only direct parents
  enter each conditional. A supplied graph specifies a factorization and
  provides no evidence for causal effects.
- `outliers` scores complete rows by the log of the mean density over random
  column orders. Lower scores indicate more unusual rows. A fixed DAG uses
  one order. Categorical scores use probability mass, numerical roots use a
  Gaussian approximation and native distribution heads use their densities.
  Point regressors use a Gaussian with a residual scale estimated in-sample,
  which can be overconfident. Compare scores within one fitted table only.
- Set a different random seed for a new draw. Fit stochastic base estimators
  with their own seeds. Generated data can repeat training values and offers
  no privacy guarantee. Review ranges and domain constraints before use.

Numeric values in mixed object arrays are inferred from the observed
entries. Imputation preserves observed values, including integer
identifiers. Internal numeric predictors still use float64. Exclude
identifiers from predictors or explicitly mark them as categorical when
appropriate.

[All extensions](README.md)

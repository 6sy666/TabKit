# Conditional prediction

`TabConditionalPredictor` treats one column as the target and fits on rows where
that target is observed. Select the other columns with `given`. Keep evaluation
rows out of the reference table, even when you plan to hide the target at query time.

## Predict two columns on Wine

Install the [Kumo extra](README.md#run-the-examples) and run this example on CPU.
The classifier predicts the cultivar and the regressor estimates color intensity.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

wine = load_wine(as_frame=True)
data = wine.data.assign(cultivar=wine.target_names[wine.target])
reference, test = train_test_split(data, test_size=12, random_state=42, stratify=data.cultivar)
table = tk.TabConditionalPredictor.from_name("Kumo-Small", reference, device="cpu")
observed = test[["alcohol", "malic_acid", "cultivar"]]

features = ["alcohol", "malic_acid"]
classes = table.predict_distribution(observed, target="cultivar", given=features)
print(classes.labels, classes.log_prob(test.cultivar))

a = table.predict_distribution(observed, target="color_intensity", given=features)
b = table.predict_distribution(observed, target="color_intensity", given=["alcohol", "cultivar"])
pool = tk.mix_distributions([a, b], weights=[0.5, 0.5])
print(pool.mean(), pool.sample(5, random_state=42).shape)  # Five draws for each of 12 rows.
```

## Inputs and outputs

- Named queries need only the conditioning columns. For an array, use the
  reference column order and width. Supply at least one conditioning column.
- By default, nonnumeric and boolean targets use classification. If you specify
  `categorical_columns`, include all categorical columns, including integer codes.
- Use `predict` for labels or point estimates. Check
  `tk.model_info(name)["estimator"]["distribution_tasks"]` before requesting a predictive distribution.
  Unknown class labels have log probability `-inf`. Numerical log densities depend
  on the target units, so compare scores within the same target.
- Mix predictions for the same target and query row order. Class probabilities
  align by label. Numerical mixtures retain the individual distributions.
  Samples have shape `(draws, rows)`.

## Reuse a context

When the target and conditioning columns stay fixed, prepare the context once and reuse it for later batches. Continue with the Wine data above.

```python
cached = tk.TabConditionalPredictor.from_name("Kumo-Small", reference, cache_context=True, device="cpu")
with cached.prepare_context("color_intensity", given=features) as ctx:
    first = ctx.predict(test[features].iloc[:5])
    second = ctx.predict(test[features].iloc[5:])
```

For details on weighting, quantiles and temperature, see [sampling and mixtures](../predictions.md#sampling-and-mixtures).

[Runnable example](../../examples/conditional.py) | [Extensions](README.md)

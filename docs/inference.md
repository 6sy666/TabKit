# Predict on a table

Use `tk.AutoModel.from_name` to select a [model and task](models.md). Run `python -m pip install -e '.[kumo]'` from the repository root for this example. The first fit downloads the weights if needed.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import tabkit as tk

X, y = load_wine(return_X_y=True, as_frame=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=42)

model = tk.AutoModel.from_name("Kumo-Small", task="classification")
model.fit(X_train, y_train)
print(model.predict(X_val.head()))
print(model.classes_, model.predict_proba(X_val.head()))
```

`fit` prepares the labeled rows for in-context learning and keeps the weights fixed. Reuse the fitted model for more queries or [save it](checkpoints.md). To switch models, install the corresponding extra and change the name. To update weights, see [fine-tuning](finetuning.md).

## Weights and inputs

- **Features.** Pass a DataFrame, array or [TableTensor](pytorch.md#table-tensors-and-representations). Keep the target separate. DataFrames need unique column names. TabKit aligns named columns to the training order and reads arrays by position. Mark integer-coded categories with `fit(X, y, categorical_columns=["city"])`.
- **Classification.** `predict` returns the original labels. The columns of `predict_proba` follow `model.classes_`.
- **Regression.** Set `task="regression"` for a numerical target. `predict` returns a vector in the original units. [Check distribution support](models.md#find-a-model) for quantiles and intervals.

For local weights, pass `weights=path` to `from_name`. Check the [family notes](models.md#checkpoint-notes) for file names, task-specific weights and access requirements. Supported Hub models accept `weights=tk.HubWeights(revision=..., cache_dir=..., local_files_only=True)` for a cached revision.

## Choose the context

Pass `context_selector` to select the **support set** once, before fitting shared feature and target transforms. This replaces the family's table-level sampling. Internal retrieval or subsampling may still apply.

```python
selector = tk.StratifiedContext(size=96, seed=7)
model = tk.AutoModel.from_name("Kumo-Small", task="classification", context_selector=selector)
model.fit(X_train, y_train)
print(model.context_indices_[:10], model.inference_info()["context_rows"])
probabilities = model.predict_proba(X_val)
```

| Selector | Behavior |
|---|---|
| `RandomContext(size, seed=None)` | Samples without replacement and preserves input order. Defaults to the model seed. |
| `StratifiedContext(size, seed=None)` | Allocates rows in proportion to class frequencies, with at least one per class. Raises if the budget is too small. |
| `IndexContext([5, 1, 8])` | Takes unique zero-based positions in the order given. |
| `RecentContext(size, time_column=None)` | Takes the last rows. With a time column, sorts stably by time first and keeps that column. Missing times are invalid. |

`size` caps the row count. Replay the same selection with `tk.IndexContext(model.context_indices_)`. Positions refer to the table passed to `fit`, regardless of its index labels. For time series, exclude future rows before calling `fit`.

### Choose support per query

Use `predict_with_context` on a model without a fixed `context_selector`. Each distinct ordered set of neighbors gets a temporary fit. The original fit stays available. Set `return_indices=True` to inspect the selection.

```python
model = tk.AutoModel.from_name("Kumo-Small", task="classification")
task = tk.TabularTask(X_train, y_train, X_val.head(3))
prediction, rows = model.predict_with_context(
    task, selector=tk.NearestContext(size=16), return_indices=True
)
print(prediction.labels)
print(X_train.iloc[list(rows[0])])  # Context for the first query
```

`NearestContext` standardizes finite numerical features using support rows. Ties favor earlier rows. Classification returns a `ClassificationPrediction` in training class order, with probability one for a single-class neighborhood. Regression returns a vector of point predictions.

### Custom selectors

Pass a callable with the appropriate signature. Return distinct training positions and leave the inputs unchanged.

| Selection | Signature | Labels and output |
|---|---|---|
| Once per fit | `select(X, y, *, task, seed)` | Encoded class labels. Return one vector of positions. |
| Per query | `select(X, y, X_query, *, task, seed)` | Original support labels and aligned query features. Return one sequence of positions per query. |

Built-in selectors can be saved with a recipe. Supply custom callables in each process.

## Predict multiple targets

Use `MultiOutputRegressor` for several numerical targets. To predict different columns from a reference table, see [conditional prediction](predictions.md#conditional-prediction).

```python
from sklearn.datasets import make_regression

X, Y = make_regression(n_samples=100, n_features=5, n_targets=2, random_state=0)
base = tk.AutoModel.from_name("Kumo-Small", task="regression")
model = tk.MultiOutputRegressor(base).fit(X[:80], Y[:80])
print(model.predict(X[80:]).shape)  # (20, 2)
first, second = model.predict_distribution(X[80:])
model.clear()
```

Each target has separate preprocessing, support labels and cache. Compatible models share frozen weights. The wrapper returns marginal distributions, keeps DataFrame target order in `target_names_` and supports `predict_tensor(X).scores` when the base estimator does.

## Inspect and edit a recipe

`model.recipe` describes processing and execution before loading weights. After fitting, `recipe.execution["fitted"]` includes table-specific decisions. Use `replace` to create a new recipe and `build` for an unfitted estimator.

```python
base = tk.AutoModel.from_name("Lattice", task="classification").recipe
trial = base.replace(lattice_views={"max_features": 256}, postprocessing={"temperature": 1.1})
print(base.diff(trial))
clf = trial.build()
```

Kumo accepts `max_features` and `feature_shuffle` directly. Lattice uses `lattice_views` for transforms, column limits and categorical expansion. Switching to shared preprocessing can require `allow_path_change=True`. See [processing recipes](processing.md) for numerical views and output settings.

## Using scikit-learn

Estimators support `clone`, `Pipeline` and `GridSearchCV`. `score` returns accuracy or R². `set_params` clears the fitted state. Predicting before fitting raises `NotFittedError`. Fit separately in each fold. Start with `n_jobs=1` for searches on one GPU.

## Reproduce an experiment

- Record the split, seed, member count and [recipe](checkpoints.md). Inspect `model.inference_info()` after fitting. [Benchmarks](../benchmarks/README.md) can differ in [cache placement](runtime.md#cache-contents-and-placement), operator defaults and validation procedures.
- Allow for rounding when changing batch size or query order. Use `query_batch_size=1` to debug independent rows. Set `PYTHONHASHSEED=0` before launching Python for reproducible set iteration in TabICL and TabSwift.
- For estimator CPU threads, `n_jobs=None` preserves PyTorch's setting, a positive value caps it and `-1` uses available CPUs. Nested calls restore the outer budget. Use the same limits for concurrent calls in one process.

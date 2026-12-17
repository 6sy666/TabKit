# TabKit

[TabKit](https://github.com/LAMDA-Tabular/TabKit) provides native PyTorch implementations of tabular foundation models. Use the same interface to fit a classifier or regressor, compare models, fine-tune a checkpoint or pretrain a new architecture.

## Installation

Use Python 3.12+ and PyTorch 2.9+. Install `tfmkit` and import it as `tabkit`.

```bash
python -m pip install tfmkit
python -m tabkit list-models
```

## Classify Iris flowers with Kumo-Small

Install the Kumo extra to download the weights on first use.

```bash
python -m pip install 'tfmkit[kumo]'
```

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

import tabkit as tk

X, y = load_iris(as_frame=True, return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
model = tk.AutoModel.from_name("Kumo-Small", task="classification")
model.fit(X_train, y_train)
print((model.predict(X_test) == y_test).mean())
```

See the [model catalog](https://github.com/LAMDA-Tabular/TabKit/blob/main/docs/models.md) for model extras and checkpoint requirements. The [documentation](https://github.com/LAMDA-Tabular/TabKit/tree/main/docs) covers inference, training and evaluation. The [examples](https://github.com/LAMDA-Tabular/TabKit/tree/main/examples) run from a source checkout.

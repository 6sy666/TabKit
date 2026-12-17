# TabEBM

Generate a small batch of numerical rows per class. Split off evaluation data
first. Fit the generator only on training rows and evaluate augmentation on
untouched data. Samples start near real rows and may reproduce them. This
procedure gives no privacy guarantee.

## Offline example

This small differentiable centroid classifier illustrates the adapter contract.
Use a fitted clone's raw binary logits. Softmax probabilities discard the
common logit offset needed to compute the energy.

```python
import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.datasets import load_iris
from tabkit.tabebm import TabEBM

class Centroid(BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.means = torch.tensor(np.stack([X[y == c].mean(0) for c in self.classes_]))
        return self

    def predict_logits_tensor(self, query):
        return -(query[:, None] - self.means).square().sum(-1)

X, y = load_iris(return_X_y=True)
samples = TabEBM(Centroid()).generate(X, y, num_samples=8, sgld_steps=5, seed=42)
print({label: rows.shape for label, rows in samples.items()})
X_aug = np.vstack([X, *samples.values()])
y_aug = np.concatenate([y, *[np.repeat(k, len(v)) for k, v in samples.items()]])
```

## Native classifiers

With the Kumo extra installed and weights available, replace `Centroid()`
with `tk.AutoModel.from_name("Kumo-Small", task="classification",
num_estimators=1, device="cpu")` after `import tabkit as tk`.
The sampler calls `predict_logits_tensor(query)`, which is equivalent to
`predict_tensor(query, return_logits=True).logits` for native estimators.
Kumo-Small and TabICLv2 support this with their default numerical settings.
For TabFM, also pass
`forward_numerics="sdm"` when constructing the estimator. Other models need
a compatible raw logit path. Run outside PyTorch inference mode.

The generator standardizes the table, clones one classifier at a time and
fits it to the current class versus synthetic corner points. Each step follows
the negative gradient of the energy `-logsumexp(logits)` and adds Gaussian
noise in standardized coordinates. Multiple members use their mean aligned
logits. Choose a smaller step if samples drift. Outputs use the original
feature scale and label keys. Constant features stay fixed. Categorical
features, missing values and domain constraints require separate handling.
Set the base estimator's own seed as well as the sampler seed for repeatability.

Use consistent label types. The generator rejects label conversions that
merge distinct classes. A custom adapter must keep its logits connected to
the query tensor throughout the forward pass.

[All extensions](README.md)

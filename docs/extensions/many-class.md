# Many-class classification

Use `ManyClassClassifier` when a classifier has a fixed class limit and exposes `predict_proba`. The wrapper fits clones on smaller label sets. Some TabKit families already handle many classes internally. Use their default fit unless you need to control the code size and redundancy.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from tabkit.many_class import ManyClassClassifier

X, y = load_digits(return_X_y=True)
X_fit, X_test, y_fit, y_test = train_test_split(X, y, stratify=y, random_state=42)
model = ManyClassClassifier(
    DecisionTreeClassifier(random_state=0),
    alphabet_size=4, n_estimators_redundancy=2, random_state=42,
).fit(X_fit, y_fit)
print(model.codebook_.shape, model.score(X_test, y_test))
print(model.classes_, model.predict_proba(X_test[:2]))
```

Replace the tree with an unfitted `tk.AutoModel.from_name("Kumo-Small",
task="classification", num_estimators=1)` after importing
`tabkit as tk` and installing the Kumo extra. The default `alphabet_size="auto"`
uses the estimator's declared `class_capacity`, falling back to 10 when
unknown. Inspect `alphabet_size_` after fitting. Set an explicit integer
for a checkpoint with a different class count.

For K classes and capacity B, K ≤ B uses one model. Otherwise each repetition
fits ceil(log base B of K) clones, one per digit. Each column of `codebook_`
identifies one original label in `classes_` order. Every repetition separates
all classes. The normalized geometric mean of the assigned symbol probabilities
is a decoding score and may need calibration. All fitted models stay in memory.
Use the same feature columns in the same order at prediction time.

Use labels that can share one NumPy dtype without changing their values. The
wrapper rejects lossy conversions such as mixing the integer 1 with the
string `"1"`.

[All extensions](README.md)

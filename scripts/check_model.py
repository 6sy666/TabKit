"""Exercise one catalog entry on a held-out mixed-type table using its real backend."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tabkit import (
    AutoModelForTabularClassification,
    AutoModelForTabularRegression,
)


def check_model(name, task, options):
    rng = np.random.default_rng(481)
    x = pd.DataFrame(rng.normal(size=(160, 5)), columns=list("abcde"))
    x["group"] = np.resize(["north", "south", "east", "west"], len(x))
    signal = x["a"] + x["b"] / 3 + (x["group"] == "north") / 4
    split = 128
    train, query = x.iloc[:split].copy(), x.iloc[split : split + 7].copy()
    query.loc[query.index[0], "group"] = "unseen"
    query = query[train.columns[::-1]]
    if task == "classification":
        y = np.asarray(["red", "green", "blue"])[np.digitize(signal, [-0.4, 0.4])]
        model = AutoModelForTabularClassification.from_name(name, **options)
        model.fit(train, y[:split])
        probs = model.predict_proba(query)
        assert probs.shape == (len(query), 3) and np.isfinite(probs).all()
        assert np.min(probs) >= -1e-5 and np.max(probs) <= 1 + 1e-5
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=2e-3)
        np.testing.assert_array_equal(model.classes_, np.unique(y[:split]))
        labels = np.asarray(model.predict(query))
        assert labels.shape == (len(query),) and np.isin(labels, model.classes_).all()
        return {
            "rows": len(query),
            "classes": model.classes_.tolist(),
            "first_row": probs[0].tolist(),
        }
    model = AutoModelForTabularRegression.from_name(name, **options)
    pred = model.fit(train, signal.iloc[:split]).predict(query)
    assert pred.shape == (len(query),) and np.isfinite(pred).all()
    return {"rows": len(query), "first_prediction": float(pred[0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("task", choices=["classification", "regression"])
    parser.add_argument(
        "--options", default="{}", help="Model constructor options as a JSON object"
    )
    parser.add_argument(
        "--output", type=Path, help="Optional path to the JSON prediction summary"
    )
    args = parser.parse_args()
    result = check_model(args.name, args.task, json.loads(args.options))
    payload = json.dumps(
        {"name": args.name, "task": args.task, **result}, ensure_ascii=False
    )
    if args.output:
        args.output.write_text(payload + "\n")
    print(payload)

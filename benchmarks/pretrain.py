"""Five-fold learning curves on fixed tables, following the modded-nanoTabPFN protocol."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

import tabkit as tk

# OpenML task selection from modded-nanotabpfn, revision 17c3642.
TASKS = {
    "classification": (
        363613, 363614, 363616, 363618, 363619, 363620, 363621, 363623, 363624, 363626,
        363627, 363628, 363629, 363630, 363632, 363671, 363673, 363674, 363676, 363677,
        363679, 363681, 363682, 363683, 363684, 363685, 363689, 363691, 363694, 363696,
        363699, 363700, 363702, 363704, 363706, 363707, 363711, 363712,
    ),
    "regression": (
        363612, 363615, 363625, 363631, 363672, 363675, 363678, 363686, 363693, 363697,
        363698, 363705, 363708,
    ),
}  # fmt: skip


def transfer_split(task):
    """Keep the last quarter separate for the reloaded checkpoint."""
    classification = task == "classification"
    dataset = load_breast_cancer if classification else load_diabetes
    x, y = dataset(return_X_y=True)
    return train_test_split(x, y, stratify=y if classification else None, random_state=42)


def datasets(task, suite):
    if suite == "local":
        x, _, y, _ = transfer_split(task)
        name = "breast_cancer" if task == "classification" else "diabetes"
        yield name, pd.DataFrame(x), y
        return

    try:
        import openml
    except ImportError as exc:
        raise ImportError("Install 'tabkit[pretrain]' to evaluate on OpenML") from exc
    for task_id in TASKS[task]:
        spec = openml.tasks.get_task(task_id, download_splits=False)
        dataset = spec.get_dataset(download_data=False)
        x, y, _, _ = dataset.get_data(target=spec.target_name, dataset_format="dataframe")
        yield f"{task_id}-{dataset.name}", x, np.asarray(y)


def _encode(train, query):
    """Determine types, levels, imputations and constant columns on support only."""
    train = train.loc[:, train.nunique() > 1]
    query = query[train.columns]
    numeric = train.apply(pd.to_numeric, errors="coerce")
    numerical = train.count() == numeric.count()
    parts = []
    if numerical.any():
        a = numeric.loc[:, numerical].to_numpy(dtype=float, na_value=np.nan)
        b = (
            query.loc[:, numerical]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float, na_value=np.nan)
        )
        imputer = SimpleImputer(strategy="mean").fit(a)
        parts.append((imputer.transform(a), imputer.transform(b)))
    if (~numerical).any():
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        a = encoder.fit_transform(train.loc[:, ~numerical])
        b = encoder.transform(query.loc[:, ~numerical])
        imputer = SimpleImputer(strategy="most_frequent").fit(a)
        parts.append((imputer.transform(a), imputer.transform(b)))
    if not parts:
        raise ValueError("No nonconstant features on this fold's support rows")
    return tuple(np.column_stack(columns) for columns in zip(*parts, strict=True))


def folds(x, y, task, seed):
    classification = task == "classification"
    if x.shape[1] > 100:
        x = x.iloc[:, np.random.default_rng(seed).choice(x.shape[1], 100, replace=False)]
    if len(x) > 1000:
        _, x, _, y = train_test_split(
            x, y, test_size=1000, stratify=y if classification else None, random_state=seed
        )
    splitter = StratifiedKFold if classification else KFold
    for train, query in splitter(5, shuffle=True, random_state=seed).split(x, y):
        support, features = _encode(x.iloc[train], x.iloc[query])
        labels, truth = y[train], y[query]
        if classification:
            encoder = LabelEncoder().fit(labels)
            labels, truth = encoder.transform(labels), encoder.transform(truth)
        yield tk.TabularTask(support, labels, features), truth


def _scores(task, target, predictions):
    y = np.concatenate(target)
    pred = np.concatenate(predictions)
    if task == "classification":
        if pred.shape[1] == 2:
            pred = pred[:, 1]
        return {"roc_auc": float(roc_auc_score(y, pred, multi_class="ovr"))}
    return {
        "r2": float(r2_score(y, pred)),
        "nrmse": float(np.sqrt(np.mean((y - pred) ** 2)) / np.std(y)),
    }


@dataclass
class EvaluationTable:
    name: str
    splits: list
    baseline: dict

    @classmethod
    def prepare(cls, name, x, y, task, seed):
        splits = list(folds(x, np.asarray(y), task, seed))
        classification = task == "classification"
        estimator = RandomForestClassifier if classification else RandomForestRegressor
        predictions = []
        for split, _ in splits:
            forest = estimator(n_estimators=100, random_state=seed, n_jobs=1)
            forest.fit(split.x_context, split.y_context)
            predict = forest.predict_proba if classification else forest.predict
            predictions.append(predict(split.x_query))
        baseline = _scores(task, [y for _, y in splits], predictions)
        return cls(name, splits, baseline)

    def score(self, head):
        predictions = []
        for split, _ in self.splits:
            output = head.predict(split)
            if head.task == "classification":
                # Probability columns must follow the encoded classes 0, ..., C-1.
                predictions.append(output.probabilities[:, np.argsort(output.classes)])
            else:
                predictions.append(output if isinstance(output, np.ndarray) else output.mean)
        return _scores(head.task, [y for _, y in self.splits], predictions)


class ForestBenchmark(tk.TrainerCallback):
    """Fit each forest once and evaluate successive weights on the same folds."""

    def __init__(self, task, suite, output, seed=11):
        self.tables = [
            EvaluationTable.prepare(name, x, y, task, seed) for name, x, y in datasets(task, suite)
        ]
        self.output = output
        self.rows = []

    def on_evaluate(self, args, state, control, *, model, metrics, **kwargs):
        metrics.update(self(model, state.global_step))

    def state_dict(self):
        return {"rows": self.rows}

    def load_state_dict(self, state):
        self.rows = state["rows"]

    def __call__(self, head, step):
        rows = []
        for table in self.tables:
            scores = table.score(head)
            row = {"step": step, "dataset": table.name}
            for metric, value in scores.items():
                row[f"model/{metric}"] = value
                row[f"rf/{metric}"] = table.baseline[metric]
                row[f"gap/{metric}"] = value - table.baseline[metric]
            rows.append(row)

        means = pd.DataFrame(rows).drop(columns=["dataset", "step"]).mean(skipna=False)
        if not np.isfinite(means).all():
            raise FloatingPointError("Non-finite cross-validation metric")
        self.rows.extend(rows)
        self.output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(self.output / "evaluation.csv", index=False)
        summary = " | ".join(f"{key} {value:.5f}" for key, value in means.items())
        print(f"step {step} | {len(rows)} datasets | {summary}", flush=True)
        return means.to_dict()

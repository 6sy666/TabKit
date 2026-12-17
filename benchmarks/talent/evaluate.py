"""Compare native scores on matched datasets, optionally with TALENT's published tables."""

import argparse
from pathlib import Path

import pandas as pd

TABLES = {"binclass": "cls_bin.md", "multiclass": "cls_multi.md", "regression": "regression.md"}


def _baselines(path, datasets):
    # The Markdown tables store "mean+std" with optional emphasis on the top scores.
    table = pd.read_csv(path, sep=r"\s*\|\s*", engine="python", skiprows=[1], index_col="Dataset")
    selected = table.loc[datasets].dropna(axis=1, how="all")
    means = selected.apply(
        lambda column: pd.to_numeric(
            column.astype(str).str.strip("*").str.split("+", regex=False).str[0], errors="coerce"
        )
    )
    return means.dropna(axis=1)


def average_ranks(scores, official_results=None):
    """Retain all shared datasets and compare only complete baselines per task."""
    models = scores["model"].unique()
    tables = []
    for task, group in scores.groupby("task"):
        values = group.pivot(index="dataset", columns="model", values="score")
        common = values.reindex(columns=models).dropna()
        if common.empty:
            raise ValueError(f"No shared {task} datasets across the selected models")
        if official_results is not None:
            reference = _baselines(official_results / TABLES[task], common.index)
            # Match the four decimals available for the published scores.
            common = pd.concat([common.round(4), reference], axis=1, verify_integrity=True)
        ranks = common.rank(axis=1, ascending=task == "regression").mean().sort_values()
        tables.append(
            pd.DataFrame(
                {
                    "task": task,
                    "model": ranks.index,
                    "average_rank": ranks.to_numpy(),
                    "compared_datasets": len(common),
                    "compared_models": len(ranks),
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, nargs="+", help="One run directory or scores.csv per model")
    parser.add_argument("--official-results", type=Path, help="Local TALENT/results directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    paths = [path / "scores.csv" if path.is_dir() else path for path in args.scores]
    scores = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if "benchmark" in scores and not scores["benchmark"].dropna().eq("talent").all():
        parser.error("Pass TALENT scores for all models")
    table = average_ranks(scores, args.official_results)
    print(table.to_string(index=False))
    if args.output:
        table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

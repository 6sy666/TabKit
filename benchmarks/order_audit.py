"""Run prediction order checks separately from benchmark scoring and timing."""

from pathlib import Path

import tabkit as tk
from benchmarks._common import imputation_summary, write_json


def run_order_audit(tasks, load_task, *, version, output, **options):
    """Load one fixed split at a time and write a report even if some tasks fail.

    load_task(name) returns keyword arguments for tk.audit_prediction_order.
    Use unique task names including the split and model when applicable.
    """
    names = list(tasks)
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Provide nonempty task names.")
    if len(set(names)) != len(names):
        raise ValueError("Task names must be unique.")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Provide the evaluation version.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results, failed = {}, {}
    for name in names:
        try:
            results[name] = tk.audit_prediction_order(**load_task(name), **options)
        except Exception as exc:
            # Exceptions can include raw records, private paths or credentials.
            failed[name] = type(exc).__name__

    report = dict(
        version=version, tabkit=tk.__version__, total=len(names), failed=failed,
        skipped=[name for name, item in results.items() if item["status"] == "skipped"],
        flagged=[name for name, item in results.items() if item["status"] in ("sensitive", "unstable")],
        results=results, **imputation_summary(len(names)),
    )
    write_json(output / "order_audit.json", report)
    if failed:
        raise RuntimeError(f"{len(failed)} failed tasks. See {output / 'order_audit.json'}")
    return report

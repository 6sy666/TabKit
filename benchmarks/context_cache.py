"""Measure CUDA context construction, offload and prefetch for a local checkpoint."""

import argparse
import json
import statistics
import time

import numpy as np
import pandas as pd
import torch

from tabkit import (
    AutoModelForTabularClassification,
    AutoModelForTabularRegression,
)


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to measure released GPU memory")
    if min(args.rows, args.repeats, args.members) < 1 or args.features < 2:
        raise ValueError(
            "Provide positive rows, repeats and members, and at least two features"
        )
    rng = np.random.default_rng(42)
    table = pd.DataFrame(rng.normal(size=(args.rows + 8, args.features - 1)))
    table["category"] = np.resize(["a", "b", "c"], len(table))
    history, query = table.iloc[: args.rows], table.iloc[args.rows :]
    regression = args.task == "regression"
    target = history[0].to_numpy()
    factory = (
        AutoModelForTabularRegression
        if regression
        else AutoModelForTabularClassification
    )
    model = factory.from_native_checkpoint(
        args.name, args.checkpoint, device="cuda", num_estimators=args.members
    )

    def prepare():
        return model.prepare_context(history, target if regression else target > 0)

    def output(ctx):
        pred = ctx.predict(query)
        return (
            np.column_stack((pred.mean, pred.quantiles))
            if regression
            else pred.probabilities
        )

    with prepare() as warm:
        warm.prefetch()
        baseline = output(warm)
        warm.offload()
        warm.prefetch()
        np.testing.assert_allclose(output(warm), baseline, rtol=2e-4, atol=2e-4)

    samples = []
    for _ in range(args.repeats):
        ctx, build_ms = timed(prepare)
        with ctx:
            _, initial_prefetch_ms = timed(ctx.prefetch)
            np.testing.assert_allclose(output(ctx), baseline, rtol=2e-4, atol=2e-4)
            torch.cuda.synchronize()
            resident = ctx.cache_info()
            before = torch.cuda.memory_allocated()
            _, offload_ms = timed(ctx.offload)
            released = before - torch.cuda.memory_allocated()
            parked = ctx.cache_info()
            if any(d != "cpu" for d in parked.bytes_by_device):
                raise AssertionError("GPU cache tensors remain after offload")
            _, prefetch_ms = timed(ctx.prefetch)
            restored = output(ctx)
            np.testing.assert_allclose(restored, baseline, rtol=2e-4, atol=2e-4)
            samples.append(
                {
                    "build_ms": build_ms,
                    "build_and_prefetch_ms": build_ms + initial_prefetch_ms,
                    "offload_ms": offload_ms,
                    "prefetch_ms": prefetch_ms,
                    "resident_gpu_bytes": resident.bytes_by_device[
                        str(next(model.parameters()).device)
                    ],
                    "parked_cpu_bytes": parked.total_bytes,
                    "released_cuda_allocated_bytes": released,
                    "max_abs_error": float(np.abs(restored - baseline).max()),
                }
            )
    return {
        "model": args.name,
        "task": args.task,
        "rows": args.rows,
        "features": args.features,
        "members": args.members,
        "queries": len(query),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "samples": samples,
        "median": {k: statistics.median(s[k] for s in samples) for k in samples[0]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("task", choices=("classification", "regression"))
    parser.add_argument("checkpoint")
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--features", type=int, default=16)
    parser.add_argument("--members", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    print(json.dumps(run(parser.parse_args()), indent=2))

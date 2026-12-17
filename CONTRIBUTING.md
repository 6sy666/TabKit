# Contributing to TabKit

For bugs and proposals, search existing issues or [open an issue](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=project-proposal.yml). For an [original architecture](docs/develop-a-model.md), describe the training recipe and validation plan. For a [model adaptation](#add-a-model), include the upstream revision, checkpoint, supported tasks and terms in the [model form](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=model-adaptation.yml).

## Local checks

Use Python 3.12+ and run from the repository root. The package lives in [src/tabkit](src/tabkit/).

```bash
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q -ra
```

Reinstall after moving the checkout or changing package metadata. CI runs the CPU suite against an installed package.

| Change | Checks and examples |
|---|---|
| Model or inference code | Use [fixtures](tests/conftest.py), [tiny models](tests/tiny_models.py) and [inference checks](tests/inference_checks.py) for cache replay, batching and gradients. |
| Registration or plugins | See [registration tests](tests/test_registration.py). |
| Benchmark execution | Install the [TabArena dependencies](benchmarks/tabarena/README.md#run-a-benchmark) and run `python -m pytest -q -m tabarena_cpu -ra`. These CPU checks use local data and small weights. |

## Pull requests

- Describe the change, link the issue and give a minimal reproduction.
- Report tests and any skips. For timings, match hardware, precision, workload, warmup and timing boundaries. Include quality metrics.
- Write documentation and comments in English. Update relevant examples. For an extension, add a runnable guide with inputs, outputs and limitations to the [extension index](docs/extensions/README.md).
- Exclude private data, weights, credentials, snapshots and local paths. Review logs before sharing.

## Licensing and attribution

Original contributions to TabKit use the [Apache License 2.0](LICENSE). When adapting external code, identify the upstream source and revision, retain its copyright and license notices, and describe the changes in the modified files. Keep license texts and notices alongside the relevant model or shared component. Update the [third-party index](THIRD_PARTY_LICENSES.md) and check that the `license-files` patterns in [pyproject.toml](pyproject.toml) include them in both the source distribution and the wheel. Document separate checkpoint terms on their own.

## Add a model

1. Check the [catalog](docs/models.md) and follow the [development guide](docs/develop-a-model.md) or the [integration guide](docs/native-model-adaptation.md). Implement the network in PyTorch and reuse shared components.
2. [Verify each supported task and size](docs/native-model-adaptation.md#verify-a-model) with released weights.
3. Run [TabArena-Lite](docs/native-model-adaptation.md#run-paired-tabarena-lite-evaluations) and the upstream adapter where available. Report **Elo, Fit s/1k, Infer s/1k** and coverage in the [results template](.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md). Label incomplete runs.
4. Include registry entries, tests, usage notes and catalog updates in the same PR.

# Contributing to TabKit

Search [existing issues](https://github.com/LAMDA-Tabular/TabKit/issues) and the [model catalog](docs/models.md) first. Choose the form that fits your contribution.

| Open an issue | What to include |
|---|---|
| [Original model](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=original-model.yml) | Explain the architecture, training data or prior, budget and validation plan. You can propose an idea before training the first checkpoint. |
| [Model integration](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=model-adaptation.yml) | Identify the upstream implementation, revision, checkpoint, supported tasks and license terms. |
| [Bug report or proposal](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=project-proposal.yml) | Share a minimal reproduction or proposed change and how to verify it. |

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

## Documentation

Edit the Markdown in [docs](docs/README.md), [examples](examples/README.md) or [benchmarks](benchmarks/README.md). To add a guide, register its title and route in [the sidebar](website/.vitepress/pages.mts). Keep relative links valid on GitHub. The site resolves them to published guides or repository files.

Use Node.js 24 and npm from the repository root. The documentation build is independent of the Python environment.

```bash
npm --prefix website ci
npm --prefix website run dev
```

Run `npm --prefix website run build` to check links and generate `site/`. To preview the result, run `npm --prefix website run preview` and open the printed URL under `/TabKit/`.

The [Documentation workflow](.github/workflows/docs.yml) builds documentation changes on pull requests and deploys them from `main`. For the initial deployment, set **Settings → Pages → Source** to **GitHub Actions**. You can also run the workflow manually on `main`.

## Pull requests

- Fill in the [PR template](.github/PULL_REQUEST_TEMPLATE.md). Describe the change, link the issue and give a minimal reproduction. Omit the model section for other changes.
- Report tests and any skips. For timings, match hardware, precision, workload, warmup and timing boundaries. Include quality metrics.
- Write documentation and comments in English. Update relevant examples. For an extension, add a runnable guide with inputs, outputs and limitations to the [extension index](docs/extensions/README.md).
- Exclude private data, weights, credentials, snapshots and local paths. Review logs before sharing.

## Publish a release

TabKit ships on PyPI as `tfmkit` and imports as `tabkit`. Keep Git dependencies in `[dependency-groups]` so Python package indexes can accept the release metadata.

1. Before the first release, create the GitHub environment `pypi` and [add a pending publisher on PyPI](https://pypi.org/manage/account/publishing/). Use project `tfmkit`, owner `LAMDA-Tabular`, repository `TabKit`, workflow `publish.yml` and environment `pypi`.
2. Run [Publish to PyPI](.github/workflows/publish.yml) manually with `publish_tag` empty to build and test without uploading. To check locally, install `build` and `twine`, run `python -m build` in a clean checkout and run `python -m twine check --strict dist/*`.
3. Publish a GitHub Release at the tested commit with a tag such as `v0.1.0`. `setuptools-scm` derives the package version from the tag. The workflow checks the version, tests the installed wheel and uploads the tested wheel and source distribution through PyPI Trusted Publishing. Drafts, pre-releases and tag pushes alone do not publish packages.

If a stable GitHub Release already exists and its version is missing from PyPI, run **Publish to PyPI** from `main` with `publish_tag` set to the exact tag, such as `v0.1.0`. This uploads to PyPI. The workflow checks out the tag and verifies the SHA-256 digests of the attached wheel and source distribution. If neither is attached, it builds both from the tag.

## Licensing and attribution

Original contributions to TabKit use the [Apache License 2.0](LICENSE). When adapting external code, identify the upstream source and revision, retain its copyright and license notices, and describe the changes in the modified files. Keep license texts and notices alongside the relevant model or shared component. Update the [third-party index](THIRD_PARTY_LICENSES.md) and check that the `license-files` patterns in [pyproject.toml](pyproject.toml) include them in both the source distribution and the wheel. Document separate checkpoint terms on their own.

## Add a model

1. For an [original architecture](docs/develop-a-model.md), include a reproducible training recipe and [check training and reload](docs/develop-a-model.md#check-an-original-model). For an [adaptation](docs/native-model-adaptation.md), implement the network in PyTorch and check predictions against the upstream release where possible.
2. Register the model and [verify each supported task and size](docs/native-model-adaptation.md#verify-a-model) with the checkpoint you plan to ship. Include tests and usage notes.
3. Copy the [model card template](docs/model-cards/TEMPLATE.md) to `docs/model-cards/<family>.md`, or extend the existing family card. Link the card from the [catalog](docs/models.md) and update the [README model list](README.md#supported-models).
4. Run both suites below on all applicable splits. Include the completed results tables or link them in the PR. Report median fit and inference seconds per 1,000 rows separately.

| Suite | Protocol and coverage | PR results |
|---|---|---|
| [TabArena-Lite](benchmarks/tabarena/README.md#run-a-benchmark) | 51 `r0f0` splits, eight validation folds and full refit. Report Elo only for 51/51. | [Lite table](.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md) |
| [BeyondArena Quickstart](benchmarks/tabarena/README.md#beyondarena-quickstart) | 40 splits, task-specific validation and refit. Report Improvability (%), Elo and the baseline pool. | [Quickstart table](.github/PULL_REQUEST_TEMPLATE/beyondarena-quickstart.md) |

Run TabKit (`native`) for both suites. Where an upstream adapter (`official`) exists, [pair the runs](docs/native-model-adaptation.md#evaluate-a-model) on matching hardware, checkpoints and splits. If no adapter exists, report native results and mark upstream N/A. Label partial runs, list failed or excluded splits and share split errors and timings. Keep each suite's scores separate.

## Add a benchmark

Use [TALENT](benchmarks/talent/README.md) as an example for fixed splits or [TabArena and BeyondArena](benchmarks/tabarena/README.md) for protocols with validation and refitting.

1. **Describe the protocol.** In a [proposal](https://github.com/LAMDA-Tabular/TabKit/issues/new?template=project-proposal.yml), link the upstream release and describe the datasets, access terms, tasks, splits, metrics and aggregation rules.
2. **Connect the estimator.** If the suite needs an adapter, wrap TabKit's [public estimator](docs/inference.md) in `src/tabkit/integrations/`, as in the [TALENT adapter](src/tabkit/integrations/talent.py). Put suite dependencies under `[dependency-groups]` in [pyproject.toml](pyproject.toml).
3. **Implement the runner.** Keep dataset selection, validation, refitting and scoring under `benchmarks/<suite>/`. Follow the [TALENT runner](benchmarks/talent/main.py) to reuse [shared inference options](benchmarks/_inference.py) and support a small run with `--datasets`. Keep test labels out of fitting and model selection.
4. **Record results.** Use the [shared helpers](benchmarks/_common.py) to write the protocol, environment and model settings to `run.json` and one row per split to `scores.csv`. Include the task metric and [timing fields](benchmarks/README.md#read-the-results) `fit_s_1k` and `infer_s_1k`. Document what each timer includes and which row counts you use.
5. **Verify the protocol.** Check split IDs against the upstream suite and score the same predictions with both evaluators. Add [CPU tests](tests/test_talent.py) with local data for split selection, metric direction and timing.
6. **Document and submit.** Add setup instructions and a runnable example to `benchmarks/<suite>/README.md`. Link it from the [benchmark index](benchmarks/README.md) and [documentation sidebar](website/.vitepress/pages.mts). In the PR, include the command, checkpoint, results, completed and expected split counts, and any failures or exclusions.

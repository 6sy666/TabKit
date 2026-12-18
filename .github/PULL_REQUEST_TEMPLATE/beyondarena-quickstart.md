## BeyondArena Quickstart results

- **Model, size and trained weights** — Link the checkpoint or model card entry with the exact revision and filename for each task.
- **TabKit and TabArena revisions, baseline snapshot and method pool** —
- **Hardware, software, precision, CPU budget and warmup** —
- **Coverage** — List supported tasks, paired splits and reasons for exclusions or failures across the 40 Quickstart splits (36 random, 4 grouped).

| Implementation | Completed / applicable splits | Improvability (%) ↓ | Elo ↑ | Fit s/1k ↓ | Infer s/1k ↓ |
|---|---:|---:|---:|---:|---:|
| TabKit defaults | | | | | |
| Upstream via TabArena adapter | | | | | |

Use `--arena beyondarena --subset quickstart` with task-specific validation and refit. Report median times and multiply the `improvability` fraction in `leaderboard.csv` by 100. Label any subset and link split errors and timings. Mark the upstream row N/A if no adapter exists.

**Reproduction** — Include commands, settings and links to each run's `scores.csv`, `experiments.yaml`, `run.json` and `leaderboard.csv`. Link the paired CSV when available.

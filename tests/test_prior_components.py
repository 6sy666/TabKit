"""Composition, filtering and replay of online synthetic tasks."""

from dataclasses import replace
from itertools import islice

import pytest
import torch

import tabkit as tk


def test_steps_preserve_alignment_and_use_support_only():
    class Fixed(tk.GaussianPrior):
        def raw_tasks(self):
            x = torch.tensor([[1., 2., 3., 4.], [1., 5., 6., 7.], [9., 8., 9., 10.]])
            yield tk.TabTask(x[:2], torch.tensor([0, 1]), x[2:], (0, 2), torch.tensor([0]))

    source = Fixed(steps=("shuffle_columns", "drop_constant"), raw=True)
    table = next(iter(source))
    # Column zero varies only in the query and must be removed from both splits.
    assert sorted(table.x_context[0].tolist()) == [2, 3, 4]
    torch.testing.assert_close(table.x_query[0], table.x_context[0] + 6)
    assert len(table.categorical_columns) == 1
    assert table.x_context[0, table.categorical_columns[0]] == 3
    episode = next(iter(replace(source, raw=False)))
    assert episode.categorical.nonzero().flatten().tolist() == list(table.categorical_columns)


def test_custom_filter_rejects_complete_groups_and_resets_per_iterator(monkeypatch):
    from tabkit.prior import steps

    monkeypatch.setattr(steps, "_FACTORIES", steps._FACTORIES.copy())

    class Reject:
        def __init__(self, index):
            self.index = index

        def __call__(self, table, *, generator):
            self.index -= 1
            return None if self.index == 0 else table

    tk.register_prior_step("reject", Reject)
    assert "reject" in tk.list_prior_steps()
    source = tk.GaussianPrior(seed=11, raw=True, group_size=2)
    filtered = replace(source, steps=({"name": "reject", "index": 2},))
    expected = list(islice(source, 2, 4))
    for _ in range(2):
        for a, b in zip(expected, islice(filtered, 2), strict=True):
            torch.testing.assert_close(a.x_context, b.x_context)

    impossible = replace(source, steps=({"name": "min_features", "count": 9},), max_attempts=2)
    with pytest.raises(RuntimeError, match="2 consecutive groups.*min_features"):
        next(iter(impossible))
    with pytest.raises(ValueError, match="Unknown prior step"):
        next(iter(replace(source, steps=("unknown",))))


def test_mixture_replays_grouped_sources_and_steps(tmp_path):
    original = tk.PriorConfig("gaussian", {
        "num_columns": 4, "seed": 11, "group_size": 8, "raw": False, "task": "classification",
    })
    original.save_pretrained(tmp_path / "source")
    config = tk.PriorConfig("mixture", {
        "sources": [
            tk.PriorConfig.from_pretrained(tmp_path / "source"),
            {"name": "gaussian", "options": {
                "num_columns": 7, "steps": [{"name": "mask_features", "probability": 0.2}],
            }},
        ],
        "weights": [1, 2], "num_rows": 40, "group_size": 2,
        "steps": ["shuffle_columns"], "raw": True, "seed": 43,
    })
    config.save_pretrained(tmp_path)
    assert tk.PriorConfig.from_pretrained(tmp_path) == config
    source = tk.AutoPrior.from_config(config)
    state = torch.get_rng_state()
    tasks = list(islice(source, 24))
    replay = tk.AutoPrior.from_pretrained(tmp_path)
    widths = [t.x_context.shape[1] for t in tasks]
    assert set(widths) == {4, 7} and widths[::2] == widths[1::2]
    for a, b in zip(tasks, islice(replay, 24), strict=True):
        assert len(a.x_context) + len(a.x_query) == 40
        assert bool(a.x_context.isnan().any()) == (a.x_context.shape[1] == 7)
        torch.testing.assert_close(a.x_context, b.x_context, equal_nan=True)
        torch.testing.assert_close(a.y_query, b.y_query)
    assert torch.equal(state, torch.get_rng_state())
    other = next(iter(source.for_rank(1, 2)))
    assert not torch.equal(other.y_context, tasks[0].y_context)
    encoded = next(iter(replace(source, raw=False)))
    expected = source.default_processor().encode(tasks[0])
    torch.testing.assert_close(encoded.x, expected.x, equal_nan=True)


def test_mixture_validates_weights_and_skips_unused_engines(block_model_sdks):
    block_model_sdks("sdm", "tabicl")
    source = tk.MixturePrior(
        sources=("kumo", "gaussian", "tabiclv2"), weights=(0, 1, 0),
        task="regression", num_rows=32, num_columns=6,
    )
    first = next(iter(source))
    assert first.x.shape == (32, 6) and first.classes == ()
    for invalid in [(1,), (0, 0, 0), (1, 2, -1), (1, 1, float("nan"))]:
        with pytest.raises(ValueError, match="weight"):
            replace(source, weights=invalid)
    with pytest.raises(ValueError, match="task"):
        tk.MixturePrior(sources=[tk.PriorConfig("gaussian", {"task": "regression"})])

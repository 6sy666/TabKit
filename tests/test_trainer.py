"""The same trainer accepts real tables, encoded batches and independent streams."""

from itertools import repeat

import numpy as np
import pytest
import torch
from tiny_models import small_kumo_head

import tabkit as tk


@pytest.fixture
def head():
    return small_kumo_head()


def tables():
    x = np.random.default_rng(7).normal(size=(12, 3))
    y = ["a", "b"] * 6
    return [tk.TabularTask(x[:8], y[:8], x[8:n], y_query=y[8:n]) for n in (9, 11, 12)]


def test_trainer_batches_finite_tasks_and_weights_loss_by_query_count(head):
    tasks = tables()
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(epochs=2, batch_size=2, eval_steps=3),
        train_dataset=tasks,
        eval_dataset=tasks,
    )
    head.eval()
    with torch.no_grad():
        expected = head.batch_loss(tk.TabularBatch.from_tasks(tasks)).item()
    assert trainer.evaluate() == pytest.approx(expected)
    result = trainer.train()
    assert result.steps == 4 and len(result.train_loss) == 2
    assert result.validation_steps == (0, 3, 4)
    assert result.best_step == result.validation_steps[np.argmin(result.validation)]
    assert not head.training and all(p.grad is None for p in head.parameters())


def test_trainer_respects_stream_budget_and_restores_initial_weights(head):
    task = tables()[0]
    seen = []
    before = {k: v.clone() for k, v in head.state_dict().items()}

    def stream():
        for i in range(10):
            seen.append(i)
            yield task

    scores = iter([1.0, 0.5, 0.0])
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=3, batch_size=2, eval_steps=2, load_best_model_at_end=True),
        train_dataset=stream(),
        eval_fn=lambda m: next(scores),
        greater_is_better=True,
    )
    result = trainer.train()
    assert seen == list(range(6))
    assert result.validation_steps == (0, 2, 3)
    assert result.best_step == result.best_epoch == 0
    torch.testing.assert_close(head.state_dict(), before, atol=0, rtol=0)


def test_trainer_custom_optimizer_and_batched_input(head):
    batch = tk.TabularBatch.from_tasks(tables())
    optimizer = torch.optim.SGD(head.parameters(), lr=0.01)
    trainer = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=2),
        train_dataset=repeat(batch),
        optimizer=optimizer,
    )
    assert trainer.train().steps == 2
    assert trainer.optimizer is optimizer
    with pytest.raises(ValueError, match="batch_size"):
        tk.Trainer(head, tk.TrainingArguments(batch_size=2), train_dataset=[batch]).train()


def test_trainer_rejects_bad_sources_and_settings(head):
    with pytest.raises(ValueError, match="max_steps"):
        tk.Trainer(head, train_dataset=tk.KumoPrior())
    with pytest.raises(ValueError, match="repeatable"):
        tk.Trainer(head, train_dataset=tables(), eval_dataset=iter(tables()))
    with pytest.raises(ValueError, match="Empty"):
        tk.Trainer(head, train_dataset=[]).train()
    with pytest.raises(ValueError, match="y_query"):
        tk.Trainer(head, train_dataset=[tk.TabularTask([[1], [2]], [0, 1], [[3]])]).train()
    with pytest.raises(ValueError, match="batch_size"):
        tk.TrainingArguments(batch_size=0)
    with pytest.raises(ValueError, match="num_classes"):
        tk.KumoPrior(task="regression", num_classes=3)


def test_training_log_merges_periodic_and_last_validation(head):
    records = {}

    def log(metrics, *, step):
        assert step not in records
        records[step] = metrics

    def extra(model, step):
        assert not model.training and not torch.is_grad_enabled()
        return {"extra": step}

    result = tk.Trainer(
        head,
        tk.TrainingArguments(max_steps=5, batch_size=2, eval_steps=2),
        train_dataset=repeat(tables()[0]),
        eval_dataset=tables(),
        log_fn=log,
        eval_metrics=extra,
    ).train()
    assert list(records) == list(range(6))
    assert result.validation_steps == (0, 2, 4, 5)
    assert [m["extra"] for m in records.values() if "extra" in m] == [0, 2, 4, 5]
    assert [m["eval/loss"] for m in records.values() if "eval/loss" in m] == list(result.validation)
    assert "train/loss" not in records[0]
    assert records[5]["train/tables"] == 10
    assert records[5]["train/seconds"] >= records[1]["train/seconds"] > 0
    assert records[1]["train/learning_rate"] == 1e-5
    assert records[1]["train/grad_norm"] >= 0

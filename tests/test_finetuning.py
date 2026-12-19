"""Offline checks for supervised adaptation with the native task heads."""

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import small_kumo_head

import tabkit as tk


def test_finetune_validates_with_exported_inference_recipe(tmp_path):
    x = np.random.default_rng(9).normal(size=(32, 4))
    y = 3 * x[:, 0] - 1
    head = small_kumo_head("regression")
    recipe = tk.AutoModel.from_name(
        "Kumo-Small", task="regression", num_estimators=2, target_transform="asinh"
    ).recipe
    result = head.finetune(
        x[:24], y[:24], validation_data=(x[24:], y[24:]), inference_recipe=recipe,
    )
    head.save_pretrained(tmp_path)
    estimator = tk.AutoModel.from_pretrained(tmp_path, interface="estimator").fit(x[:24], y[:24])
    rmse = np.sqrt(np.mean((estimator.predict(x[24:]) - y[24:]) ** 2))
    assert result.metric == "rmse" and rmse == pytest.approx(min(result.validation))


def test_training_batches_keep_rare_classes_in_support_and_fit_only_on_support():
    # Each ID occurs only once. A query ID must always be unseen.
    x = pd.DataFrame({"id": [f"row-{i}" for i in range(25)]})
    y = ["a", "b"] * 12 + ["rare"]
    options = dict(task="classification", max_rows=10, num_estimators=2, seed=9)
    batches = list(tk.training_batches(x, y, **options))
    assert len(batches) == 4
    for batch, replay in zip(batches, tk.training_batches(x, y, **options), strict=True):
        assert len(batch.episodes) == 2
        for e, other in zip(batch.episodes, replay.episodes, strict=True):
            assert e.classes == other.classes
            torch.testing.assert_close(e.x, other.x)
            assert len(e.x) <= 10 and e.query_rows > 0
            assert (e.x[: len(e.y_context)] >= 0).all()
            assert (e.x[len(e.y_context) :] == -1).all()
            assert set(e.y_context.tolist()) == {0, 1, 2}
            assert e.classes.index("rare") not in e.y_query
    with pytest.raises(ValueError, match="disjoint query"):
        list(tk.training_batches(x[:3], ["a", "b", "c"], task="classification"))


def test_finetune_updates_weights_and_invalidates_old_context(tiny_weights, tmp_path):
    factory = tk.AutoModelForTabClassification
    head = factory.from_native_checkpoint("Kumo-Small", weights=tiny_weights, device="cpu")
    x = np.random.default_rng(9).normal(size=(32, 4))
    y = np.where(x[:, 0] > 0, "yes", "no")
    before = {k: v.clone() for k, v in head.state_dict().items()}
    with head.prepare_context(x, y) as ctx:
        result = head.finetune(
            x,
            y,
            max_rows=18,
            num_estimators=2,
            preprocessing={"transforms": ("identity", "robust")},
        )
        with pytest.raises(RuntimeError, match="Model changed"):
            ctx.predict(x[:2])
    assert result.steps == 2 and result.best_epoch is None
    assert np.isfinite(result.train_loss).all() and not head.training
    assert any(not torch.equal(v, before[k]) for k, v in head.state_dict().items())
    head.save_pretrained(tmp_path / "tuned")
    restored = factory.from_pretrained(tmp_path / "tuned", device="cpu")
    table = tk.TabTask(x, y, x[:3])
    np.testing.assert_allclose(
        restored.predict(table).probabilities, head.predict(table).probabilities
    )


def test_validation_can_restore_pretrained_weights(tiny_weights):
    head = tk.AutoModelForTabRegression.from_native_checkpoint(
        "Kumo-Small", weights=tiny_weights, device="cpu"
    ).half()
    data = np.random.default_rng(7).normal(size=(27, 4))
    x, y, valid = data[:20], data[:20, 0], data[20:]
    expected = head.float().predict(tk.TabTask(x, y, valid)).mean
    before = {k: v.clone() for k, v in head.state_dict().items()}
    result = head.half().finetune(x, y, epochs=2, validation_data=(valid, expected))
    assert result.metric == "rmse" and result.best_epoch == 0
    assert len(result.validation) == 3 and result.validation[0] == pytest.approx(0)
    assert len(result.train_loss) == 2 and result.steps == 2
    for key, value in head.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="trainable"):
        head.requires_grad_(False).finetune(x, y)


def test_finetune_logs_once_per_step():
    head = small_kumo_head()
    records = []
    x = np.random.default_rng(17).normal(size=(24, 3))
    y = [0, 1] * 12
    result = head.finetune(
        x,
        y,
        epochs=2,
        validation_data=(x[:4], y[:4]),
        max_rows=14,
        optim="muon_adamw",
        log_fn=lambda data, step: records.append((step, data)),
    )
    assert [step for step, _ in records] == list(range(result.steps + 1))
    assert tuple(m["eval/score"] for _, m in records if "eval/score" in m) == result.validation

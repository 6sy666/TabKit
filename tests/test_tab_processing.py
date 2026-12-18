"""Independent task generation, tensor encoding, objectives and output decoding."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from tiny_models import mixed_table, small_kumo_head

import tabkit as tk


@pytest.mark.parametrize("name", ["gaussian", "kumo", "tabiclv2"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_raw_prior_replays_with_its_default_processor(name, task):
    if name != "gaussian":
        pytest.importorskip("sdm.prior" if name == "kumo" else "tabicl.prior")
    source = tk.AutoPrior.from_name(
        name, num_rows=64, num_columns=8, seed=43, group_size=2, task=task, support_fraction=0.75
    )
    raw = replace(source, raw=True).for_rank(0, 1)
    table = next(iter(raw))
    assert isinstance(table, tk.TabTask)
    ref = next(iter(source))
    encoded = source.default_processor().encode(table, task=task)
    for key in ("x", "categorical", "y_context", "y_query"):
        torch.testing.assert_close(getattr(encoded, key), getattr(ref, key), equal_nan=True)
    assert encoded.classes == ref.classes
    unscaled = tk.TabProcessor(
        standardize_targets=False, categorical_encoding="preserve", missing="preserve"
    ).encode(table, task=task)
    torch.testing.assert_close(
        unscaled.x, torch.cat((table.x_context, table.x_query)), equal_nan=True
    )
    if task == "regression":
        torch.testing.assert_close(unscaled.y_query, table.y_query.float())


def test_processor_uses_support_only_and_preserves_gradients():
    x = torch.tensor(
        [[1.0, 8.0, torch.nan], [3.0, 8.0, torch.nan], [torch.nan, 8.0, torch.nan]],
        requires_grad=True,
    )
    q = torch.tensor([[9.0, 10.0, torch.nan]], requires_grad=True)
    table = tk.TabTask(x, torch.tensor([3, 5, 7]), q, y_query=torch.tensor([200]))
    processor = tk.TabProcessor(feature_scaling="standard", missing="zero")
    episode = processor.encode(table, task="regression")
    torch.testing.assert_close(
        episode.x,
        torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [7.0, 2.0, 0.0]]),
    )
    episode.x[-1].sum().backward()
    for tensor in (x, q):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    decoded = tk.TabOutputDecoder().decode_target(episode.to("cpu"))
    torch.testing.assert_close(decoded, table.y_query.float())


@pytest.mark.parametrize("name", ["identity", "robust", "rank_gaussian", "power"])
def test_differentiable_views_on_constant_and_missing_columns(name):
    x = torch.tensor(
        [[1.0, 3.0, torch.nan], [1.0, torch.nan, torch.nan], [1.0, 2.0, torch.nan]],
        requires_grad=True,
    )
    q = torch.tensor([[1.0, 2.5, torch.nan]], requires_grad=True)
    processor = tk.TabProcessor(preprocessing={"transforms": [name]}, missing="preserve")
    table = tk.TabTask(x, [0, 1, 0], q)
    result = processor.encode(table)
    assert result.x[:, 2].isnan().all()
    assert torch.isfinite(result.x[-1, :2]).all()
    result.x[-1, :2].sum().backward()
    assert x.grad.isfinite().all() and q.grad.isfinite().all()
    assert x.grad[:, 1].abs().sum() > 0 and q.grad[:, 1].abs().sum() > 0


def test_processor_roundtrip_mixed_columns(tmp_path):
    x, y, q = mixed_table("classification")
    processor = tk.TabProcessor(
        feature_steps=("drop_constant", tk.Dispatch(numerical="impute_median")),
        preprocessing={"transforms": ["robust"]},
    )
    processor.save_pretrained(tmp_path)
    loaded = tk.TabProcessor.from_pretrained(tmp_path)
    assert loaded == processor
    episode = loaded.encode(tk.TabTask(x, y, q))
    assert episode.x.shape == (34, 3)
    assert torch.isfinite(episode.x).all() and episode.categorical.sum() == 1
    assert episode.x[30, episode.categorical].item() == -1


def test_architecture_roundtrip_excludes_processing_and_runtime_settings(tmp_path):
    head = small_kumo_head()
    architecture = head.config.to_architecture_config()
    changed = replace(
        head.config, num_estimators=3, seed=456, preprocessing={"transforms": ["robust"]}
    )
    assert changed.to_architecture_config() == architecture
    architecture.save_pretrained(tmp_path)
    assert not (tmp_path / "config.json").exists()
    restored = tk.TabArchitectureConfig.from_pretrained(tmp_path)
    built = tk.AutoModelForTabClassification.from_config(restored)
    built.load_state_dict(head.state_dict(), strict=True)
    with pytest.raises(ValueError, match="Non-architecture"):
        replace(restored, parameters={"num_estimators": 3}).to_config()


def test_preserve_keeps_numeric_codes_and_aligns_independent_dictionaries():
    processor = tk.TabProcessor(categorical_encoding="preserve")
    x = pd.DataFrame({"group": pd.Categorical(["cat", "dog", "cat"])})
    q = pd.DataFrame({"group": pd.Categorical(["dog", "cat", "new"])})
    table = tk.TabTask(x, [1, 2, 2], q)
    typed = tk.TabTask(tk.TabTensor.from_pandas(x), table.y_context, tk.TabTensor.from_pandas(q))
    expected = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, -1.0])
    for task in (table, typed):
        torch.testing.assert_close(processor.encode(task).x[:, 0], expected)
    codes = torch.tensor([[5.0], [9.0], [5.0], [9.0]])
    coded = tk.TabTask(codes[:3], table.y_context, codes[3:], categorical_columns=(0,))
    torch.testing.assert_close(processor.encode(coded).x, codes)


def test_decoder_gets_the_same_vocabulary_and_no_query_labels_in_all_prediction_paths():
    class Decoder(tk.TabOutputDecoder):
        def __call__(self, output, episode):
            assert episode.y_query is None
            assert tuple(output.classes) == episode.classes == ("blue", "red")
            return super().__call__(output, episode)

    head = small_kumo_head().eval()
    x = torch.arange(18, dtype=torch.float32).view(6, 3)
    table = tk.TabTask(x[:4], ["red", "blue"] * 2, x[4:], y_query=["blue", "red"])
    decoder = Decoder()
    single = head.forward_episode(table, output_decoder=decoder)
    batch = tk.TabBatch.from_tasks([table])
    (grouped,) = head.forward_batch(batch, output_decoder=decoder)
    result = tk.Trainer(head, output_decoder=decoder).predict([table])
    torch.testing.assert_close(grouped, single.probabilities)
    torch.testing.assert_close(result.predictions[0], grouped)
    assert result.label_ids[0].tolist() == [0, 1]
    assert "test/loss" in result.metrics


def test_decoding_aligns_classes_before_pooling_and_applies_final_steps_once(monkeypatch):
    from tabkit import postprocessing

    monkeypatch.setattr(postprocessing, "_OUTPUT_TRANSFORMS", {})
    calls = []

    def observe(scores, *, kind):
        calls.append(kind)
        return scores

    tk.register_output_transform("observe", observe, tensor_input=True)
    decoder = tk.TabOutputDecoder(temperature=2, output_steps=("observe",))
    logits = torch.tensor([[2.0, 0.0, 99.0]], requires_grad=True)
    a = tk.TabModelOutput(logits, "logits", classes=np.array(["a", "b"]))
    b = tk.TabModelOutput(logits[:, [1, 0]], "logits", classes=np.array(["b", "a"]))
    result = decoder.pool([a, b])
    assert calls == ["probabilities"]
    assert result.classes.tolist() == ["a", "b"]
    torch.testing.assert_close(result.probabilities, (logits[:, :2] / 2).softmax(-1))
    result.probabilities[:, 0].sum().backward()
    assert logits.grad[0, 0] > 0 and logits.grad[0, 2] == 0
    with pytest.raises(ValueError, match="vocabulary"):
        decoder.pool([a, replace(b, classes=np.array(["c", "a"]))])


def test_regression_pool_decodes_each_grid_and_scale_before_reduction():
    decoder = tk.TabOutputDecoder()
    episode = tk.TabProcessor().encode(
        tk.TabTask(torch.ones(2, 1), [2.0, 6.0], torch.zeros(1, 1)), task="regression"
    )
    other = replace(episode, target_stats=(torch.tensor(10.0), torch.tensor(3.0)))
    quantiles = tk.TabModelOutput(
        torch.tensor([[0.0, 2.0]]),
        "quantiles",
        metadata=tk.OutputMetadata("model", levels=torch.tensor([0.25, 0.75])),
    )
    buckets = tk.TabModelOutput(
        torch.zeros(1, 2),
        "bucket_logits",
        metadata=tk.OutputMetadata("model", borders=torch.tensor([-1.0, 0.0, 1.0])),
    )
    pooled = decoder.pool([quantiles, buckets], [episode, other])
    assert pooled.kind == "mean" and pooled.metadata.target_space == "original"
    torch.testing.assert_close(pooled.scores, torch.tensor([8.0]))
    torch.testing.assert_close(decoder(quantiles).scores, torch.tensor([1.0]))
    with pytest.raises(ValueError, match="borders"):
        decoder(replace(buckets, metadata=None))
    with pytest.raises(ValueError, match="target space"):
        decoder.pool([quantiles, buckets], [episode, None])


def test_query_weighted_objectives_and_custom_rows():
    batch = tk.TabBatch.from_tensors(
        torch.zeros(4, 1),
        torch.tensor([0.0, 1.0]),
        y_query=torch.tensor([1.0, 3.0]),
        task="regression",
    )
    (first,) = batch.episodes
    second = replace(first, x=first.x[:3], y_query=torch.tensor([5.0]))
    batch = replace(batch, episodes=(first, second))
    outputs = (torch.zeros(2), torch.zeros(1))
    torch.testing.assert_close(tk.TabLoss("mse")(outputs, batch), torch.tensor(35.0 / 3.0))
    mae = tk.TabLoss(lambda scores, target: (scores - target).abs())
    assert mae(outputs, batch) == 3
    grids = tuple(x[:, None].expand(-1, 2) for x in outputs)
    assert tk.TabLoss("pinball", grid=[0.25, 0.75])(grids, batch) == 1.5
    ce = tk.TabLoss("bucket_cross_entropy", grid=[0.0, 2.0, 6.0])
    torch.testing.assert_close(ce(grids, batch), torch.log(torch.tensor(2.0)))


def test_custom_objective_shared_forward_metrics_and_resume(tmp_path, monkeypatch):
    model = small_kumo_head("regression")
    raw = tk.GaussianPrior(task="regression", raw=True, seed=17)
    processor = tk.TabProcessor(preprocessing={"transforms": ["robust"]})
    decoder = tk.TabOutputDecoder()
    calls = []
    original = model.forward_batch

    def forward(batch, **options):
        calls.append("forward")
        return original(batch, **options)

    monkeypatch.setattr(model, "forward_batch", forward)

    def loss(outputs, batch):
        calls.append("loss")
        return tk.TabLoss.for_model(model)(outputs, batch) * 2

    def metrics(pred):
        assert pred.kind == "mean"
        return {"mae": (pred.predictions[0] - pred.label_ids[0]).abs().mean()}

    trainer = tk.Trainer(
        model,
        tk.TrainingArguments(max_steps=1, save_steps=1, output_dir=tmp_path),
        train_dataset=raw,
        processing_class=processor,
        compute_loss_func=loss,
        compute_metrics=metrics,
        output_decoder=decoder,
    )
    trainer.train()
    trainer.save_model()
    assert tk.TabProcessor.from_pretrained(tmp_path) == processor
    table = next(iter(raw))
    calls.clear()
    result = trainer.predict([table])
    assert calls == ["forward", "loss"]
    assert result.kind == "mean" and "test/mae" in result.metrics
    torch.testing.assert_close(result.label_ids[0], table.y_query)
    model.eval()
    output = model.forward_episode(
        replace(table, y_query=[]), processing_class=processor, output_decoder=decoder
    )
    torch.testing.assert_close(result.predictions[0], output.scores)
    batch = processor(table, task="regression")
    assert result.metrics["test/loss"] == pytest.approx(model.batch_loss(batch).item() * 2)
    with pytest.raises(ValueError, match="processing_class"):
        trainer.processing_class = replace(processor, clip=3)
        trainer.train(resume_from_checkpoint=tmp_path / "checkpoint-1")


def test_finetuning_respects_processor_seed_for_every_member(monkeypatch):
    from tabkit.preprocessing import transforms

    seeds = []

    def record(context, *, seed, config):
        seeds.append(seed)
        return torch.nn.Identity()

    monkeypatch.setattr(transforms, "_CUSTOM_TRANSFORMS", {})
    tk.register_numerical_transform("record", record)
    processor = tk.TabProcessor(preprocessing={"transforms": ["record"]}, seed=123)
    table = next(iter(tk.GaussianPrior(raw=True)))
    for count in (1, 2):
        batches = tk.training_batches(
            table.x_context,
            table.y_context,
            task="classification",
            processing_class=processor,
            num_estimators=count,
        )
        assert len(next(batches).episodes) == count
    assert seeds == [123, 123, 123]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_finetune_with_explicit_processor_and_objective(task):
    model = small_kumo_head(task)
    table = next(iter(tk.GaussianPrior(task=task, raw=True)))
    calls = []

    def objective(scores, batch):
        calls.append(batch)
        return tk.TabLoss.for_model(model)(scores, batch)

    result = model.finetune(
        table.x_context,
        table.y_context,
        processing_class=tk.TabProcessor(clip=0.2),
        compute_loss_func=objective,
        validation_data=(table.x_query, table.y_query),
    )
    assert len(calls) == result.steps == 1
    assert calls[0].episodes[0].x.abs().max() <= 0.2
    assert len(result.validation) == 2 and np.isfinite(result.validation).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_episode_processing_roundtrip(task, tmp_path):
    model = small_kumo_head(task).eval()
    x, y, q = mixed_table(task)
    table = tk.TabTask(x, y, q)
    recipe = tk.ProcessingRecipe(
        features={"transforms": ["identity"]}, output={"temperature": 1.5}
    )
    processor, decoder = recipe.for_episode(seed=7)
    processor = replace(processor, feature_scaling="standard", clip=2.0)
    trainer = tk.Trainer(model, processing_class=processor, output_decoder=decoder)
    reference = trainer.predict([table])
    trainer.save_model(tmp_path)
    auto = tk.AutoModelForTabClassification if task == "classification" else tk.AutoModelForTabRegression
    loaded = auto.from_pretrained(tmp_path)
    assert tk.AutoProcessor.from_pretrained(tmp_path) == loaded.processing_class == processor
    assert tk.TabOutputDecoder.from_pretrained(tmp_path) == loaded.output_decoder == decoder
    predicted = tk.Trainer(loaded).predict([table])
    assert predicted.kind == reference.kind and predicted.classes == reference.classes
    torch.testing.assert_close(predicted.predictions, reference.predictions)
    torch.testing.assert_close(loaded.forward_episode(table).scores, reference.predictions[0])
    raw = tk.Trainer(loaded, output_decoder=None).predict([table])
    assert raw.kind == getattr(model, task + "_output")
    scores = loaded.forward_episode(table, output_decoder=None).scores
    if task == "classification":
        scores = scores[:, :len(raw.classes[0])]
    torch.testing.assert_close(scores, raw.predictions[0])
    loaded.save_pretrained(tmp_path / "copy")
    assert auto.from_pretrained(tmp_path / "copy").output_decoder == decoder
    (tmp_path / "decoder_config.json").write_text("{}")
    with pytest.raises(ValueError, match="decoder_config.json"):
        auto.from_pretrained(tmp_path)
    (tmp_path / "processor_config.json").unlink()
    with pytest.raises(ValueError, match="processor_config.json"):
        auto.from_pretrained(tmp_path)
    with pytest.raises(ValueError, match="processor_config.json"):
        tk.AutoProcessor.from_pretrained(tmp_path)
    model.save_pretrained(tmp_path)
    assert auto.from_pretrained(tmp_path).output_decoder is None
    assert tk.AutoProcessor.from_pretrained(tmp_path) == tk.TabProcessor()


def test_shared_recipe_class_pooling_matches_estimator():
    from tabkit.postprocessing import classification_probabilities

    logits = torch.tensor([[[1.0, -0.5]], [[-2.0, 1.0]]])
    for average in (True, False):
        policy = tk.PostprocessingConfig(temperature=1.6, average_logits=average)
        _, decoder = tk.ProcessingRecipe(output=policy).for_episode()
        outputs = [tk.TabModelOutput(x, "logits") for x in logits]
        torch.testing.assert_close(
            decoder.pool(outputs).scores, classification_probabilities(logits, policy)
        )
    with pytest.raises(ValueError, match="estimator"):
        tk.ProcessingRecipe(members={"feature_shuffle": "random"}).for_episode()

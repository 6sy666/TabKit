# TabKit documentation

TabKit provides two ways to use the same tabular foundation models. Start with a [scikit-learn-style estimator](inference.md) for classification or regression. Use the [PyTorch interface](pytorch.md) to inspect the network, differentiate predictions or train a model.

[Quickstart](../README.md#quickstart) · [Model catalog](models.md) · [Runnable examples](../examples/README.md)

## Predict on a table

For in-context learning, `fit(X, y)` prepares the labeled rows (the **support set**) with the pretrained weights frozen. Call `predict(X_query)` on new rows. You can reuse the fitted context for later queries on the same task.

| Goal | Guide |
|---|---|
| Find a model for your task before downloading weights | [Filter by capability](models.md#find-a-model) · [Checkpoint requirements](models.md#checkpoint-notes) |
| Load a model and predict labels, probabilities or values | [Table inference](inference.md) |
| Control which examples the model sees | [Select support rows](inference.md#choose-the-context) · [Retrieve neighbors per query](inference.md#choose-support-per-query) |
| Change preprocessing, ensembling or output aggregation | [Processing recipes](processing.md) |
| Reuse settings, weights or a fitted table | [Saving and loading](checkpoints.md) |

## Research and applications

| Goal | Guide |
|---|---|
| Inspect row embeddings, member scores or predictive distributions | [Analyze predictions](predictions.md) |
| Run a forward pass or compute input gradients | [PyTorch](pytorch.md) · [Input gradients](pytorch.md#input-gradients) |
| Train on a collection or stream of tables | [Trainer and TrainingArguments](trainer.md) |
| Design a network and pretrain it on synthetic tasks | [Develop a model from scratch](develop-a-model.md) · [Runnable example](../examples/pretrain.py) |
| Update pretrained weights | [Fine-tuning](finetuning.md) |
| Study distribution shift, semi-supervised learning or streaming data | [Research examples](../examples/README.md#research-examples) |
| Impute values, quantify uncertainty or explain predictions | [Extensions](extensions/README.md) |

## Evaluate and extend models

- [Inspect inference](runtime.md) to see which batches, caches and kernels a request used.
- [Run benchmarks](../benchmarks/README.md) on TabArena, BeyondArena or TALENT.
- [Add a model](native-model-adaptation.md) using the [architecture guide](architecture.md) and [offline example](../examples/add_model.py).
- Prepare a [model card](model-cards/TEMPLATE.md) and follow the [contribution checklist](../CONTRIBUTING.md#add-a-model) for tests, TabArena-Lite and BeyondArena Quickstart results.

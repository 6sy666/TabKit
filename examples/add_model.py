"""Register a cached numerical network for two tasks and run it offline on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

import tabkit as tk


class SimilarityConfig(tk.NumericalICLConfig):
    model_type = "similarity"


class SimilarityModel(tk.CachedNumericalICLModel):
    config_class = SimilarityConfig
    supports_input_grad = True

    def __init__(self, config):
        super().__init__(config)
        self.scale = nn.Parameter(torch.ones(()))

    def encode_support(self, x, y):
        if self.task == "classification":
            values = nn.functional.one_hot(y.long(), self.config.max_classes)
        else:
            values = y.unsqueeze(-1)
        return x * self.scale, values.to(x)

    def decode_query(self, query, state):
        keys, values = state
        weights = (query @ keys.transpose(-1, -2)).softmax(-1)
        scores = weights @ values
        return scores if self.task == "classification" else scores.squeeze(-1)


def register():
    tk.register_family(
        catalog_name="Similarity",
        classification=SimilarityModel,
        regression=SimilarityModel,
        checkpoint={
            "classification": "classification/model.safetensors",
            "regression": "regression/model.safetensors",
        },
        profile={"num_estimators": 2},
    )


def main():
    register()
    # A published model would supply these files.
    with TemporaryDirectory() as weights:
        x = torch.tensor([[1., 0.], [0., 1.], [1., 0.2], [0.2, 1.]])
        query = torch.tensor([[0.8, 0.1]], requires_grad=True)
        targets = {"classification": ["A", "B", "A", "B"], "regression": [10., 30., 12., 28.]}
        for task, y in targets.items():
            SimilarityModel(SimilarityConfig(task=task)).save_pretrained(Path(weights) / task)
            model = tk.AutoModel.from_name("Similarity", task=task, device="cpu", weights=weights)
            model.fit(x, y)
            print(task, model.predict(query.detach()))
            scores = model.predict_tensor(query).scores
            print("Query gradient", torch.autograd.grad(scores.flatten()[0], query)[0])


if __name__ == "__main__":
    main()

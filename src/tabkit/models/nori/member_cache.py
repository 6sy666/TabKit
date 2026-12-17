"""Stage the released Nori pipeline and target-augmentation passes on the host."""

import numpy as np
import torch

from ...member_cache import MemberBatchCache
from .execution.preprocess import HighDimFeatureSelector
from .layers.transformer import ContextCache


class QueryDependentFeatures(Exception):
    """The released selector fits a projection using the query rows."""


class NoriCacheExecution:
    def __init__(self, caches, *, building=False, stream_from_cpu=False):
        self.caches = caches
        self.building = building
        self.stream_from_cpu = stream_from_cpu
        self.index = 0
        self.member_features = []
        self.query_dependent = False

    def run(self, predictor, model, *, x_train_base, x_test_base, y_train, categorical_idx,
            n_samples_train, budget_n_features, max_elements_budget, **options):
        device = torch.device(predictor.device)
        if self.building:
            cache = MemberBatchCache(stream_from_cpu=self.stream_from_cpu)
            staged = None
        else:
            staged = self.caches[self.index].iter_on(device)
        self.index += 1
        chunk = predictor._chunk_size(max_elements_budget, budget_n_features, n_samples_train)
        outputs = []
        for i, pipe in enumerate(predictor.preprocess_pipelines):
            train, query, cats = x_train_base.copy(), x_test_base.copy(), categorical_idx.copy()
            for j, step in enumerate(pipe):
                if isinstance(step, HighDimFeatureSelector) and step.fit_on_test and (
                    train.shape[1] > step.n_features_threshold or step.binary_threshold <= 1
                ):
                    self.query_dependent = True
                    raise QueryDependentFeatures()
                seed = predictor.seeds[i * predictor.preprocess_num + predictor._seed_step_index(pipe, j)]
                train, query, cats = predictor._fit_transform_step_inductive(
                    step, train, query, cats, seed, y_train=y_train
                )
            with torch.autocast(device.type, enabled=predictor.mix_precision):
                if self.building:
                    devices = [device] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices):
                        torch.random.default_generator.manual_seed(predictor.seed)
                        if devices:
                            torch.cuda.default_generators[device.index or 0].manual_seed(predictor.seed)
                        # Match the joint forward's row-major reductions. Column-major
                        # inputs can shift normalized values across quantile boundaries.
                        support = np.ascontiguousarray(train, dtype=np.float32)
                        state = model.build_context_cache(
                            torch.as_tensor(support, device=device)[None],
                            torch.as_tensor(y_train, device=device, dtype=torch.float32)[None],
                        )
                        self.member_features.append(train.shape[1])
                    cache.append(vars(state))
                else:
                    state = ContextCache(**next(staged))
                x = torch.as_tensor(query, dtype=torch.float32)[None]
                parts = [predictor._unwrap_model_output(
                    model.apply_context_cache(q.to(device), state, row_chunk_size=chunk), task_type="reg"
                ) for q in x.split(chunk, dim=1)]
                outputs.append(torch.cat(parts, dim=1)[0])
        if self.building:
            self.caches.append(cache)
        return outputs

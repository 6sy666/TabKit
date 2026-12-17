"""TabH2O common ensemble with reusable column summaries and row-attention K/V."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from ...context import CacheBlock
from ...member_cache import MemberBatchCache, iter_member_batches
from ...task import RegressionPrediction
from .._numerical_support import CachedNumericalSupport
from ...preprocessing.column_ops import gather_columns
from ...table_tensor import TableTensor
from .ensemble import TabH2O, _autocast, _flip
from .layers.layers import stage_norm
from .layers.model import _chunks, _label_embedding, _softcap
from .features import (
    NormalizedView,
    _nan_for_na,
    ensemble,
    fit_encoder,
    informative,
)


class TabH2OTable:
    def __init__(self, network, options, *, recipe=None):
        self.api = TabH2O(network, recipe=recipe)
        self.options = options

    @property
    def member_cache(self):
        return self.api.cache

    @member_cache.setter
    def member_cache(self, value):
        self.api.cache = value

    def fit(self, frame, targets):
        self.frame = frame if isinstance(frame, TableTensor) else frame.copy()
        self.targets = targets.copy()
        return self

    def predict_proba(self, query):
        result = self.api.classify(self.frame, self.targets, query, **self.options)
        self.classes_ = result.classes
        return result.probabilities

    def predict(self, query):
        return self.api.regress(self.frame, self.targets, query, **self.options).mean

    def predict_distribution(self, query, levels):
        result = self.api.regress(
            self.frame, self.targets, query, **{**self.options, "quantile_levels": levels}
        )
        return RegressionPrediction(result.mean, result.quantiles, tuple(result.quantile_levels))


class TabH2OLayers:
    amp = None
    cache_mode = "kv"

    def _rows(self, x, y, col_cache):
        net = self.head.network
        col = net.col_embedder
        batch, rows, width = x.shape
        columns = col.group(x)
        dtype = torch.float16 if (x.is_cuda if self.amp is None else self.amp) else torch.float32
        cells = x.new_empty((len(columns), rows, net.config.embed_dim), dtype=dtype)
        building = y is not None
        if building:
            labels = _label_embedding(col, y, self.class_count)
        for part in _chunks(len(columns), rows):
            h = col.in_linear(columns[part])
            if building:
                h = (
                    h
                    + labels[
                        torch.arange(part.start, part.stop, device=x.device) // width
                    ]
                )
            x0 = h
            for index, block in enumerate(col.tf_col.blocks):
                h = col.tf_col.scale(h, x0, index)
                cross = block.multihead_attn2
                if building:
                    latent = block.multihead_attn1(
                        block.ind_vectors.expand(len(h), -1, -1), context=h
                    )
                    kv = cross.attn.key_value(cross.norm1(latent))
                    col_cache[index].append(kv)
                else:
                    kv = tuple(t[part] for t in col_cache[index])
                h = cross(h, cached_kv=kv)
            cells[part] = h
        if building:
            for index, parts in enumerate(col_cache):
                col_cache[index] = tuple(
                    torch.cat(segments) for segments in zip(*parts, strict=True)
                )
        cells = cells.reshape(batch, width, rows, -1)
        out = x.new_empty((batch * rows, net.config.icl_dim))
        for part in _chunks(len(out), width + len(net.row_interactor.cls_tokens)):
            ids = torch.arange(part.start, part.stop, device=x.device)
            h = stage_norm(net.col_post_norm, cells[ids // rows, :, ids % rows])
            out[part] = net.row_interactor(h)
        return stage_norm(net.row_post_norm, out.view(batch, rows, -1))

    def encode_group(self, support, labels):
        net = self.head.network
        columns = [[] for _ in net.col_embedder.tf_col.blocks]
        icl = net.icl_predictor
        with torch.autocast(
            self.device.type, dtype=torch.float16, enabled=support.is_cuda if self.amp is None else self.amp
        ):
            h = self._rows(support.float(), labels.float(), columns)
            h = h + _label_embedding(icl, labels.float(), self.class_count)
            x0, layers = h, []
            for index, block in enumerate(icl.tf_icl.blocks):
                h = icl.tf_icl.scale(h, x0, index)
                normalized = block.norm1(h)
                kv = block.attn.key_value(normalized)
                if self.cache_mode != "repr":
                    kv = icl.row_attention.pack(kv)
                kv = icl.row_attention.calibrated_kv(
                    kv, normalized, project=lambda: block.attn.scaled_query(normalized)
                )
                layers.append((h, *kv[2:]) if self.cache_mode == "repr" else kv)
                if index + 1 < len(icl.tf_icl.blocks):
                    h = block(h, cached_kv=kv)
        return {"column": columns, "icl": layers}

    def decode_group(self, support, labels, query, layers):
        icl = self.head.network.icl_predictor
        with torch.autocast(
            self.device.type, dtype=torch.float16, enabled=query.is_cuda if self.amp is None else self.amp
        ):
            x0 = h = self._rows(query.float(), None, layers["column"])
            for index, (block, state) in enumerate(
                zip(icl.tf_icl.blocks, layers["icl"], strict=True)
            ):
                h = icl.tf_icl.scale(h, x0, index)
                if self.cache_mode == "repr":
                    state = (*block.attn.key_value(block.norm1(state[0])), *state[1:])
                h = block(h, cached_kv=state)
            h = icl.ln(h)
            out = (
                icl.reg_decoder(h)
                if self.class_count is None
                else _softcap(icl.cls_decoder(h)[..., : self.class_count])
            )
        return out.float()



class TabH2OSupport(TabH2OLayers, CachedNumericalSupport):
    query_needs_support = False

    def can_cache_support(self, support):
        return True

    @property
    def class_count(self):
        return None if self.classes is None else len(self.classes)

    def _member_forward(self, x, y):
        return self.head.network(
            x.float(), y.float(), n_classes=self.class_count, amp=x.is_cuda
        )

    def cache_blocks(self):
        if self.cache is not None:
            for group, tree in self.resident_groups(self._groups()):
                for name, layers in tree.items():
                    for index, kv in enumerate(layers):
                        yield CacheBlock(name, kv, tuple(group), index)

class CachedTabH2O(TabH2OLayers, TabH2O):
    """Use the released ensemble, including per-member sign and label reversals."""

    @torch.inference_mode()
    def __init__(self, head, backend, stream_from_cpu, mode):
        self.cache_mode = mode
        super().__init__(head.network, recipe=head.config)
        self.head = head
        frame, target = backend.frame, np.asarray(backend.targets)
        self.encoder = fit_encoder(frame)
        train = self.encoder.transform(_nan_for_na(frame))
        self.keep = informative(train)
        train = train[:, self.keep]
        if not train.shape[1]:
            raise ValueError("Training table contains no informative features")
        self.class_count = None
        if head.task == "classification":
            classes, target = np.unique(target, return_inverse=True)
            self.class_count = len(classes)
        else:
            target = StandardScaler().fit_transform(target.astype(np.float32)[:, None]).ravel()
        self.members = ensemble(
            train.shape[1],
            backend.options["n_estimators"],
            backend.options["random_state"],
            self.methods,
        )
        self.member_features = tuple(len(m.order) for m in self.members)
        self.views = {norm: NormalizedView(train, norm) for norm in dict.fromkeys(m.norm for m in self.members)}
        self.amp = _autocast(self.device, *frame.shape)
        def encode(m):
            support = self._features(self.views[m.norm].train, m)
            labels = _flip(target, self.class_count) if m.flipped else target
            y = torch.as_tensor(labels, dtype=torch.float32, device=self.device)[None]
            return self.encode_group(support, y)

        self.cache = MemberBatchCache(stream_from_cpu=stream_from_cpu)
        self.cache.build(self.members, encode)
        for view in self.views.values():
            view.train = None

    def _features(self, values, member):
        x = gather_columns(values, member.order, np.float32, order="F")
        x *= member.signs
        return torch.as_tensor(x, device=self.device)[None]

    @torch.inference_mode()
    def _run(self, X_train, X_test, y, n_classes, n_estimators, random_state):
        test = self.encoder.transform(_nan_for_na(X_test))[:, self.keep]
        views = {norm: view.transform(test) for norm, view in self.views.items()}
        for member, layers in iter_member_batches(
            self.members, cache=self.cache, device=self.device
        ):
            query = self._features(views[member.norm], member)
            yield member, self.decode_group(None, None, query, layers)[0].cpu().numpy()

"""Adaptive inference must preserve alignment and limit actual second-stage work."""

import numpy as np
import pandas as pd
import pytest

from tabkit.ensemble import (
    AdaptivePrediction,
    FittedClassifierEnsemble,
    FittedRegressorEnsemble,
)


class Lookup:
    def __init__(self, values, classes=None):
        self.classes_ = classes
        self.values = np.asarray(values)
        self.calls = []

    def predict(self, X):
        ids = np.asarray(X, dtype=int).reshape(-1)
        self.calls.append(ids.tolist())
        values = self.values[ids]
        if isinstance(X, pd.DataFrame):
            if self.classes_ is not None:
                return pd.DataFrame(values, columns=self.classes_, index=X.index).iloc[
                    :, ::-1
                ]
            return pd.Series(values, index=X.index)
        return values

    predict_proba = predict


def make_models(clf):
    if clf:
        return [
            Lookup([[1, 0], [0, 1], [1, 0], [0, 1]], ["b", "a"]),
            Lookup([[0, 1], [0, 1], [0.2, 0.8], [0, 1]], ["a", "b"]),
            Lookup([[0.9, 0.1], [0.7, 0.3], [1, 0], [0.6, 0.4]], ["a", "b"]),
            Lookup([[1, 0], [0, 1], [0, 1], [1, 0]], ["b", "a"]),
        ]
    return [Lookup(x) for x in [[0, 1, 2, 3], [0, 4, 3, 1], [5, 8, 3, 6], [7, 1, 8, 1]]]


def wrapper(clf):
    return FittedClassifierEnsemble if clf else FittedRegressorEnsemble


@pytest.mark.parametrize(
    "clf,kind,fraction",
    [
        (True, "array", 0), (False, "array", 1),
        (True, "list", 0.5), (False, "tuple", 0.5),
        (True, "frame", 0.5), (False, "frame", 0.5),
    ],
)
def test_two_stages_one_call_per_member_and_original_row_order(clf, kind, fraction):
    X = np.arange(4)[:, None]
    if kind == "frame":
        X = pd.DataFrame(X, index=[3, 4, 3, 3])
    elif kind == "list":
        X = X.tolist()
    elif kind == "tuple":
        X = tuple(X.tolist())
    models = make_models(clf)
    members = [None, *models[:2], None, *models[2:]]
    weights = [0, 6, 3, 0, 1, 2]
    cls = wrapper(clf)
    ensemble = cls(iter(members), weights=weights)
    r = ensemble.predict_adaptive(X, first_stage=3, fraction=fraction)
    assert isinstance(r, AdaptivePrediction)
    indices = {0: [], 0.5: [1, 3], 1: [0, 1, 2, 3]}[fraction]
    np.testing.assert_array_equal(np.flatnonzero(r.routed), indices)
    assert r.routed.dtype == bool
    assert models[0].calls == models[1].calls == [[0, 1, 2, 3]]
    assert models[2].calls == models[3].calls == ([indices] if indices else [])
    first = cls(members[:3], weights=weights[:3])
    stats = first.predict_disagreement(X)
    if clf:
        np.testing.assert_allclose(r.disagreement, stats.disagreement, atol=1e-14)
        np.testing.assert_array_equal(r.classes, ["b", "a"])
        expected = first.predict_proba(X)
        expected[indices] = ensemble.predict_proba(X)[indices]
        np.testing.assert_allclose(r.probabilities, expected, atol=1e-15)
        np.testing.assert_array_equal(r.predictions, r.classes[expected.argmax(1)])
        r.classes[0] = "a"
        np.testing.assert_array_equal(ensemble.classes_, ["b", "a"])
    else:
        assert r.classes is None and r.probabilities is None
        np.testing.assert_allclose(r.disagreement, stats.standard_deviation)
        expected = first.predict(X)
        expected[indices] = ensemble.predict(X)[indices]
        np.testing.assert_allclose(r.predictions, expected)


@pytest.mark.parametrize("clf", [True, False])
def test_strict_threshold_applies_independently_per_row(clf):
    X = np.arange(4)
    model = wrapper(clf)(make_models(clf))
    pilot = model.predict_adaptive(X, first_stage=2, fraction=0)
    threshold = pilot.disagreement[2]
    r = model.predict_adaptive(X, first_stage=2, threshold=threshold)
    np.testing.assert_array_equal(r.routed, [False, True, False, True])
    parts = [
        model.predict_adaptive(x, first_stage=2, threshold=threshold)
        for x in np.split(X, 2)
    ]
    for attr in ("predictions", "disagreement", "routed"):
        np.testing.assert_array_equal(
            getattr(r, attr), np.concatenate([getattr(p, attr) for p in parts])
        )


@pytest.mark.parametrize("clf", [True, False])
def test_zero_weight_final_stage_does_not_move_the_split(clf):
    a, b, *_ = make_models(clf)
    model = wrapper(clf)([a, b, None], weights=[1, 1, 0])
    r = model.predict_adaptive(np.arange(4), first_stage=2, fraction=1)
    assert not r.routed.any()
    assert a.calls == b.calls == [[0, 1, 2, 3]]
    np.testing.assert_array_equal(r.predictions, model.predict(np.arange(4)))


@pytest.mark.parametrize("clf", [True, False])
def test_original_position_for_split_and_reproducible_ties(clf):
    a, b, *_ = make_models(clf)
    model = wrapper(clf)([a, None, b], weights=[2, 0, 1])
    X = np.arange(4)
    expected = np.random.default_rng(35).random(4).argsort()[:2]
    for _ in range(2):
        r = model.predict_adaptive(X, first_stage=2, fraction=0.5, random_state=35)
        np.testing.assert_array_equal(r.disagreement, 0)
        np.testing.assert_array_equal(np.flatnonzero(r.routed), np.sort(expected))
    assert len(b.calls) == 2
    assert not model.predict_adaptive(X, first_stage=2, threshold=0).routed.any()
    assert len(b.calls) == 2


@pytest.mark.parametrize(
    "n,fraction,count,clf",
    [(0, 1, 0, True), (0, 1, 0, False), (1, 0.2, 0, True), (1, 1, 1, False),
     (3, 0.5, 2, True), (5, 0.5, 2, False)],
)
def test_small_batch_rounding_and_empty_selection(n, fraction, count, clf):
    def member():
        return (
            Lookup(np.tile([[0.1, 0.9]], (n, 1)), [0, 1])
            if clf
            else Lookup(np.arange(n))
        )

    a, b = member(), member()
    r = wrapper(clf)([a, b]).predict_adaptive(
        np.arange(n), first_stage=1, fraction=fraction
    )
    assert r.routed.sum() == count and r.predictions.shape == (n,)
    assert len(b.calls) == int(count > 0)
    if clf:
        assert r.probabilities.shape == (n, 2)


@pytest.mark.parametrize("options", [
    {}, {"fraction": 1, "threshold": 0},
    {"fraction": -1}, {"fraction": 1.001}, {"fraction": True}, {"threshold": np.nan},
    *[{"fraction": 0.5, "first_stage": n} for n in (0, 3, True)],
    *[{"fraction": 0.5, "random_state": seed} for seed in (-1, True)],
])
def test_policy_validated_before_inference(options):
    models = make_models(False)[:3]
    model = FittedRegressorEnsemble(models)
    with pytest.raises(ValueError):
        model.predict_adaptive([0], **({"first_stage": 2} | options))
    assert not any(m.calls for m in models)


def test_no_positive_first_stage():
    m = Lookup([0])
    model = FittedRegressorEnsemble([None, m], weights=[0, 1])
    with pytest.raises(ValueError, match="positive"):
        model.predict_adaptive([0], first_stage=1, fraction=1)
    assert not m.calls


def test_full_budget_preserves_probability_mass_and_does_not_mutate_inputs():
    p = np.array([[0.2004, 0.8], [0.2004, 0.8]], dtype=np.float16)
    p.setflags(write=False)
    models = [
        Lookup(p, [0, 1]),
        Lookup(1 - p, [0, 1]),
        Lookup([[0, 1], [1, 0]], [1, 0]),
    ]
    model = FittedClassifierEnsemble(models, weights=[5, 2, 1])
    result = model.predict_adaptive([0, 1], first_stage=2, fraction=1)
    np.testing.assert_array_equal(result.probabilities, model.predict_proba([0, 1]))
    np.testing.assert_array_equal(models[0].values, p)


@pytest.mark.parametrize("clf", [True, False])
def test_validate_second_stage_query_and_refuse_index_mismatch(clf):
    class Bad(Lookup):
        def predict(self, X):
            return super().predict(X).iloc[::-1]

        predict_proba = predict

    a, b, c, _ = make_models(clf)
    ensemble = wrapper(clf)([a, b, Bad(c.values, c.classes_)])
    with pytest.raises(ValueError, match="index"):
        ensemble.predict_adaptive(
            pd.DataFrame({"x": range(4)}), first_stage=2, fraction=0.5
        )


@pytest.mark.parametrize("clf", [True, False])
def test_prefix_matches_standalone_bit_for_bit_after_weight_input_changes(clf):
    # Dividing [0.6, 0.3] by their sum rounds differently from normalizing
    # [6, 3] directly. These ulps can break probability ties in ROC-AUC.
    rng = np.random.default_rng(42)
    X = np.arange(1000)
    models = [
        Lookup(rng.dirichlet([1, 1], len(X)), [0, 1])
        if clf
        else Lookup(rng.normal(size=len(X)))
        for _ in range(3)
    ]
    weights = np.array([6.0, 3.0, 1.0])
    ensemble = wrapper(clf)(models, weights=weights)
    weights[:] = 0
    pair = wrapper(clf)(models[:2], weights=[6, 3])
    d = pair.predict_disagreement(X)
    r = ensemble.predict_adaptive(X, first_stage=2, fraction=0)
    if clf:
        np.testing.assert_array_equal(r.probabilities, d.probabilities)
        np.testing.assert_array_equal(r.disagreement, d.disagreement)
    else:
        np.testing.assert_array_equal(r.predictions, d.mean)
        np.testing.assert_array_equal(r.disagreement, d.standard_deviation)


def test_full_weight_tiny_prefix_stays_normalized():
    m = FittedRegressorEnsemble(
        [Lookup([0, 2]), Lookup([3, 5]), Lookup([7, 8])],
        weights=[1e-300, 2e-300, 1],
    )
    r = m.predict_adaptive([0, 1], first_stage=2, fraction=0)
    np.testing.assert_allclose(r.predictions, [2, 4])


def test_changed_deferred_class_order_is_rejected_before_using_probabilities():
    a, b, c, _ = make_models(True)
    model = FittedClassifierEnsemble([a, b, c])
    c.classes_ = c.classes_[::-1]
    with pytest.raises(ValueError, match="class order"):
        model.predict_adaptive([0, 1], first_stage=2, fraction=1)
    assert not c.calls


def test_invalid_deferred_output_does_not_silently_fall_back():
    a, b, c, _ = make_models(False)
    c.values = np.full(4, np.nan)
    model = FittedRegressorEnsemble([a, b, c])
    with pytest.raises(ValueError, match="finite"):
        model.predict_adaptive(np.arange(4), first_stage=2, fraction=0.5)
    assert c.calls == [[1, 3]]

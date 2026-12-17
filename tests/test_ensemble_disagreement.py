"""Row-wise diagnostics on aligned, fitted ensemble members."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import rel_entr
from tiny_models import Member

from tabkit.ensemble import (
    ClassificationDisagreement,
    FittedClassifierEnsemble,
    FittedRegressorEnsemble,
    RegressionDisagreement,
)


def test_equal_predictive_entropy_can_hide_opposite_member_opinions():
    a = Member([[0.5, 0.5], [1, 0]], ["a", "b"])
    b = Member([[0.5, 0.5], [0, 1]], ["a", "b"])
    model = FittedClassifierEnsemble([a, b])
    result = model.predict_disagreement([[1], [2]])
    assert isinstance(result, ClassificationDisagreement)
    assert result.member_probabilities is None
    np.testing.assert_allclose(result.probabilities, 0.5)
    np.testing.assert_allclose(result.ensemble_entropy, np.log(2))
    np.testing.assert_allclose(result.mean_member_entropy, [np.log(2), 0])
    np.testing.assert_allclose(result.disagreement, [0, np.log(2)])
    assert a.calls == b.calls == 1


def test_labeled_members_and_skipped_estimators():
    X = pd.DataFrame({"x": [1, 2]}, index=[5, 2])
    labels = ["red", "blue", "green"]
    a = Member([[1, 0, 0], [0, 1, 0]], labels)
    b = Member(
        pd.DataFrame(
            [[1, 0, 0], [0, 1, 0]], index=X.index, columns=["green", "blue", "red"]
        ),
        ["blue", "red", "green"],
    )
    ensemble = FittedClassifierEnsemble([None, a, None, b], weights=[0, 1, 0, 3])
    r = ensemble.predict_disagreement(X, return_members=True)
    assert a.calls == b.calls == 1
    np.testing.assert_array_equal(r.classes, labels)
    np.testing.assert_allclose(r.weights, [0.25, 0.75])
    np.testing.assert_array_equal(r.member_probabilities[:, 0], a.values)
    np.testing.assert_array_equal(r.member_probabilities[:, 1], [[0, 0, 1], [0, 1, 0]])
    np.testing.assert_array_equal(r.probabilities, ensemble.predict_proba(X))
    np.testing.assert_allclose(r.disagreement, [-r.weights @ np.log(r.weights), 0])
    r.classes[0] = "blue"
    r.weights[0] = 1
    np.testing.assert_array_equal(ensemble.classes_, labels)
    np.testing.assert_array_equal(ensemble.predict_proba(X), r.probabilities)


@pytest.mark.parametrize(
    "n,k,keep", [(0, 2, True), (1, 1, False), (1, 2, True), (19, 7, False), (19, 7, True)]
)
def test_js_matches_independent_kl_with_probability_roundoff(n, k, keep):
    rng = np.random.default_rng(n + k)
    p = rng.dirichlet([0.1, 1, 2], (n, k)).astype(np.float16)
    p.setflags(write=False)
    models = [Member(p[:, j], [0, 1, 2]) for j in range(k)]
    model = FittedClassifierEnsemble(models, weights=np.arange(1, k + 1))
    X = np.arange(n)
    r = model.predict_disagreement(X, return_members=keep)
    assert all(m.calls == 1 for m in models)
    np.testing.assert_array_equal(r.probabilities, model.predict_proba(X))
    if keep:
        np.testing.assert_array_equal(r.member_probabilities, p)
    else:
        assert r.member_probabilities is None
    mass = p.astype(float).sum(axis=2)
    kl = rel_entr(p / mass[:, :, None], r.probabilities[:, None]).sum(axis=2)
    np.testing.assert_allclose(
        r.disagreement, np.average(kl, weights=mass * r.weights, axis=1), atol=1e-14
    )
    assert (r.disagreement >= 0).all()
    assert (r.disagreement <= np.log(3) + 1e-14).all()


@pytest.mark.parametrize(
    "n,keep,weights",
    [(0, True, [1]), (1, False, [1]), (23, True, [0, 1, 2]), (23, False, [1e308, 1e308, 1e307])],
)
def test_weighted_population_variance(n, keep, weights):
    rng = np.random.default_rng(42)
    p = rng.normal(size=(n, len(weights)))
    p.setflags(write=False)
    members = [Member(col) for col in p.T]
    ensemble = FittedRegressorEnsemble(members, weights=weights)
    result = ensemble.predict_disagreement(np.arange(n), return_members=keep)
    assert isinstance(result, RegressionDisagreement)
    assert [m.calls for m in members] == [int(w > 0) for w in weights]
    active = p[:, np.array(weights) > 0]
    assert len(result.weights) == active.shape[1]
    np.testing.assert_array_equal(result.mean, ensemble.predict(np.arange(n)))
    expected = np.average(
        (active - result.mean[:, None]) ** 2, weights=result.weights, axis=1
    )
    np.testing.assert_allclose(result.variance, expected, atol=1e-14)
    np.testing.assert_allclose(result.standard_deviation, np.sqrt(expected), atol=1e-14)
    if keep:
        np.testing.assert_array_equal(result.member_predictions, active)
        assert not np.shares_memory(result.member_predictions, p)
    else:
        assert result.member_predictions is None


def test_variance_retains_small_differences_and_rejects_overflow():
    model = FittedRegressorEnsemble([Member([1e16 + j, 1e308]) for j in [0, 2, 4]])
    np.testing.assert_allclose(model.predict_disagreement([0, 1]).variance, [8 / 3, 0])
    model = FittedRegressorEnsemble([Member([1e308]), Member([-1e308])])
    with pytest.raises(ValueError, match="variance"):
        model.predict_disagreement([0])


@pytest.mark.parametrize("classification", [True, False])
def test_diagnostics_share_prediction_validation(classification):
    X = pd.DataFrame({"x": [0, 1]})
    if classification:
        model = Member(pd.DataFrame([[0, 1], [1, 0]], index=[1, 0]), [0, 1])
        ensemble = FittedClassifierEnsemble([model])
    else:
        model = Member(pd.Series([1, 2], index=[1, 0]))
        ensemble = FittedRegressorEnsemble([model])
    with pytest.raises(ValueError, match="index"):
        ensemble.predict_disagreement(X)
    model.values = np.full((2, 2) if classification else 2, np.nan)
    with pytest.raises(ValueError, match="finite"):
        ensemble.predict_disagreement(X)


@pytest.mark.parametrize("reverse", [False, True])
def test_tiny_weight_does_not_destroy_resolution_between_dominant_members(reverse):
    values = [[1e150, -1e308], [1, 1e308], [3, 1e308]]
    weights = [1e-316, 1.0, 1.0]
    if reverse:
        values.reverse()
        weights.reverse()
    ensemble = FittedRegressorEnsemble([Member(v) for v in values], weights=weights)
    r = ensemble.predict_disagreement([1, 2])
    np.testing.assert_allclose(r.variance, [1, 2e300], rtol=1e-6)


def test_identical_distributions_have_zero_disagreement_even_with_roundoff():
    x = np.linspace(0, 1, 1001)
    p = np.column_stack([x, 1 - x])
    m = FittedClassifierEnsemble(
        [Member(p, [0, 1]) for _ in range(3)], weights=[6, 3, 1]
    )
    r = m.predict_disagreement(x)
    np.testing.assert_array_equal(r.disagreement, 0)
    np.testing.assert_array_equal(r.mean_member_entropy, r.ensemble_entropy)


@pytest.mark.parametrize("classification", [False, True])
def test_no_member_storage_on_invalid_flag(classification):
    m = Member([[1, 0]], [0, 1]) if classification else Member([1])
    cls = FittedClassifierEnsemble if classification else FittedRegressorEnsemble
    with pytest.raises(TypeError, match="return_members"):
        cls([m]).predict_disagreement([0], return_members="False")
    assert not m.calls

"""Check inclusive decisions and compare threshold tuning with exhaustive search."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, fbeta_score
from tiny_models import Member

import tabkit as tk
from tabkit.decisions import BinaryDecisionThreshold
from tabkit.ensemble import FittedClassifierEnsemble


def fixed(scores=(0.2, 0.8), classes=(0, 1)):
    return Member(np.column_stack([1 - np.asarray(scores), scores]), np.asarray(classes))


@pytest.mark.parametrize(
    "positive,cutoff", [(None, 0.5), ("alert", 0.25), ("alert", 0), ("ok", 1)]
)
def test_manual_cutoff_includes_equal_scores(positive, cutoff):
    m = fixed([0, 0.25, 0.5, 0.75, 1], ("alert", "ok"))
    rule = BinaryDecisionThreshold(m, positive_label=positive, threshold=cutoff)
    X = np.zeros((5, 1))
    i = 0 if positive == "alert" else 1
    assert rule.positive_label_ == m.classes_[i]
    assert rule.threshold_ == rule.threshold == cutoff
    assert rule.best_score_ is None
    expected = np.where(m.values[:, i] >= cutoff, m.classes_[i], m.classes_[1 - i])
    np.testing.assert_array_equal(rule.predict(X), expected)
    np.testing.assert_array_equal(rule.predict_proba(X), m.values)


@pytest.mark.parametrize(
    "metric,beta,positive",
    [("f1", 1, -3), ("fbeta", 0.5, -3), ("fbeta", 2, 11), ("balanced_accuracy", 1, 11)],
)
def test_matches_exhaustive_sklearn_with_ties_and_imbalance(metric, beta, positive):
    rng = np.random.default_rng(17)
    for count in [1, 32, 63]:
        scores = rng.integers(0, 11, 64) / 10
        m = fixed(scores, (-3, 11))
        y = rng.permutation([-3] * count + [11] * (64 - count))
        X = np.arange(len(y))
        rule = BinaryDecisionThreshold(m, positive_label=positive)
        assert rule.tune(X, y, metric=metric, beta=beta) is rule
        assert m.calls == 1
        p = m.values[:, int(positive == 11)]

        def evaluate(pred, target=y == positive):
            if metric == "balanced_accuracy":
                return balanced_accuracy_score(target, pred)
            return fbeta_score(target, pred, beta=beta)

        candidates = np.unique(p)
        values = np.array([evaluate(p >= t) for t in candidates])
        tied = np.isclose(values, values.max(), atol=1e-14, rtol=0)
        assert rule.threshold_ == candidates[tied][-1]
        assert rule.best_score_ == pytest.approx(values.max())
        assert evaluate(rule.predict(X) == positive) == pytest.approx(values.max())


@pytest.mark.parametrize(
    "metric,scores,y,expected",
    [
        ("f1", [0.9, 0.5, 0.3, 0.3], [1, 0, 1, 0], 0.9),
        ("balanced_accuracy", [0.9, 0.7, 0.3, 0.1], [1, 0, 1, 0], 0.9),
        ("balanced_accuracy", [0.4, 0.4], [1, 0], 0.4),
        ("fbeta", [0, 0], [1, 0], 0),
        ("fbeta", [1, 1], [0, 1], 1),
    ],
)
def test_highest_observed_cutoff_on_equal_optima(metric, scores, y, expected):
    rule = BinaryDecisionThreshold(fixed(scores)).tune(range(len(y)), y, metric=metric)
    assert rule.threshold == expected


@pytest.mark.parametrize(
    "beta,cutoff", [(1e300, 0.1), (1e-300, 0.9), (2, 0.1), (0.5, 0.9)]
)
def test_beta_trades_precision_for_recall(beta, cutoff):
    rule = BinaryDecisionThreshold(fixed([0.9, 0.8, 0.1]))
    rule.tune(range(3), [1, 0, 1], beta=beta)
    assert rule.threshold_ == cutoff
    assert 0 < rule.best_score_ <= 1


def test_named_columns_align_without_renormalizing_or_mutating():
    X = pd.DataFrame({"x": [1, 2]}, index=[20, 10])
    m = fixed(classes=("no", "yes"))
    m.values = pd.DataFrame({"yes": [0.5, 0.3], "no": [0.500001, 0.7]}, index=X.index)
    old = m.values.copy()
    rule = BinaryDecisionThreshold(m)
    np.testing.assert_array_equal(rule.predict(X), ["yes", "no"])
    rule.tune(X, pd.Series(["yes", "no"], index=X.index))
    assert rule.threshold_ == 0.5 and rule.best_score_ == 1
    pd.testing.assert_frame_equal(m.values, old)
    with pytest.raises(ValueError, match="index"):
        rule.tune(X, pd.Series(["no", "yes"], index=X.index[::-1]))
    m.values = m.values.iloc[::-1]
    with pytest.raises(ValueError, match="index"):
        rule.predict(X)


def test_failed_retune_preserves_last_result_and_manual_override_clears_score():
    model = fixed()
    rule = BinaryDecisionThreshold(model).tune([1, 2], [0, 1])
    model.values[0, 0] = np.nan
    with pytest.raises(ValueError):
        rule.tune([1, 2], [0, 1])
    with pytest.raises(ValueError):
        rule.threshold = -1
    assert rule.threshold_ == 0.8 and rule.best_score_ == 1
    rule.threshold = 0.3
    assert rule.threshold_ == 0.3 and rule.best_score_ is None


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, True, "0.2"])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        BinaryDecisionThreshold(fixed(), threshold=threshold)


@pytest.mark.parametrize("options", [
    {"metric": "auc"}, {"metric": "f1", "beta": 2}, {"metric": "balanced_accuracy", "beta": 2},
    {"beta": np.nan}, {"beta": 0}, {"beta": True},
])
def test_invalid_metric_before_prediction(options):
    m = fixed()
    with pytest.raises(ValueError, match="beta|metric"):
        BinaryDecisionThreshold(m).tune([1, 2], [0, 1], **options)
    assert m.calls == 0


@pytest.mark.parametrize("y", [[0], [0, 0], [1, 2], [[0], [1]], [0, pd.NA], ["0", 1]])
def test_invalid_validation_targets(y):
    m = fixed()
    with pytest.raises(ValueError, match="Validation"):
        BinaryDecisionThreshold(m).tune([1, 2], y)
    assert m.calls == 0


@pytest.mark.parametrize("positive", ["1", pd.NA, [1]])
def test_positive_label_must_be_a_fitted_class(positive):
    with pytest.raises(ValueError, match="positive_label"):
        BinaryDecisionThreshold(fixed(), positive_label=positive)


def test_threshold_requires_binary_classes():
    with pytest.raises(ValueError, match="binary"):
        BinaryDecisionThreshold(fixed(classes=(1, 2, 3)))


def test_unfitted_invalid_and_changed_classifier():
    with pytest.raises(NotFittedError):
        BinaryDecisionThreshold(LogisticRegression())
    with pytest.raises(TypeError, match="predict_proba"):
        BinaryDecisionThreshold(object())
    m = fixed()
    rule = BinaryDecisionThreshold(m)
    m.classes_ = m.classes_[::-1]
    with pytest.raises(ValueError, match="order"):
        rule.predict([1, 2])
    assert m.calls == 0


def test_malformed_probability_outputs():
    rule = BinaryDecisionThreshold(Member([[0.5, 0.5]], [0, 1]))
    with pytest.raises(ValueError, match="per row"):
        rule.predict([1, 2])
    with pytest.raises(ValueError, match="per row"):
        rule.tune([1, 2], [0, 1])


@pytest.mark.parametrize("ensemble", [True, False])
def test_native_classifier_and_fitted_ensemble(tiny_weights, ensemble):
    X = pd.DataFrame({"x": np.random.default_rng(42).normal(size=60)})
    y = np.where(X.x > 0, "yes", "no")
    m = tk.AutoModel.from_name(
        "Kumo-Small",
        task="classification",
        weights=tiny_weights,
        device="cpu",
        num_estimators=1,
    ).fit(X[:30], y[:30])
    other = LogisticRegression().fit(X[:30], y[:30])
    model = FittedClassifierEnsemble([m, other], weights=[2, 1]) if ensemble else m
    before = model.predict_proba(X[50:])
    rule = BinaryDecisionThreshold(model, positive_label="no").tune(X[30:50], y[30:50])
    np.testing.assert_array_equal(rule.predict_proba(X[50:]), before)
    np.testing.assert_array_equal(
        rule.predict(X[50:]), np.where(before[:, 0] >= rule.threshold_, "no", "yes")
    )
    m.fit(X[:30], y[:30])
    with pytest.raises(NotFittedError):
        rule.predict(X[50:])


@pytest.mark.parametrize("beta", [1e-300, 1e300])
def test_perfect_cutoff_remains_optimal_even_at_extreme_beta(beta):
    # Only the third cutoff recovers all three positives without false alarms.
    m = fixed([0.9, 0.8, 0.7, 0.6])
    rule = BinaryDecisionThreshold(m).tune(range(4), [1, 1, 1, 0], beta=beta)
    assert rule.threshold_ == 0.7
    assert rule.best_score_ == 1.0

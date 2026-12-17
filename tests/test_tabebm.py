import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier

import tabkit as tk
from tabkit.tabebm import TabEBM
from tabkit.tabebm.sampler import _corners, _logits


class Quadratic(BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_logits_tensor(self, q):
        return -q.square().sum(1, keepdim=True).expand(-1, 2)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 21])
def test_surrogates(n):
    p = _corners(n, 5.0, np.random.default_rng(0))
    assert len(np.unique(p, axis=0)) == (2 if n == 1 else 4)
    assert (p.mean(axis=0) == 0).all() and (abs(p) == 5).all()


@pytest.mark.parametrize("step", [0.01, 0.1, 0.5])
def test_exact_gradient_update_and_constants(step):
    X = np.array([[1.0, 7.0], [-1.0, 7.0]])
    base = Quadratic()
    with torch.no_grad():
        out = TabEBM(base).generate(
            X,
            ["b", "a"],
            4,
            sgld_steps=1,
            sgld_step_size=step,
            starting_point_noise_std=0,
            sgld_noise_std=0,
        )
    for label, sign in (("a", -1), ("b", 1)):
        np.testing.assert_allclose(out[label][:, 0], sign * (1 - 2 * step))
        assert (out[label][:, 1] == 7).all()
    assert not hasattr(base, "classes_")


def test_stable_energy():
    logits = torch.tensor(
        [[1000.0, 999.0], [-1000.0, -1001.0]], dtype=torch.float64, requires_grad=True
    )
    energy = TabEBM.compute_energy(logits)
    np.testing.assert_allclose(
        energy.detach(), -np.logaddexp.reduce(logits.detach().numpy(), axis=1)
    )
    torch.testing.assert_close(
        torch.autograd.grad(energy.sum(), logits)[0], -logits.softmax(1)
    )


@pytest.mark.parametrize("name", ["Kumo-Small", "TabFM"])
@pytest.mark.parametrize("members", [1, 2])
def test_native_raw_logits_gradients_and_reproducible_sampling(
    tiny_weights, name, members
):
    m = tk.AutoModel.from_name(
        name,
        task="classification",
        device="cpu",
        num_estimators=members,
        weights=tiny_weights,
        query_batch_size=2,
        **({"forward_numerics": "sdm"} if name == "TabFM" else {}),
    )
    X = np.random.default_rng(10).normal(size=(32, 3))
    y = np.arange(len(X)) % 2
    fitted = m.fit(X, y)
    q = torch.tensor(X[:5], dtype=torch.float32, requires_grad=True)
    before = m.predict_proba(X[:5])
    logits = _logits(fitted, q)
    assert logits.shape == (5, 2)
    output = fitted.predict_tensor(q, return_logits=True, return_members=True)
    torch.testing.assert_close(output.logits, logits)
    torch.testing.assert_close(output.member_logits.mean(0), logits)
    assert output.member_logits.shape == (members, 5, 2)
    np.testing.assert_allclose(output.probabilities.detach(), before, atol=1e-6)
    assert torch.autograd.grad(output.member_logits.square().sum(), q)[0].isfinite().all()
    (grad,) = torch.autograd.grad(TabEBM.compute_energy(logits).sum(), q)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    gen = TabEBM(m)
    a = gen.generate(X, y, 3, sgld_steps=2)
    b = gen.generate(X, y, 3, sgld_steps=2)
    for k in (0, 1):
        assert a[k].shape == (3, 3) and np.isfinite(a[k]).all()
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(before, m.predict_proba(X[:5]))


def test_one_dimension_seed_and_global_rng():
    m = TabEBM(Quadratic())
    state = np.random.get_state()
    X = np.arange(12.0)[:, None]
    a, b, c = [
        m.generate(X, np.arange(12) % 2, 7, sgld_steps=3, seed=s) for s in [2, 2, 7]
    ]
    np.testing.assert_array_equal(a[0], b[0])
    assert not np.array_equal(a[0], c[0])
    np.testing.assert_equal(np.random.get_state(), state)


@pytest.mark.parametrize(
    "opts",
    [
        {"num_samples": 0},
        {"num_samples": True},
        {"seed": -1},
        {"sgld_steps": 0},
        {"sgld_steps": 1.5},
        {"distance_negative_class": 0},
        {"sgld_step_size": np.inf},
        {"sgld_noise_std": -1},
        {"starting_point_noise_std": np.nan},
    ],
)
def test_invalid_settings(opts):
    with pytest.raises(ValueError):
        TabEBM(Quadratic()).generate([[1], [2]], [0, 1], **{"num_samples": 1, **opts})


@pytest.mark.parametrize(
    "X,y",
    [
        ([[np.nan], [1]], [0, 1]),
        ([1, 2], [0, 1]),
        ([["a"], ["b"]], [0, 1]),
        ([[0], [1]], [0]),
        ([[0], [1]], [None, 1]),
        (pd.DataFrame({"x": [1, 2]}), pd.Series([1, 2], index=[1, 0])),
    ],
)
def test_invalid_input(X, y):
    with pytest.raises(ValueError):
        TabEBM(Quadratic()).generate(X, y, 2)


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(2),
        torch.zeros(3, 3),
        torch.tensor([[0.0, np.inf]]),
        torch.zeros(2, 2, dtype=torch.long),
        np.zeros((2, 2)),
    ],
)
def test_bad_logits(bad):
    with pytest.raises(ValueError):
        TabEBM.compute_energy(bad)


def test_no_probability_substitution_or_leaked_capture():
    with pytest.raises(TypeError, match="differentiable"):
        TabEBM(DecisionTreeClassifier()).generate([[1], [2]], [0, 1], 2)

    class Broken:
        def predict_logits_tensor(self, q):
            raise RuntimeError("forward error")

    with pytest.raises(RuntimeError, match="forward error"):
        _logits(Broken(), torch.ones(2, 1))
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"):
        TabEBM(Quadratic()).generate([[1], [2]], [0, 1], 2)


@pytest.mark.parametrize("labels", [[1, "1", "x"], [2**53 + 1, 2**53, 3.0]])
def test_reject_lossy_label_coercion(labels):
    with pytest.raises(ValueError, match="coercion"):
        TabEBM(Quadratic()).generate([[0], [1], [2]], labels, 1, sgld_steps=1)


def test_keep_tuple_class_keys():
    out = TabEBM(Quadratic()).generate(
        [[1], [2], [3]], ("a", "a", "b"), 2, sgld_steps=1
    )
    assert set(out) == {"a", "b"}


@pytest.mark.parametrize(
    "failure", ["classes", "detached", "wrong length", "unused", "gradient"]
)
def test_invalid_adapter_contract(failure):
    class Broken(Quadratic):
        def fit(self, X, y):
            super().fit(X, y)
            if failure == "classes":
                self.classes_ = np.array([0])
            return self

        def predict_logits_tensor(self, q):
            if failure == "detached":
                return super().predict_logits_tensor(q.detach())
            if failure == "wrong length":
                return super().predict_logits_tensor(q[:1])
            if failure == "unused":
                return torch.ones(len(q), 2, requires_grad=True)
            if failure == "gradient":
                q.register_hook(lambda g: torch.full_like(g, float("nan")))
            return super().predict_logits_tensor(q)

    with pytest.raises(ValueError, match="classifier|energy|gradient|connected"):
        TabEBM(Broken()).generate([[1], [2]], [0, 1], 2, sgld_steps=1)


def test_adapter_must_expose_logits():
    class Probabilities:
        def predict_tensor(self, q):
            return q.softmax(1)

    with pytest.raises(TypeError, match="logits"):
        _logits(Probabilities(), torch.zeros(2, 2))


def test_sampler_overflow_is_reported():
    with pytest.raises(ValueError, match="Non-finite sample"):
        TabEBM(Quadratic()).generate(
            [[1], [2]],
            [0, 1],
            2,
            sgld_steps=1,
            sgld_step_size=3e38,
            starting_point_noise_std=0,
        )
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="standardize"):
        TabEBM(Quadratic()).generate([[1e308], [1e308]], [0, 1], 2, sgld_steps=1)


def test_sampler_pickle_roundtrip():
    X = np.array([[-1.0], [1.0]])
    sampler = TabEBM(Quadratic())
    restored = pickle.loads(pickle.dumps(sampler))
    assert isinstance(restored, TabEBM)
    expected = sampler.generate(X, [0, 1], 3, seed=7, sgld_steps=2)
    actual = restored.generate(X, [0, 1], 3, seed=7, sgld_steps=2)
    for label in expected:
        np.testing.assert_allclose(actual[label], expected[label])


def test_decimal_constant_feature_stays_exact():
    X = np.column_stack((np.arange(12.0), np.full(12, 0.1)))
    samples = TabEBM(Quadratic()).generate(
        X, np.arange(12) % 2, 6, sgld_steps=3, sgld_noise_std=1.0
    )
    for rows in samples.values():
        np.testing.assert_array_equal(rows[:, 1], np.full(6, 0.1))

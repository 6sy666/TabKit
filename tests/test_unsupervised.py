import pickle
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression

import tabkit as tk
from tabkit.unsupervised import UnsupervisedModel, simple_impute


def make(**kw):
    return UnsupervisedModel(LogisticRegression(), LinearRegression(), **kw)


@pytest.fixture
def mixed():
    x = np.arange(20, dtype=float)
    return pd.DataFrame(
        {
            "x": x,
            "name": pd.Categorical(np.where(x < 10, "a", "b")),
            "value": x * 2 + 1,
            "fixed": 5.0,
        }
    )


@pytest.mark.parametrize("sample", [True, False])
def test_mixed_imputation_without_mutation(mixed, sample):
    query = mixed.iloc[[2, 17]].copy()
    query.iloc[0, 1] = np.nan
    query.iloc[1, 2] = np.nan
    before = query.copy()
    model = make().fit(mixed)
    filled = model.impute(query, sample=sample, dag={0: [], 1: [0], 2: [0], 3: []})
    pd.testing.assert_frame_equal(before, query)
    assert not filled.isna().any().any()
    pd.testing.assert_frame_equal(filled.where(query.notna()), query, check_dtype=False)
    if not sample:
        assert filled.iloc[0, 1] == "a"
        assert filled.iloc[1, 2] == pytest.approx(35.0)
    assert not hasattr(model.regressor, "coef_")


def test_missing_training_and_query_no_leakage(mixed):
    mixed.iloc[0, 1] = np.nan
    mixed.iloc[10, 2] = np.nan
    out = simple_impute(
        mixed, classifier=LogisticRegression(), regressor=LinearRegression()
    )
    assert out.notna().all().all()
    model = make().fit(mixed)
    q = mixed.iloc[[10]].copy()
    one = model.impute(q)
    mixed.iloc[3, 0] = 10000
    two = model.impute(pd.concat([q, mixed.iloc[[3]]]))
    pd.testing.assert_frame_equal(one, two.iloc[:1])


@pytest.mark.parametrize("dag", [None, {0: [], 1: [0], 2: [0], 3: []}])
def test_generate_replay_and_seed(mixed, dag):
    orig = deepcopy(dag)
    a = make(random_state=123).fit(mixed)
    result = a.generate_synthetic_data(31, dag=dag)
    assert result.shape == (31, 4) and result.columns.equals(mixed.columns)
    assert set(result.name) <= set(mixed.name) and (result.fixed == 5).all()
    assert np.isfinite(result.value).all()
    pd.testing.assert_frame_equal(result, a.generate_synthetic_data(31, dag=dag))
    assert not result.equals(
        make(random_state=10).fit(mixed).generate_synthetic_data(31, dag=dag)
    )
    assert dag == orig


def test_dag_uses_only_direct_parents(mixed):
    class Probe(BaseEstimator):
        def fit(self, X, y):
            self.n_features_in_ = X.shape[1]
            np.testing.assert_array_equal(X, mixed[["value"]].to_numpy())
            return self

        def predict(self, X):
            return X[:, 0]

    m = UnsupervisedModel(None, Probe()).fit(mixed)
    dag = {0: [2], 1: [], 2: [], 3: []}
    a = m.impute(mixed.assign(x=np.nan), dag=dag)
    np.testing.assert_array_equal(a.x, mixed.value)


def test_exact_root_density_and_outlier_direction():
    X = np.array([[1, 0], [2, 1], [3, 1], [4, 1]], dtype=float)
    q = np.array([[2, 1], [2, 0], [10, 0]])
    scores = make(categorical_features=[1]).fit(X).outliers(q, dag={0: [], 1: []})
    np.testing.assert_allclose(
        scores, norm.logpdf(q[:, 0], 2.5, X[:, 0].std()) + np.log([0.75, 0.25, 0.25])
    )
    assert scores[0] > scores[1] > scores[2]


def test_random_orders_are_log_mean_densities(mixed):
    from scipy.special import logsumexp

    m = make(random_state=7).fit(mixed)
    rng = np.random.default_rng(7)
    pieces = []
    for _ in range(4):
        order = rng.permutation(4).tolist()
        pieces.append(
            m.outliers(mixed, dag={j: order[:i] for i, j in enumerate(order)})
        )
    np.testing.assert_allclose(
        m.outliers(mixed, n_permutations=4), logsumexp(pieces, axis=0) - np.log(4)
    )


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {0: []},
        {0: [1], 1: [0]},
        {0: [0], 1: []},
        {0: [], 1: [2]},
        {0: [], 1: [0, 0]},
        {0: [], 1: [True]},
        {0: None, 1: []},
        [[], []],
    ],
)
def test_invalid_graph(bad):
    m = make().fit([[1, 2], [2, 3]])
    with pytest.raises(ValueError, match="DAG"):
        m.generate_synthetic_data(3, dag=bad)


@pytest.mark.parametrize("n", [True, 0, -1, 2.5])
def test_invalid_counts(n):
    m = make().fit([[1], [2]])
    with pytest.raises(ValueError):
        m.generate_synthetic_data(n)
    with pytest.raises(ValueError):
        m.outliers([[1]], n_permutations=n)


@pytest.mark.parametrize(
    "x",
    [
        [[np.inf]],
        [[np.nan]],
        [[1j]],
        [],
        [1, 2],
        pd.DataFrame([[1, 2]], columns=["x", "x"]),
    ],
)
def test_invalid_reference(x):
    with pytest.raises(ValueError):
        make().fit(x)


def test_unfitted_and_query_contract(mixed):
    with pytest.raises(NotFittedError):
        make().impute(mixed)
    model = make().fit(mixed)
    for bad in (
        mixed.iloc[:, ::-1],
        mixed.assign(name="unseen"),
        mixed.assign(x=np.inf),
    ):
        with pytest.raises(ValueError):
            model.impute(bad)
    with pytest.raises(ValueError):
        model.outliers(mixed.assign(x=np.nan))
    with pytest.raises(TypeError):
        model.impute(mixed, sample=1)
    for bad in [[-1], [1, 1], [True], [4]]:
        with pytest.raises(ValueError):
            make(categorical_features=bad).fit(mixed)


@pytest.mark.parametrize("task", ["distribution", "point"])
def test_native_mixed_and_density(tiny_weights, task):
    def base(kind):
        return tk.AutoModel.from_name(
            "Kumo-Small" if task == "distribution" else "TabFM",
            task=kind,
            device="cpu",
            weights=tiny_weights,
            num_estimators=1,
        )

    x = np.random.default_rng(1).normal(size=(45, 3))
    x[:, 1] = np.arange(45) % 2
    m = UnsupervisedModel(
        base("classification"), base("regression"), categorical_features=[1]
    ).fit(x)
    dag = {0: [], 1: [0], 2: [0, 1]}
    q = x[:5].copy()
    q[:2, 1] = np.nan
    q[2:, 2] = np.nan
    assert np.isfinite(m.impute(q, dag=dag)).all()
    assert np.isfinite(m.generate_synthetic_data(5, dag=dag)).all()
    assert np.isfinite(m.outliers(x[:5], dag=dag)).all()


def test_empirical_categorical_root_and_integer_labels():
    X = np.array([[100], [100], [200]])
    m = make(categorical_features=[0]).fit(X)
    assert m.impute([[np.nan]]).item() == 100
    assert set(m.generate_synthetic_data(100).ravel()) == {100, 200}
    np.testing.assert_allclose(m.outliers(X), np.log([2 / 3, 2 / 3, 1 / 3]))


def test_nullable_missing_and_duplicate_index():
    train = pd.DataFrame(
        {
            "x": pd.Series([2, 3, None, 7], dtype="Int64"),
            "kind": pd.Series(["a", "b", "a", None], dtype="string"),
        }
    )
    train.index = [4, 4, 7, 2]
    a = make().fit(train).impute(train)
    assert a.notna().all().all() and a.index.equals(train.index)
    assert a.x.iloc[0] == 2 and a.kind.iloc[1] == "b"


def test_preserve_observed_large_integers():
    large = 2**60
    data = pd.DataFrame(
        {"id": [large + 1, large + 2, large + 3], "x": [1.0, np.nan, 3.0]}
    )
    model = make().fit(data)
    filled = model.impute(data)
    pd.testing.assert_series_equal(filled.id, data.id)
    q = data.astype({"id": "Int64"})
    q.loc[1, "id"] = pd.NA
    filled = model.impute(q)
    assert [int(filled.id.iloc[i]) for i in [0, 2]] == [large + 1, large + 3]
    assert not filled.isna().any().any()


def test_mixed_object_array_keeps_numeric_predictors():
    x = np.array(
        [[1.0, "a", 3.0], [2.0, "a", 5.0], [3.0, "b", 7.0], [4.0, "b", 9.0]],
        dtype=object,
    )
    model = make().fit(x)
    assert set(model.categories_) == {1}
    q = np.array([[2.5, None, None]], dtype=object)
    out = model.impute(q, dag={0: [], 1: [0], 2: [0]})
    assert out[0, 0] == 2.5 and out[0, 2] == pytest.approx(6)
    assert out[0, 1] in ("a", "b")


def test_unknown_numeric_and_no_silent_empty_string_fill():
    m = make().fit([[1], [2], [3]])
    with pytest.raises(ValueError):
        m.impute([[""]])


@pytest.mark.parametrize("seed", [-1, False, 0.1])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="random_state"):
        make(random_state=seed).fit([[1.0], [2.0]])


def test_invalid_conditional_outputs(mixed):
    class BadDistribution(BaseEstimator):
        def fit(self, X, y):
            return self

        def predict_distribution(self, X):
            return self

        def as_distribution(self):
            return self

        def quantile(self, q):
            return np.array([np.nan])

    with pytest.raises(ValueError, match="finite"):
        UnsupervisedModel(None, BadDistribution()).fit(mixed).impute(
            mixed.assign(value=np.nan)
        )

    class BadClass(LogisticRegression):
        def fit(self, X, y):
            super().fit(X, y)
            self.classes_ += 2
            return self

    with pytest.raises(ValueError, match="categorical classes"):
        UnsupervisedModel(BadClass(), None).fit(mixed).impute(mixed.assign(name=None))


def test_constant_zero_feature_and_no_cross_query_conditioning():
    m = make().fit([[0.0], [0.0]])
    np.testing.assert_array_equal(m.impute([[np.nan], [8.0]]), [[0.0], [8.0]])
    np.testing.assert_array_equal(m.generate_synthetic_data(2), [[0.0], [0.0]])


def test_fitted_model_pickle_roundtrip(mixed):
    model = make().fit(mixed)
    query = mixed.iloc[:4].copy()
    query.iloc[0, 1] = np.nan
    restored = pickle.loads(pickle.dumps(model))
    assert isinstance(restored, UnsupervisedModel)
    pd.testing.assert_frame_equal(restored.impute(query), model.impute(query))


@pytest.mark.parametrize("categorical", [True, False])
@pytest.mark.parametrize("gap_in_id", [True, False])
def test_list_imputation_preserves_large_ids(categorical, gap_in_id):
    ids = [2**60 + 1, 2**60 + 2]
    X = [[ids[0], 0.25], [ids[1], 1.5], [None if gap_in_id else ids[0], 2.0]]
    model = make(categorical_features=[0] if categorical else ()).fit(X)
    if categorical:
        assert model.categories_[0].tolist() == ids
    out = model.impute(X, dag={0: [], 1: []})
    assert [int(v) for v in out[:2, 0]] == ids
    if categorical:
        assert int(out[2, 0]) in ids
        generated = model.generate_synthetic_data(5, dag={0: [], 1: []})
        assert all(int(v) in ids for v in generated[:, 0])


def test_native_column_conditionals_release_only_temporary_fits(tiny_weights, mixed):
    options = dict(device="cpu", weights=tiny_weights, n_jobs=1, num_estimators=1)
    clf, reg = (
        tk.AutoModel.from_name("Kumo-Small", task=task, **options)
        for task in ("classification", "regression")
    )
    reference = mixed.copy()
    reference.iloc[0, 1] = reference.iloc[1, 2] = np.nan
    query = reference.iloc[:2].copy()
    model = UnsupervisedModel(clf, reg, categorical_features=[1]).fit(reference)
    fits = []
    with tk.inference_callback(fits.append, stages="context"):
        filled = model.impute(query)
    assert not filled.isna().any().any()
    assert clf.backend_ is None and reg.backend_ is None
    assert len(fits) == 2 and all(len(f.value[0]) == len(reference) - 1 for f in fits)

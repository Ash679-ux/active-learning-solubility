import numpy as np
import pytest

import active_learning as al


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] - 0.5 * X[:, 1] ** 2 + rng.normal(scale=0.1, size=300)
    return X[:240], y[:240], X[240:], y[240:]


@pytest.mark.parametrize("surrogate", ["GP", "RF"])
@pytest.mark.parametrize("strategy", ["random", "uncertainty", "greedy", "ucb", "ei"])
def test_no_repeats_and_budget(toy, strategy, surrogate):
    X, y, Xt, yt = toy
    _, measured = al.run_loop(X, y, strategy, surrogate, seed=0, X_test=Xt, y_test=yt, budget=40)
    assert len(measured) == 40
    assert len(set(measured)) == 40
    assert all(0 <= i < len(y) for i in measured)  # only pool rows, never test rows


def test_test_set_never_offered():
    df, _ = al.load_pool()
    data = al.prepare(df, "A")
    test_rows = set(np.flatnonzero(al.scaffold_split(df)))
    assert test_rows.isdisjoint(data["pool_index"])
    pool_scaffolds = set(df["scaffold"].iloc[data["pool_index"]])
    test_scaffolds = set(df["scaffold"].iloc[list(test_rows)])
    assert pool_scaffolds.isdisjoint(test_scaffolds)


@pytest.mark.parametrize("surrogate", ["GP", "RF"])
def test_reproducible(toy, surrogate):
    X, y, Xt, yt = toy
    a = al.run_loop(X, y, "ucb", surrogate, seed=3, X_test=Xt, y_test=yt, budget=35)
    b = al.run_loop(X, y, "ucb", surrogate, seed=3, X_test=Xt, y_test=yt, budget=35)
    assert a == b

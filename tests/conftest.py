import numpy as np
import pandas as pd
import pytest

from fairaudit.synthetic import make_synthetic


@pytest.fixture(scope="session")
def syn():
    return make_synthetic(n=1500, seed=3)


@pytest.fixture(scope="session")
def toy_adult_like():
    """Small dataset with text columns and missing values, to exercise every stage."""
    rng = np.random.default_rng(0)
    n = 1200
    from fairaudit.datasets import Dataset

    X = pd.DataFrame({
        "age": rng.integers(18, 70, n).astype(float),
        "hours": rng.normal(40, 10, n),
        "gain": rng.exponential(1, n),
        "work": rng.choice(["priv", "gov", "self", None], n, p=[.6, .2, .15, .05]),
        "edu": rng.choice(["hs", "ba", "ms"], n),
        "sex": rng.choice(["M", "F"], n, p=[.6, .4]),
    })
    s = 0.04 * (X["age"] - 40) + 0.03 * (X["hours"] - 40) + (X["edu"] == "ba") * 0.8 + (X["edu"] == "ms") * 1.4
    y = (rng.random(n) < 1 / (1 + np.exp(-s))).astype(int)
    return Dataset("toy", X, y, "sex", lambda v: (v == "M").values,
                   lambda v: v.map(lambda t: "F" if t == "M" else "M"), test_size=0.3)

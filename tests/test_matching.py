import numpy as np
import pandas as pd

from fairaudit import matching as MT


def test_pairs_without_replacement_and_caliper():
    r = np.random.default_rng(0)
    n = 600
    a = (r.random(n) < 0.6).astype(int)
    logit = r.normal(size=n) + 0.5 * a
    un, pr = MT.match_pairs(logit, a, caliper_sd=0.2, seed=0)
    assert len(un) == len(pr) > 0
    assert len(set(un)) == len(un) and len(set(pr)) == len(pr)  # no replacement
    assert (a[un] == 0).all() and (a[pr] == 1).all()
    caliper = 0.2 * logit.std()
    assert (np.abs(logit[un] - logit[pr]) <= caliper + 1e-12).all()


def test_smd_zero_for_identical_groups():
    cov = pd.DataFrame({"x": np.arange(10.0)})
    idx = np.arange(10)
    assert (MT.standardized_mean_difference(cov, idx, idx) == 0).all()


def test_matching_is_deterministic():
    r = np.random.default_rng(1)
    a = (r.random(300) < 0.5).astype(int)
    logit = r.normal(size=300)
    first = MT.match_pairs(logit, a, seed=4)
    second = MT.match_pairs(logit, a, seed=4)
    assert all((x == y).all() for x, y in zip(first, second))

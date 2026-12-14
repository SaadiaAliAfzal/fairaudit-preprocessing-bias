import numpy as np
import pytest

from fairaudit import metrics as M


def _random_case(seed, n=400):
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, n)
    p = np.where(r.random(n) < 0.8, y, 1 - y)
    q = np.where(r.random(n) < 0.7, y, 1 - y)
    a = r.integers(0, 2, n)
    return y, p, q, a


@pytest.mark.parametrize("seed", range(5))
def test_pf_equals_metric_difference(seed):
    """PF(m) = m(P) - m(P*) for the four group metrics (Eq. 3)."""
    y, p, q, a = _random_case(seed)
    pf = M.pf_metrics(y, p, q, a)
    sp, sq = M.standard_metrics(y, p, a), M.standard_metrics(y, q, a)
    for k in M.METRIC_NAMES:
        assert pf[k] == pytest.approx(sp[k] - sq[k], abs=1e-12), k


@pytest.mark.parametrize("seed", range(5))
def test_erd_identity(seed):
    """ERD is the balanced average of the two error-rate differences, so PF(ERD) = PF(AOD) - PF(EOD)."""
    y, p, q, a = _random_case(seed)
    pf = M.pf_metrics(y, p, q, a)
    assert pf["ERD"] == pytest.approx(pf["AOD"] - pf["EOD"], abs=1e-12)


def test_pf_range():
    y, p, q, a = _random_case(1)
    pf = M.pf_metrics(y, p, q, a)
    for k in M.METRIC_NAMES:
        assert -2 <= pf[k] <= 2


def test_flip_indicators_antisymmetry():
    y, p, q, _ = _random_case(2)
    f = M.flip_indicators(y, p, q)
    assert np.array_equal(f["fn"], -f["tp"])
    assert set(np.unique(f["spd"])) <= {-1, 0, 1}


def test_empty_group_gives_nan():
    y, p, q, a = _random_case(3)
    pf = M.pf_metrics(y, p, q, np.ones_like(a))
    assert np.isnan(pf["SPD"])


def test_volatility_closure_and_no_state4():
    y, p, q, _ = _random_case(4)
    st = M.volatility_states(y, p, q)
    c = M.volatility_counts(st)
    assert sum(c) == len(y)
    assert c[2] + c[3] == int(np.sum(p != y))  # definition of state 2 and 3
    assert set(np.unique(st)) <= {0, 1, 2, 3}


def test_counterfactual_bounds():
    r = np.random.default_rng(0)
    p, pf_, q, qf = (r.integers(0, 2, 500) for _ in range(4))
    assert -1 <= M.counterfactual_shift(p, pf_, q, qf) <= 1
    # Extreme cases hit the bounds exactly.
    z, o = np.zeros(10, int), np.ones(10, int)
    assert M.counterfactual_shift(z, o, z, z) == 1.0
    assert M.counterfactual_shift(z, z, z, o) == -1.0


def test_mean_ci():
    m, lo, hi = M.mean_ci([1.0, 2.0, 3.0, 4.0])
    assert lo < m < hi and m == pytest.approx(2.5)

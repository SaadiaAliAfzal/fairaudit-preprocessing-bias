"""Fairness metrics used by the audit framework.

The formulas follow Equations 2 to 6 of the paper.

Conventions
-----------
* ``y``      : true labels, 1 = favourable outcome.
* ``p``      : predictions of the full pipeline P.
* ``q``      : predictions of the ablated pipeline P* (one stage replaced).
* ``a``      : group indicator, 1 = privileged, 0 = unprivileged.
* Every group difference is "unprivileged minus privileged".

Notes
-----
1. The false-negative indicator follows Equation 2d (the negative of the true-positive indicator).
2. ERD is the balanced error-rate difference, with the factor 1/2 of Table 2, so every PF value lies in [-2, 2].
3. A group with no eligible instances gives ``nan``, not 0.
4. The counterfactual shift follows Equations 5 and 6: a difference of two rates, so it lies in [-1, 1].
"""

from __future__ import annotations

import numpy as np

METRIC_NAMES = ("SPD", "EOD", "AOD", "ERD")


# --------------------------------------------------------------------------
# Signed flip indicators (Equations 2a to 2d)
# --------------------------------------------------------------------------
def flip_indicators(y, p, q):
    """Return the signed indicators of Equations 2a to 2d.

    +1 means the stage (present in P, absent in P*) adds the event; -1 means
    it removes the event.

    * ``spd`` : +1 if p = 1 and q = 0, -1 if p = 0 and q = 1 (all instances).
    * ``tp``  : the same, only for y = 1 (Equation 2b).
    * ``fp``  : the same, only for y = 0 (Equation 2c).
    * ``fn``  : +1 if y = 1, p = 0, q = 1 (Equation 2d); this equals ``-tp``.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(int)
    q = np.asarray(q).astype(int)
    spd = ((p == 1) & (q == 0)).astype(int) - ((p == 0) & (q == 1)).astype(int)
    pos = y == 1
    neg = y == 0
    tp = np.where(pos, spd, 0)
    fp = np.where(neg, spd, 0)
    fn = np.where(pos, -spd, 0)
    return {"spd": spd, "tp": tp, "fp": fp, "fn": fn}


def _rate(values, selection):
    """Mean of ``values`` over ``selection``; nan if the selection is empty."""
    n = int(selection.sum())
    return float(values[selection].sum() / n) if n > 0 else float("nan")


def pf_metrics(y, p, q, a, mask=None):
    """Prediction Fairness scores PF(m) of Equation 3 for m in SPD, EOD, AOD, ERD.

    Parameters
    ----------
    mask : optional boolean array.
        If given, only these instances are used, and all denominators are
        computed inside the subset. This gives the "local" scores
        (Section 3.6) and the matched, confounder-adjusted scores (Eq. 4).
    """
    y = np.asarray(y).astype(int)
    a = np.asarray(a).astype(int)
    keep = np.ones(len(y), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    d = flip_indicators(y, p, q)

    out = {}
    groups = {"u": keep & (a == 0), "p": keep & (a == 1)}
    pos, neg = y == 1, y == 0
    rates = {}
    for g, sel in groups.items():
        rates[g] = {
            "spd": _rate(d["spd"], sel),
            "tp": _rate(d["tp"], sel & pos),
            "fp": _rate(d["fp"], sel & neg),
            "fn": _rate(d["fn"], sel & pos),
        }
    u, pr = rates["u"], rates["p"]
    out["SPD"] = u["spd"] - pr["spd"]
    out["EOD"] = u["tp"] - pr["tp"]
    out["AOD"] = 0.5 * ((u["tp"] - pr["tp"]) + (u["fp"] - pr["fp"]))
    out["ERD"] = 0.5 * ((u["fp"] - pr["fp"]) + (u["fn"] - pr["fn"]))
    out["n_unprivileged"] = int(groups["u"].sum())
    out["n_privileged"] = int(groups["p"].sum())
    return out


# --------------------------------------------------------------------------
# Standard (single-pipeline) fairness metrics, used to verify Equation 3
# --------------------------------------------------------------------------
def standard_metrics(y, pred, a):
    """Standard group metrics of one pipeline (unprivileged minus privileged).

    ``ERD`` is the balanced error-rate difference, 0.5 x (dFPR + dFNR), which is
    the quantity that Table 2 uses.
    """
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    a = np.asarray(a).astype(int)

    def stats(g):
        s = a == g
        pos, neg = s & (y == 1), s & (y == 0)
        sel = float(pred[s].mean()) if s.any() else float("nan")
        tpr = float(pred[pos].mean()) if pos.any() else float("nan")
        fpr = float(pred[neg].mean()) if neg.any() else float("nan")
        return sel, tpr, fpr, 1.0 - tpr

    su, tu, fu, nu = stats(0)
    sp, tp, fp, npr = stats(1)
    return {
        "SPD": su - sp,
        "EOD": tu - tp,
        "AOD": 0.5 * ((tu - tp) + (fu - fp)),
        "ERD": 0.5 * ((fu - fp) + (nu - npr)),
    }


# --------------------------------------------------------------------------
# Counterfactual metric (Equations 5 and 6)
# --------------------------------------------------------------------------
def counterfactual_violation_rate(pred, pred_flipped):
    """Equation 5, averaged over instances: share whose prediction changes
    when the sensitive attribute is flipped. Lies in [0, 1]."""
    pred = np.asarray(pred)
    pred_flipped = np.asarray(pred_flipped)
    return float(np.mean(pred != pred_flipped))


def counterfactual_shift(pred_full, pred_full_flipped, pred_abl, pred_abl_flipped):
    """Equation 6: violation rate of P minus violation rate of P*.

    Lies in [-1, 1]. A positive value means that the stage increases the
    model's dependence on the sensitive attribute.
    """
    return counterfactual_violation_rate(pred_full, pred_full_flipped) - \
        counterfactual_violation_rate(pred_abl, pred_abl_flipped)


# --------------------------------------------------------------------------
# Volatility Score (Equation 11)
# --------------------------------------------------------------------------
def volatility_states(y, p, q):
    """Return the state (0, 1, 2 or 3) of every instance.

    0 stable: both correct.      1 stage beneficial: only P is correct.
    2 stage detrimental: only P* is correct.      3 persistent error: both wrong.
    In the binary case "both wrong but different" cannot occur.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(int)
    q = np.asarray(q).astype(int)
    pc, qc = p == y, q == y
    state = np.full(len(y), 3, dtype=int)
    state[pc & qc] = 0
    state[pc & ~qc] = 1
    state[~pc & qc] = 2
    return state


def volatility_counts(state):
    """Return [S0, S1, S2, S3]."""
    return [int(np.sum(state == k)) for k in range(4)]


# --------------------------------------------------------------------------
# Confidence intervals across seeds
# --------------------------------------------------------------------------
def mean_ci(values, level=0.95):
    """Mean and t-based confidence interval of a 1-D sample (ignores nan)."""
    from scipy import stats

    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if n == 1:
        return m, float("nan"), float("nan")
    se = float(v.std(ddof=1) / np.sqrt(n))
    h = float(stats.t.ppf(0.5 + level / 2, n - 1) * se)
    return m, m - h, m + h

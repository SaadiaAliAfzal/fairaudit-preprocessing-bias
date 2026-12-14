"""Propensity score matching for the confounder-adjusted metrics (Section 3.3).

Matching is 1:1, without replacement, with a caliper of 0.2 standard deviations of the
propensity logit. Covariate balance is checked with the standardized mean difference (SMD < 0.1).

The propensity score depends only on the test covariates and the sensitive
attribute, not on the pipeline. It is therefore computed once per data split
and reused for every ablation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def covariate_matrix(X: pd.DataFrame, sensitive_col: str) -> pd.DataFrame:
    """Numeric, standardized covariates without the sensitive attribute."""
    cov = pd.get_dummies(X.drop(columns=[sensitive_col]), dtype=float)
    cov = cov.fillna(cov.median(numeric_only=True)).fillna(0.0)
    std = cov.std(ddof=0).replace(0, 1.0)
    return (cov - cov.mean()) / std


def propensity_logit(cov: pd.DataFrame, a: np.ndarray) -> np.ndarray:
    """Logit of P(privileged | covariates), from a logistic regression."""
    model = LogisticRegression(max_iter=1000)
    model.fit(cov.values, a)
    prob = np.clip(model.predict_proba(cov.values)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(prob / (1 - prob))


def match_pairs(logit: np.ndarray, a: np.ndarray, caliper_sd: float = 0.2,
                seed: int = 0, k_candidates: int = 50):
    """1:1 nearest-neighbour matching without replacement, with a caliper.

    Unprivileged instances (a = 0) are matched to privileged ones (a = 1).
    Returns two index arrays of equal length: (unprivileged, privileged).
    """
    logit = np.asarray(logit, dtype=float)
    a = np.asarray(a).astype(int)
    caliper = caliper_sd * float(np.std(logit))
    treated = np.flatnonzero(a == 0)
    control = np.flatnonzero(a == 1)
    if len(treated) == 0 or len(control) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    k = min(k_candidates, len(control))
    nn = NearestNeighbors(n_neighbors=k).fit(logit[control].reshape(-1, 1))
    dist, nbr = nn.kneighbors(logit[treated].reshape(-1, 1))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(treated))  # random order avoids order bias
    used = np.zeros(len(control), dtype=bool)
    t_out, c_out = [], []
    for i in order:
        for d, j in zip(dist[i], nbr[i]):
            if d > caliper:
                break
            if not used[j]:
                used[j] = True
                t_out.append(treated[i])
                c_out.append(control[j])
                break
    return np.array(t_out, dtype=int), np.array(c_out, dtype=int)


def standardized_mean_difference(cov: pd.DataFrame, t_idx, c_idx) -> np.ndarray:
    """Absolute SMD of every covariate between matched groups."""
    t, c = cov.iloc[t_idx], cov.iloc[c_idx]
    pooled = np.sqrt((t.var(ddof=1) + c.var(ddof=1)) / 2).replace(0, np.nan)
    return ((t.mean() - c.mean()).abs() / pooled).fillna(0.0).values


def matched_mask(X: pd.DataFrame, a: np.ndarray, sensitive_col: str,
                 caliper_sd: float = 0.2, seed: int = 0):
    """Matched subset of the test set.

    Returns a dict with the boolean ``mask`` over instances, the number of
    pairs, and balance diagnostics (``max_smd`` and ``share_balanced``, the
    share of covariates with SMD below 0.1).
    """
    cov = covariate_matrix(X, sensitive_col)
    logit = propensity_logit(cov, np.asarray(a).astype(int))
    t_idx, c_idx = match_pairs(logit, a, caliper_sd=caliper_sd, seed=seed)
    mask = np.zeros(len(X), dtype=bool)
    mask[t_idx] = True
    mask[c_idx] = True
    if len(t_idx) > 1:
        smd = standardized_mean_difference(cov, t_idx, c_idx)
        max_smd, share = float(np.max(smd)), float(np.mean(smd < 0.1))
    else:
        max_smd, share = float("nan"), float("nan")
    return {
        "mask": mask,
        "n_pairs": int(len(t_idx)),
        "n_unprivileged": int(np.sum(np.asarray(a) == 0)),
        "max_smd": max_smd,
        "share_balanced": share,
    }

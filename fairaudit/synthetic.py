"""Synthetic experiment: does the framework find a bias of known strength at a known stage?

The consistency identities of the method (the Volatility Score total and the closure of the
decomposition) are definitions, so they cannot show that attributions are correct.
Here the truth is known, because the bias is put there on purpose.

Data
----
* ``x0`` ... ``x5`` are independent standard normal features; 5% of the values of
  ``x3`` to ``x5`` are removed completely at random (so the imputer has work to do).
* ``group`` is independent of every feature and of the label (1 = privileged).
* The label depends on ``x0``, ``x1`` and ``x2`` only. So the data contain no
  group bias, and a pipeline without the injected stage should show none.
* The classifier never sees ``group`` (``sensitive_is_feature=False``).

Injected bias
-------------
A stage called ``inject_bias`` lowers the first two numeric columns of the
unprivileged group by ``strength`` standard deviations, in training and in
test data. It is inserted at a chosen position in a pipeline of five stages
(four neutral stages: imputation, standard scaling, SelectKBest and PCA).
Strength 0 is the no-bias control.

What is measured
----------------
* Localisation: in how many seeds is the injected stage strictly larger in |PF_SPD| (or in
  |counterfactual shift|) than every other stage? (Not defined at strength 0.)
* Dose-response: does the estimated effect at the injected stage grow with the
  strength? (Spearman correlation.)
* False attribution: at strength 0, how often does the confidence interval of
  PF_SPD at the injected stage exclude zero? (About 5% is expected.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .audit import run_audit
from .datasets import Dataset
from .pipeline import PipelineSpec
from .stages import STAGE_REGISTRY, Stage, num_cols


class BiasStage(Stage):
    """Lower the first ``n_cols`` numeric columns of the unprivileged group."""

    key = "inject_bias"

    def __init__(self, strength: float = 0.5, n_cols: int = 2):
        super().__init__()
        self.strength, self.n_cols = float(strength), int(n_cols)

    def _fit(self, X, y, a):
        self.cols = num_cols(X)[: self.n_cols]
        self.sd = X[self.cols].std(ddof=0).replace(0, 1.0)

    def transform(self, X, a):
        X = X.copy()
        low = np.asarray(a).astype(int) == 0
        for c in self.cols:
            v = X[c].values.astype(float).copy()
            v[low] -= self.strength * float(self.sd[c])
            X[c] = v
        return X


STAGE_REGISTRY["inject_bias"] = lambda **k: BiasStage(**k)


def make_synthetic(n: int = 4000, seed: int = 0, d: int = 6, p_privileged: float = 0.7,
                   missing: float = 0.05) -> Dataset:
    """Synthetic data without any group bias (see the module description)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"x{i}" for i in range(d)])
    score = 1.2 * X["x0"] + 0.8 * X["x1"] + 0.5 * X["x2"]
    y = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    for c in [f"x{i}" for i in range(3, d)]:
        X.loc[rng.random(n) < missing, c] = np.nan
    X["group"] = (rng.random(n) < p_privileged).astype(int)
    return Dataset("synthetic", X, y, "group", lambda s: (s == 1).values, lambda s: 1 - s,
                   test_size=0.3, sensitive_is_feature=False,
                   notes="Synthetic data with no inherent group bias.")


NEUTRAL_STAGES = [("impute", {}), ("standard", {}), ("selectk", {"k": 4}), ("pca", {"variance": 0.95})]


def synthetic_spec(strength: float, position: int, classifier: str = "lr") -> PipelineSpec:
    """Five-stage pipeline with the biased stage at ``position`` (0 to 4)."""
    stages = list(NEUTRAL_STAGES)
    stages.insert(position, ("inject_bias", {"strength": strength}))
    return PipelineSpec(f"syn_pos{position}_b{strength}", stages, classifier)


def run_experiment(strengths=(0.0, 0.1, 0.25, 0.5, 1.0), positions=(0, 2, 4), n_seeds: int = 30,
                   n: int = 4000, classifier: str = "lr", seed0: int = 0) -> pd.DataFrame:
    """Run the audit for every (strength, position, seed). One row per stage."""
    rows = []
    for pos in positions:
        for beta in strengths:
            spec = synthetic_spec(beta, pos, classifier)
            for s in range(seed0, seed0 + n_seeds):
                ds = make_synthetic(n, seed=1000 + s)
                stage_rows, _, _ = run_audit(ds, spec, seed=s, pair_terms=False, do_matching=False)
                for r in stage_rows:
                    r.update(strength=beta, position=pos,
                             injected=r["stage"].endswith("inject_bias"))
                rows.extend(stage_rows)
    return pd.DataFrame(rows)


def evaluate_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise localisation, effect size and false attribution per (position, strength)."""
    from . import metrics as M

    out = []
    for (pos, beta), g in df.groupby(["position", "strength"]):
        per_seed = []
        for sd, h in g.groupby("seed"):
            inj = h[h["injected"]].iloc[0]
            neutral = h[~h["injected"]]
            # A hit needs the injected stage to be strictly larger than every other
            # stage, so ties (for example all zeros) never count as a success.
            per_seed.append({"pf": inj["PFSPD"], "cf": inj["CF_shift"],
                             "hit_pf": bool(abs(inj["PFSPD"]) > neutral["PFSPD"].abs().max()),
                             "hit_cf": bool(abs(inj["CF_shift"]) > neutral["CF_shift"].abs().max()),
                             "neutral_max_pf": neutral["PFSPD"].abs().max()})
        d = pd.DataFrame(per_seed)
        m, lo, hi = M.mean_ci(d["pf"])
        mc, loc, hic = M.mean_ci(d["cf"])
        out.append({"position": pos, "strength": beta, "n_seeds": len(d),
                    "PF_SPD_at_injected": m, "PF_SPD_lo": lo, "PF_SPD_hi": hi,
                    "CF_shift_at_injected": mc, "CF_lo": loc, "CF_hi": hic,
                    "localised_by_PF": d["hit_pf"].mean() if beta > 0 else float("nan"),
                    "localised_by_CF": d["hit_cf"].mean() if beta > 0 else float("nan"),
                    "max_abs_PF_SPD_neutral_stages": d["neutral_max_pf"].mean(),
                    "ci_excludes_zero_PF": bool(lo > 0 or hi < 0)})
    res = pd.DataFrame(out)
    from scipy.stats import spearmanr

    corr = []
    for pos, g in res.groupby("position"):
        rho = spearmanr(g["strength"], g["PF_SPD_at_injected"].abs())[0]
        corr.append({"position": pos, "spearman_strength_vs_abs_PF_SPD": rho})
    res.attrs["dose_response"] = pd.DataFrame(corr)
    return res


# --------------------------------------------------------------------------------------------------
# Second experiment: does the localisation hold when the pipeline contains other stage types?
# --------------------------------------------------------------------------------------------------
# A "probe" stage is placed directly before or directly after the planted stage in a four-stage pipeline
# (imputation, standard scaling, planted stage, probe, or the same with the probe before the planted
# stage). The pipeline without a probe (imputation, standard scaling, planted stage) is the reference for
# the effect of the planted stage. PCA is included so that the first experiment is a special case.
PROBES = {
    "minmax": ("minmax", {}),
    "selectk": ("selectk", {"k": 4}),
    "svm_select": ("svm_select", {}),
    "rfecv": ("rfecv", {}),
    "fe": ("fe", {}),
    "smote": ("smote", {}),
    "undersample": ("undersample", {}),
    "reweigh": ("reweigh", {}),
    "pca": ("pca", {"variance": 0.95}),
}
BASE_STAGES = [("impute", {}), ("standard", {})]


def probe_spec(strength: float, probe: str, where: str, classifier: str = "lr") -> PipelineSpec:
    """Pipeline with the planted stage and one probe stage; ``probe`` "none" gives the reference."""
    inj = ("inject_bias", {"strength": strength})
    stages = list(BASE_STAGES)
    if probe == "none":
        stages.append(inj)
    elif where == "after":
        stages += [inj, PROBES[probe]]
    elif where == "before":
        stages += [PROBES[probe], inj]
    else:
        raise ValueError("where must be 'before' or 'after'")
    return PipelineSpec(f"probe_{probe}_{where}_b{strength}", stages, classifier)


def run_probe_experiment(strengths=(0.0, 0.5, 1.0), probes=tuple(PROBES), wheres=("before", "after"),
                         n_seeds: int = 30, n: int = 4000, classifier: str = "lr", seed0: int = 0) -> pd.DataFrame:
    """Audit every (probe, position of the probe, strength, seed). One row per stage."""
    combos = [("none", "none")] + [(p, w) for p in probes for w in wheres]
    rows = []
    for probe, where in combos:
        for beta in strengths:
            spec = probe_spec(beta, probe, where, classifier)
            for s in range(seed0, seed0 + n_seeds):
                ds = make_synthetic(n, seed=1000 + s)
                stage_rows, _, _ = run_audit(ds, spec, seed=s, pair_terms=False, do_matching=False)
                for r in stage_rows:
                    name = r["stage"].split("_", 1)[1]
                    r.update(strength=beta, probe=probe, where=where, injected=name == "inject_bias",
                             is_probe=probe != "none" and name == PROBES[probe][0])
                rows.extend(stage_rows)
    return pd.DataFrame(rows)


def evaluate_probe(df: pd.DataFrame) -> pd.DataFrame:
    """Per (probe, where, strength): localisation of the planted stage, its effect, and the probe's own effect."""
    from . import metrics as M

    out = []
    for (probe, where, beta), g in df.groupby(["probe", "where", "strength"]):
        per_seed = []
        for sd, h in g.groupby("seed"):
            inj = h[h["injected"]].iloc[0]
            others = h[~h["injected"]]
            pr = h[h["is_probe"]]
            per_seed.append({"pf": inj["PFSPD"], "cf": inj["CF_shift"],
                             "hit_pf": bool(abs(inj["PFSPD"]) > others["PFSPD"].abs().max()),
                             "hit_cf": bool(abs(inj["CF_shift"]) > others["CF_shift"].abs().max()),
                             "probe_pf": float(pr["PFSPD"].iloc[0]) if len(pr) else float("nan"),
                             "others_max_pf": others["PFSPD"].abs().max()})
        d = pd.DataFrame(per_seed)
        m, lo, hi = M.mean_ci(d["pf"])
        out.append({"probe": probe, "where": where, "strength": beta, "n_seeds": len(d),
                    "PF_SPD_at_injected": m, "PF_SPD_lo": lo, "PF_SPD_hi": hi,
                    "CF_shift_at_injected": d["cf"].mean(),
                    "localised_by_PF": d["hit_pf"].mean() if beta > 0 else float("nan"),
                    "localised_by_CF": d["hit_cf"].mean() if beta > 0 else float("nan"),
                    "PF_SPD_at_probe": d["probe_pf"].mean(),
                    "abs_PF_SPD_at_probe": d["probe_pf"].abs().mean(),
                    "max_abs_PF_SPD_other_stages": d["others_max_pf"].mean()})
    res = pd.DataFrame(out)
    ref = res[res.probe == "none"].set_index("strength")["PF_SPD_at_injected"]
    res["effect_ratio_to_reference"] = [r.PF_SPD_at_injected / ref[r.strength] if r.strength > 0 else float("nan")
                                        for r in res.itertuples()]
    return res

"""The audit: controlled ablation, PF, VS, counterfactual shift and TMD.

For one data split (one seed) the audit

1. fits the full pipeline P and predicts the test set,
2. for every stage, fits the ablated pipeline P* (same split, seed, classifier),
3. computes every diagnostic from those stored predictions only.

Because all numbers come from the same stored predictions on the same test
set, the counts of the Volatility Score, the misprediction counts and the
accuracy always refer to the same instances.
"""

from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd

from . import metrics as M
from .matching import matched_mask
from .pipeline import AuditPipeline, PipelineSpec, dummy_errors


def _errors(y, pred) -> int:
    return int(np.sum(np.asarray(pred) != np.asarray(y)))


def run_audit(dataset, spec: PipelineSpec, seed: int, test_size: Optional[float] = None,
              pair_terms: bool = True, triple_terms: bool = False, do_matching: bool = True, do_counterfactual: bool = True,
              caliper_sd: float = 0.2):
    """Audit one pipeline on one split.

    Returns ``(stage_rows, tmd_rows, info)``, two lists of dicts and one dict.
    """
    Xtr, ytr, Xte, yte = dataset.split(seed, test_size)
    a_te = dataset.group(Xte)
    names = spec.stage_names()

    def fit_predict(replaced):
        pipe = AuditPipeline(spec, dataset, replaced).fit(Xtr, ytr, seed)
        return pipe, pipe.predict(Xte)

    full, p = fit_predict(())
    m_full = _errors(yte, p)
    acc_full = float(np.mean(p == yte))

    p_flip = full.predict(dataset.flip(Xte)) if do_counterfactual else None
    match = matched_mask(Xte, a_te, dataset.sensitive_col, caliper_sd, seed) if do_matching else None

    stage_rows, single_err = [], {}
    for s in names:
        pipe, q = fit_predict((s,))
        single_err[s] = _errors(yte, q)
        state = M.volatility_states(yte, p, q)
        s_counts = M.volatility_counts(state)
        harm = state == 2
        unstable = (state == 1) | (state == 2)

        row = {"pipeline": spec.name, "dataset": dataset.name, "classifier": spec.classifier,
               "seed": seed, "stage": s, "n_stages": len(names), "n_test": len(yte),
               "n_changed": int(np.sum(p != q)), "errors_full": m_full,
               "errors_ablated": single_err[s], "accuracy_full": acc_full,
               "accuracy_ablated": float(np.mean(q == yte)),
               "S0": s_counts[0], "S1": s_counts[1], "S2": s_counts[2], "S3": s_counts[3]}
        # Identity: S2 + S3 = M(P) by definition (not an empirical check).
        assert s_counts[2] + s_counts[3] == m_full

        for tag, mask in (("", None), ("local_", harm), ("unstable_", unstable)):
            res = M.pf_metrics(yte, p, q, a_te, mask)
            for k in M.METRIC_NAMES:
                row[f"PF{tag}{k}"] = res[k]
        if match is not None:
            res = M.pf_metrics(yte, p, q, a_te, match["mask"])
            for k in M.METRIC_NAMES:
                row[f"PFC_{k}"] = res[k]
            row.update(match_pairs=match["n_pairs"], match_max_smd=match["max_smd"],
                       match_share_balanced=match["share_balanced"])
        if do_counterfactual:
            q_flip = pipe.predict(dataset.flip(Xte))
            row["CF_shift"] = M.counterfactual_shift(p, p_flip, q, q_flip)
            row["CF_rate_full"] = M.counterfactual_violation_rate(p, p_flip)
            row["CF_rate_ablated"] = M.counterfactual_violation_rate(q, q_flip)
            assert -1.0 <= row["CF_shift"] <= 1.0
        stage_rows.append(row)

    # ---- Total Misprediction Decomposition --------------------------------
    tmd_rows = []
    e_data = dummy_errors(ytr, yte)
    e_stage = {s: m_full - single_err[s] for s in names}
    e_pair = {}
    if pair_terms:
        for s, t in combinations(names, 2):
            _, q = fit_predict((s, t))
            e_pair[(s, t)] = (m_full - _errors(yte, q)) - e_stage[s] - e_stage[t]
    e_triple = {}
    if triple_terms:
        if not pair_terms:
            raise ValueError("triple terms need pair terms")
        for s, t, u in combinations(names, 3):
            _, q = fit_predict((s, t, u))
            e_triple[(s, t, u)] = ((m_full - _errors(yte, q)) - e_stage[s] - e_stage[t] - e_stage[u]
                                   - e_pair[(s, t)] - e_pair[(s, u)] - e_pair[(t, u)])
    # The classifier term is the residual. It also absorbs the stage-classifier
    # interaction and every interaction of fourth order or higher (third order
    # or higher when triple terms are off).
    e_resid = (m_full - e_data - sum(e_stage.values()) - sum(e_pair.values())
               - sum(e_triple.values()))
    base = {"pipeline": spec.name, "dataset": dataset.name, "classifier": spec.classifier,
            "seed": seed, "n_stages": len(names), "n_test": len(yte), "errors_full": m_full}
    tmd_rows.append({**base, "term": "E_data", "kind": "data", "value": e_data})
    for s in names:
        tmd_rows.append({**base, "term": s, "kind": "stage", "value": e_stage[s]})
    for (s, t), v in e_pair.items():
        tmd_rows.append({**base, "term": f"{s}+{t}", "kind": "pair", "value": v})
    for (s, t, u), v in e_triple.items():
        tmd_rows.append({**base, "term": f"{s}+{t}+{u}", "kind": "triple", "value": v})
    tmd_rows.append({**base, "term": "E_residual", "kind": "residual", "value": e_resid})
    total = (e_data + sum(e_stage.values()) + sum(e_pair.values()) + sum(e_triple.values()) + e_resid)
    assert total == m_full  # closure holds by construction (the residual is defined so)

    info = {"seed": seed, "n_train": len(ytr), "n_test": len(yte), "errors_full": m_full,
            "accuracy_full": acc_full, "matching": None if match is None else
            {k: v for k, v in match.items() if k != "mask"}}
    return stage_rows, tmd_rows, info


def run_many(dataset, specs, seeds, jobs: int = 1, **kw):
    """Run :func:`run_audit` for several pipelines and seeds."""
    from joblib import Parallel, delayed

    tasks = [(sp, sd) for sp in specs for sd in seeds]
    out = Parallel(n_jobs=jobs)(delayed(run_audit)(dataset, sp, sd, **kw) for sp, sd in tasks)
    stage_rows = [r for o in out for r in o[0]]
    tmd_rows = [r for o in out for r in o[1]]
    infos = [{"pipeline": sp.name, **o[2]} for (sp, _), o in zip(tasks, out)]
    return pd.DataFrame(stage_rows), pd.DataFrame(tmd_rows), pd.DataFrame(infos)


def summarize(df: pd.DataFrame, by=("pipeline", "stage"), value_cols=None) -> pd.DataFrame:
    """Mean and 95% confidence interval over seeds for every numeric column."""
    if value_cols is None:
        skip = set(by) | {"seed", "dataset", "classifier", "n_stages", "n_test"}
        value_cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    for key, g in df.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["n_seeds"] = g["seed"].nunique()
        for c in value_cols:
            m, lo, hi = M.mean_ci(g[c].values)
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)

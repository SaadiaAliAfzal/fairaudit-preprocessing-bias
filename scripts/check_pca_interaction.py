"""Check why the planted stage is localised in only part of the seeds when it follows PCA.

The planted shift lowers the first two numeric columns that reach the planted stage. After PCA these are
principal components. When the audit replaces PCA with the identity, the same shift lowers two original
features, so removing PCA also changes what the planted stage does. The prediction of this script:

    effect of removing PCA  =  planted effect after PCA  -  planted effect at the first position.

The script runs the planted-bias experiment at the first and the last position, compares the measured PCA
effect with the prediction on every seed, and writes one table (strength, means, correlation, mean absolute
deviation, share of seeds in which the PCA effect exceeds the planted effect).

Usage: python scripts/check_pca_interaction.py --out results/tables/pca_mechanism.csv [--six-stage]
With --six-stage a cleaning stage is added (a no-op on the synthetic data), which gives a six-stage pipeline.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fairaudit.synthetic as syn  # noqa: E402
from fairaudit.audit import run_audit  # noqa: E402
from fairaudit.pipeline import PipelineSpec  # noqa: E402

warnings.filterwarnings("ignore")


def spec(beta: float, position: int, six: bool) -> PipelineSpec:
    stages = ([("clean", {})] if six else []) + list(syn.NEUTRAL_STAGES)
    stages.insert(position, ("inject_bias", {"strength": beta}))
    return PipelineSpec(f"syn_pos{position}_b{beta}", stages, "lr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--six-stage", action="store_true")
    ap.add_argument("--seeds", type=int, default=30)
    a = ap.parse_args()
    last = 5 if a.six_stage else 4
    rows = []
    for pos in (0, last):
        for beta in (0.1, 0.25, 0.5, 1.0):
            for s in range(a.seeds):
                ds = syn.make_synthetic(4000, seed=1000 + s)
                st, _, _ = run_audit(ds, spec(beta, pos, a.six_stage), seed=s, pair_terms=False, do_matching=False)
                for r in st:
                    r.update(strength=beta, position=pos, name=r["stage"].split("_", 1)[1])
                rows.extend(st)
    df = pd.DataFrame(rows)

    def get(pos, b, name):
        g = df[(df.position == pos) & (df.strength == b) & (df.name == name)].set_index("seed")
        return g.PFSPD

    out = []
    for b in (0.1, 0.25, 0.5, 1.0):
        inj_last, pca_last, inj_first = get(last, b, "inject_bias"), get(last, b, "pca"), get(0, b, "inject_bias")
        pred = inj_last - inj_first
        out.append(dict(strength=b, mean_inj_after_pca=inj_last.mean(), mean_inj_first=inj_first.mean(),
                        mean_pca_effect=pca_last.mean(), mean_pred=pred.mean(),
                        corr=np.corrcoef(pca_last, pred)[0, 1], mean_abs_dev=(pca_last - pred).abs().mean(),
                        share_pca_larger=(pca_last.abs() > inj_last.abs()).mean()))
    pd.DataFrame(out).to_csv(a.out, index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

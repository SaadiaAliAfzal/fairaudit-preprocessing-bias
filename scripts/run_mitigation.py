"""Missing-value mitigation study on Adult with a component ablation (AC-3).

Example
-------
    python scripts/run_mitigation.py --classifier hgb --seeds 30 --out results/mitigation
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fairaudit import datasets as D  # noqa: E402
from fairaudit import metrics as M  # noqa: E402
from fairaudit.mitigation import run_mitigation_study  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classifier", default="hgb")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--subsample", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = D.load_adult("age", train_path=a.data_path)
    if a.subsample:
        ds = ds.subsample(a.subsample)
    os.makedirs(a.out, exist_ok=True)
    df = run_mitigation_study(ds, range(a.seeds), a.classifier)
    df.to_csv(os.path.join(a.out, "mitigation_runs.csv"), index=False)
    cols = [c for c in df.columns if c not in ("seed", "variant", "classifier") and df[c].dtype != object]
    rows = []
    for v, g in df.groupby("variant", sort=False):
        r = {"variant": v, "n_seeds": len(g)}
        for c in cols:
            m, lo, hi = M.mean_ci(g[c].values)
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
        rows.append(r)
    import pandas as pd

    pd.DataFrame(rows).to_csv(os.path.join(a.out, "mitigation_summary.csv"), index=False)
    print(pd.DataFrame(rows)[["variant", "accuracy", "f1"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Run the full study: short library, long pipelines and classifier sensitivity.

    python scripts/run_study.py --out results/study --seeds 10

Large datasets (Adult, Bank) are subsampled (stratified on label and group) to --cap rows so that
SVM, MLP and KNN pipelines stay affordable; the other datasets are used in full.
"""

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd  # noqa: E402

from fairaudit import datasets as D  # noqa: E402
from fairaudit.audit import run_many  # noqa: E402
from fairaudit.configs import long_pipelines, with_prerequisites  # noqa: E402
from fairaudit.library import short_library  # noqa: E402

LOAD = {"adult": lambda: D.load_adult("sex"), "bank": D.load_bank, "german": D.load_german,
        "titanic": D.load_titanic, "compas": D.load_compas}
CLASSIFIERS = ["lr", "dt", "rf", "gb", "hgb", "bag", "svm", "mlp", "knn", "nb"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--cap", type=int, default=10000)
    ap.add_argument("--datasets", nargs="+", default=list(LOAD))
    ap.add_argument("--parts", nargs="+", default=["short", "long", "classifiers"])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--triples", action="store_true",
                    help="also fit all stage triples for the long pipelines (third-order TMD terms); "
                         "writes long_tmd_triple_results.csv")
    a = ap.parse_args()
    seeds = list(range(a.seeds))
    for name in a.datasets:
        ds = LOAD[name]()
        full_n = len(ds.y)
        ds = ds.subsample(a.cap, seed=0) if name in ("adult", "bank") else ds
        out = os.path.join(a.out, name)
        os.makedirs(out, exist_ok=True)
        pd.DataFrame([{"dataset": name, "rows_full": full_n, "rows_used": len(ds.y),
                       "positive_rate": ds.y.mean(), "privileged_share": ds.group(ds.X).mean(),
                       "sensitive": ds.sensitive_col, "sha256": ds.sha256,
                       "incomplete_rows": int(ds.X.isna().any(axis=1).sum())}]).to_csv(
            os.path.join(out, "dataset_info.csv"), index=False)
        jobs = []
        if "short" in a.parts:
            jobs.append(("short", short_library(name)))
        if "long" in a.parts:
            jobs.append(("long", long_pipelines("lr", names=["L5a", "L5b", "L6a", "L6b", "L8a", "L8b"])))
        if "classifiers" in a.parts and name in ("compas", "german"):
            specs = []
            for c in CLASSIFIERS:
                sp = with_prerequisites(f"P3_{c}", ["impute", "onehot", "standard"], c)
                specs.append(sp)
            jobs.append(("classifiers", specs))
        for tag, specs in jobs:
            t = time.time()
            st, tmd, info = run_many(ds, specs, seeds, jobs=a.jobs)
            st.to_csv(os.path.join(out, f"{tag}_stage_results.csv"), index=False)
            tmd.to_csv(os.path.join(out, f"{tag}_tmd_results.csv"), index=False)
            info.to_csv(os.path.join(out, f"{tag}_split_info.csv"), index=False)
            if tag == "long" and a.triples:
                # jobs=2 reproduces the stored stage and pair terms exactly; other values can differ by one
                # or two errors in PCA-ablated fits because of BLAS threading.
                _, tmd3, _ = run_many(ds, specs, seeds, jobs=a.jobs, triple_terms=True,
                                      do_matching=False, do_counterfactual=False)
                tmd3.to_csv(os.path.join(out, "long_tmd_triple_results.csv"), index=False)
            print(f"{name} {tag}: {len(specs)} pipelines x {len(seeds)} seeds in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()

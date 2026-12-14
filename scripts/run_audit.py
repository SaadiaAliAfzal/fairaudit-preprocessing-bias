"""Audit pipelines on one dataset and write tidy CSV files.

Example
-------
    python scripts/run_audit.py --dataset adult --sensitive race --pipelines long \
        --classifier lr --seeds 30 --out results/adult_long

Output files (in --out)
    stage_results.csv   one row per (pipeline, seed, stage)
    tmd_results.csv     one row per (pipeline, seed, term) of the decomposition
    split_info.csv      sizes, matching quality and accuracy for each run
    summary.csv         mean and 95% confidence interval over seeds
    run_info.json       versions, seeds and data hash, for reproducibility
"""

import argparse
import json
import os
import platform
import sys

import sklearn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fairaudit.audit import run_many, summarize  # noqa: E402
from fairaudit.configs import long_pipelines, short_pipelines  # noqa: E402
from fairaudit import datasets as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["adult", "compas", "german", "titanic", "bank"], required=True)
    ap.add_argument("--sensitive", default=None, help="adult: race, sex or age; german: sex")
    ap.add_argument("--data-path", default=None, help="CSV path (required for bank)")
    ap.add_argument("--pipelines", choices=["short", "long", "both"], default="both")
    ap.add_argument("--classifier", default="lr")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--subsample", type=int, default=0, help="use a stratified subsample (quick tests)")
    ap.add_argument("--test-size", type=float, default=None)
    ap.add_argument("--no-pairs", action="store_true", help="skip pair terms in the TMD (faster)")
    ap.add_argument("--no-matching", action="store_true", help="skip propensity-score matching")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.dataset == "adult":
        ds = D.load_adult(args.sensitive or "race", train_path=args.data_path)
    elif args.dataset == "compas":
        ds = D.load_compas(args.data_path)
    elif args.dataset == "german":
        ds = D.load_german(args.data_path, args.sensitive or "sex")
    elif args.dataset == "titanic":
        ds = D.load_titanic(args.data_path)
    else:
        if not args.data_path:
            ap.error("--data-path is required for bank")
        ds = D.load_bank(args.data_path, args.sensitive or "age")
    if args.subsample:
        ds = ds.subsample(args.subsample)

    specs = []
    if args.pipelines in ("short", "both"):
        specs += short_pipelines(args.classifier)
    if args.pipelines in ("long", "both"):
        specs += long_pipelines(args.classifier)

    os.makedirs(args.out, exist_ok=True)
    seeds = list(range(args.seeds))
    stage_df, tmd_df, info_df = run_many(ds, specs, seeds, jobs=args.jobs, test_size=args.test_size,
                                         pair_terms=not args.no_pairs, do_matching=not args.no_matching)
    stage_df.to_csv(os.path.join(args.out, "stage_results.csv"), index=False)
    tmd_df.to_csv(os.path.join(args.out, "tmd_results.csv"), index=False)
    info_df.to_csv(os.path.join(args.out, "split_info.csv"), index=False)
    summarize(stage_df).to_csv(os.path.join(args.out, "summary.csv"), index=False)
    summarize(tmd_df, by=("pipeline", "term"), value_cols=["value"]).to_csv(
        os.path.join(args.out, "tmd_summary.csv"), index=False)
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump({"dataset": ds.name, "source": ds.source, "sha256": ds.sha256, "classifier": args.classifier,
                   "seeds": seeds, "test_size": args.test_size or ds.test_size, "python": platform.python_version(),
                   "sklearn": sklearn.__version__, "pipelines": [s.name for s in specs],
                   "args": vars(args)}, f, indent=2)
    print(f"Wrote results for {len(specs)} pipelines and {len(seeds)} seeds to {args.out}")


if __name__ == "__main__":
    main()

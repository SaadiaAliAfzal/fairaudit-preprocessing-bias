"""Planted-bias validation experiment .

Example
-------
    python scripts/run_synthetic.py --seeds 30 --out results/synthetic
    python scripts/run_synthetic.py --probes --strengths 0 0.5 1.0 --out results/synthetic/probes
    python scripts/run_synthetic.py --classifier hgb --strengths 0 0.5 1.0 --out results/synthetic/hgb

The first call is the main planted-bias experiment (five-stage pipeline, planted stage at three positions).
With --probes the experiment puts one other stage type directly before or after the planted stage in a
four-stage pipeline (see fairaudit/synthetic.py) and writes synthetic_probe_*.csv.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fairaudit.synthetic import evaluate_attribution, evaluate_probe, run_experiment, run_probe_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n", type=int, default=4000, help="rows per synthetic data set")
    ap.add_argument("--classifier", default="lr")
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--positions", type=int, nargs="+", default=[0, 2, 4])
    ap.add_argument("--probes", action="store_true", help="run the probe-stage experiment instead")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.probes:
        df = run_probe_experiment(a.strengths, n_seeds=a.seeds, n=a.n, classifier=a.classifier)
        df.to_csv(os.path.join(a.out, "synthetic_probe_results.csv"), index=False)
        res = evaluate_probe(df)
        res.to_csv(os.path.join(a.out, "synthetic_probe_attribution.csv"), index=False)
        print(res.round(3).to_string(index=False))
        return
    df = run_experiment(a.strengths, a.positions, a.seeds, a.n, a.classifier)
    df.to_csv(os.path.join(a.out, "synthetic_stage_results.csv"), index=False)
    res = evaluate_attribution(df)
    res.to_csv(os.path.join(a.out, "synthetic_attribution.csv"), index=False)
    res.attrs["dose_response"].to_csv(os.path.join(a.out, "synthetic_dose_response.csv"), index=False)
    print(res.round(3).to_string(index=False))
    print(res.attrs["dose_response"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Summarise the study outputs into the tables that the paper quotes.

Usage:  python scripts/summarise.py --study results/study --out results/tables_regenerated
        python scripts/summarise.py --study results/study --mitigation results/mitigation --out results/tables_regenerated

Input : <study>/<dataset>/{short,long}_stage_results.csv, {short,long}_tmd_results.csv and
        long_tmd_triple_results.csv (written by scripts/run_study.py; the last one needs --triples).
Output: stage_instances_{short,long}.csv   mean and 95% t-interval over seeds for each stage instance
        tmd_by_run.csv                     one row per pipeline, dataset and seed (short and long)
        tmd_by_length.csv                  summed absolute terms divided by the error count, by length
        tmd_by_length_triple.csv           the same for the long pipelines with triple terms
        tmd_by_run_triple_signed.csv       signed sums of the data, stage, pair, triple and residual terms per run
        dataset_info.csv, matching_quality.csv                    data and matching summaries
        stage_instances_all.csv, classifier_sensitivity.csv       inputs of Figures 6 and 8
        perspective_instances.csv, local_global_instances.csv     inputs of Figures 4 and 6
        mitigation_summary_both.csv        with --mitigation: inputs of Table 10 and Figure 9
"""
from __future__ import annotations

import argparse
import ast
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fairaudit.metrics import mean_ci  # noqa: E402

KEY = ["pipeline", "dataset", "classifier", "seed"]


def load_stage(study: str, tag: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(study, "*", f"{tag}_stage_results.csv")))]
    df = pd.concat(frames, ignore_index=True)
    df["stage_key"] = df["stage"].str.split("_", n=1).str[1]
    df["position"] = df["stage"].str.extract(r"^S(\d+)_")[0].astype(int)
    df["E_stage"] = df["S2"] - df["S1"]            # identity: marginal effect from the volatility counts
    return df


def stage_instances(df: pd.DataFrame) -> pd.DataFrame:
    by = ["dataset", "pipeline", "stage_key", "stage", "position", "n_stages", "classifier"]
    cols = [c for c in df.columns if c not in by + ["seed", "n_test", "errors_full", "errors_ablated",
                                                   "S0"]
            and pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    for key, g in df.groupby(by, sort=False):
        r = dict(zip(by, key))
        r["n_seeds"] = g["seed"].nunique()
        for c in cols:
            m, lo, hi = mean_ci(g[c].values)
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def tmd_runs(study: str, tag: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(study, "*", f"{tag}_tmd_results.csv")))]
    t = pd.concat(frames, ignore_index=True)
    t["a"] = t["value"].abs()
    p = t.pivot_table(index=KEY + ["n_stages", "errors_full"], columns="kind", values="value", aggfunc="sum",
                      fill_value=0)
    q = t.pivot_table(index=KEY + ["n_stages", "errors_full"], columns="kind", values="a", aggfunc="sum",
                      fill_value=0).add_prefix("abs_")
    out = p.join(q).reset_index()
    out.insert(0, "tag", tag)
    return out


def by_length(runs: pd.DataFrame, kinds: list[str]) -> pd.DataFrame:
    rows = []
    for (tag, n), g in runs.groupby(["tag", "n_stages"]):
        r = {"tag": tag, "n": n, "runs": len(g), "pipes": g["pipeline"].nunique()}
        for k in kinds:
            r["r_" + k] = float((g["abs_" + k] / g["errors_full"]).mean())
        rows.append(r)
    return pd.DataFrame(rows)


DATASETS = ["adult", "bank", "german", "titanic", "compas"]


def ci_table(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    """Mean and 95% t-interval over seeds for each group and column."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["n_seeds"] = g["seed"].nunique()
        for c in cols:
            m, lo, hi = mean_ci(g[c].values)
            r[c], r[c + "_lo"], r[c + "_hi"] = m, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def sig(d: pd.DataFrame, c: str) -> pd.Series:
    return (d[c + "_lo"] > 0) | (d[c + "_hi"] < 0)


def dataset_tables(study: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    info = pd.concat([pd.read_csv(os.path.join(study, k, "dataset_info.csv")) for k in DATASETS], ignore_index=True)
    mm = pd.concat([pd.read_csv(os.path.join(study, k, "short_split_info.csv")).assign(dataset=k) for k in DATASETS])
    m = mm.matching.apply(ast.literal_eval)
    mm["pairs"] = m.apply(lambda x: x["n_pairs"])
    mm["n_unpriv"] = m.apply(lambda x: x["n_unprivileged"])
    mm["max_smd"] = m.apply(lambda x: x["max_smd"])
    mm["share_bal"] = m.apply(lambda x: x["share_balanced"])
    mq = mm.groupby("dataset").agg(unpriv_test=("n_unpriv", "median"), pairs=("pairs", "median"),
                                   max_smd=("max_smd", "median"), share_bal=("share_bal", "median"),
                                   all_balanced=("max_smd", lambda x: (x < 0.1).mean())).round(3)
    return info, mq


def instance_tables(study: str, short: pd.DataFrame, long: pd.DataFrame, mq: pd.DataFrame):
    """Pooled stage instances, classifier sensitivity, perspective and local-global tables."""
    S, L = load_stage(study, "short"), load_stage(study, "long")
    for d in (S, L):
        d["E_stage"] = d["errors_full"] - d["errors_ablated"]
    A = pd.concat([S.assign(tag="short"), L.assign(tag="long")])
    cols = ["PFSPD", "PFERD", "PFlocal_SPD", "PFlocal_ERD", "PFC_SPD", "S2", "E_stage"]
    allinst = ci_table(A, ["tag", "dataset", "pipeline", "stage_key", "stage", "n_stages"], cols)
    K = load_stage(study, "classifiers")
    K["E_stage"] = K["errors_full"] - K["errors_ablated"]
    clf = ci_table(K, ["dataset", "classifier", "stage_key"],
                   ["PFSPD", "PFEOD", "PFC_SPD", "CF_shift", "E_stage", "accuracy_full"])
    P = pd.concat([short.assign(tag="short"), long.assign(tag="long")], ignore_index=True)
    P["balanced"] = P["dataset"].map(mq["all_balanced"]) >= 0.99
    act = P[(P.PFSPD.abs() > 0.005) | (P.PFC_SPD.abs() > 0.005) | (P.CF_shift.abs() > 0.005)].copy()
    act["sPF"], act["sPFC"], act["sCF"] = sig(act, "PFSPD"), sig(act, "PFC_SPD"), sig(act, "CF_shift")
    ok = allinst[(allinst.S2 >= 30) & allinst.PFlocal_SPD.notna() & (allinst.PFSPD.abs() > 0.005)].copy()
    ok["sg"], ok["sl"] = sig(ok, "PFSPD"), sig(ok, "PFlocal_SPD")
    return allinst, clf, act, ok


def mitigation_table(folder: str) -> pd.DataFrame:
    variants = ["baseline_drop_rows", "global_impute", "A_group_impute", "A+J", "W_only", "A+W", "A+J+W"]
    metrics = ["accuracy", "group_SPD", "group_EOD", "group_ERD", "f1", "accuracy_incomplete_rows", "group_AOD", "errors"]
    rows = []
    for c in ("hgb", "lr"):
        d = pd.read_csv(os.path.join(folder, c, "mitigation_runs.csv"))
        b = d[d.variant == "baseline_drop_rows"].set_index("seed")
        for v in variants:
            g = d[d.variant == v].set_index("seed")
            r = {"classifier": c, "variant": v, "n_seeds": len(g)}
            for m in metrics:
                mm, lo, hi = mean_ci(g[m].values)
                r[m], r[m + "_lo"], r[m + "_hi"] = mm, lo, hi
                dd = (g[m] - b[m]).values
                r[m + "_d"] = dd.mean()
                r[m + "_dlo"], r[m + "_dhi"] = mean_ci(dd)[1:] if v != "baseline_drop_rows" else (0, 0)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--mitigation", default=None, help="folder with hgb/ and lr/ from run_mitigation.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    inst = {}
    for tag in ("short", "long"):
        inst[tag] = stage_instances(load_stage(a.study, tag))
        inst[tag].to_csv(os.path.join(a.out, f"stage_instances_{tag}.csv"), index=False)
    info, mq = dataset_tables(a.study)
    info.to_csv(os.path.join(a.out, "dataset_info.csv"), index=False)
    mq.to_csv(os.path.join(a.out, "matching_quality.csv"))
    allinst, clf, act, ok = instance_tables(a.study, inst["short"], inst["long"], mq)
    allinst.to_csv(os.path.join(a.out, "stage_instances_all.csv"), index=False)
    clf.to_csv(os.path.join(a.out, "classifier_sensitivity.csv"), index=False)
    act.to_csv(os.path.join(a.out, "perspective_instances.csv"), index=False)
    ok.to_csv(os.path.join(a.out, "local_global_instances.csv"), index=False)
    if a.mitigation:
        mitigation_table(a.mitigation).to_csv(os.path.join(a.out, "mitigation_summary_both.csv"), index=False)
    runs = pd.concat([tmd_runs(a.study, "short"), tmd_runs(a.study, "long")], ignore_index=True)
    runs.to_csv(os.path.join(a.out, "tmd_by_run.csv"), index=False)
    by_length(runs, ["stage", "pair", "residual"]).to_csv(os.path.join(a.out, "tmd_by_length.csv"), index=False)
    tri = glob.glob(os.path.join(a.study, "*", "long_tmd_triple_results.csv"))
    if tri:
        t = pd.concat([pd.read_csv(p) for p in sorted(tri)], ignore_index=True)
        t["a"] = t["value"].abs()
        idx = KEY + ["n_stages", "errors_full"]
        p = t.pivot_table(index=idx, columns="kind", values="a", aggfunc="sum", fill_value=0).add_prefix("abs_").reset_index()
        p.insert(0, "tag", "long")
        by_length(p, ["stage", "pair", "triple", "residual"]).to_csv(
            os.path.join(a.out, "tmd_by_length_triple.csv"), index=False)
        signed = t.pivot_table(index=idx, columns="kind", values="value", aggfunc="sum", fill_value=0).reset_index()
        signed.to_csv(os.path.join(a.out, "tmd_by_run_triple_signed.csv"), index=False)
    print("written to", a.out)


if __name__ == "__main__":
    main()

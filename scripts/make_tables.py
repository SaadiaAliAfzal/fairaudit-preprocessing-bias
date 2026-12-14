"""Build the LaTeX tables of the paper from the result files.

Usage:  python scripts/make_tables.py --results results --out tex_tables

Reads  results/tables/*.csv (written by scripts/summarise.py) and results/synthetic/synthetic_attribution.csv.
Writes tab_datasets, tab_library, tab_long, tab_matching, tab_validation, tab_top, tab_mitigation, tab_probes, tab_clfval and
tab_appendix as .tex files. The tables of the paper that hold fixed text (Tables 1 to 3) are not generated.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fairaudit import library as LIB  # noqa: E402
from fairaudit.configs import _LONG  # noqa: E402

_ap = argparse.ArgumentParser()
_ap.add_argument("--results", default="results")
_ap.add_argument("--out", default="tex_tables")
_a = _ap.parse_args()
R = _a.results
OUT = _a.out
os.makedirs(OUT, exist_ok=True)
DS = {"adult": "Adult", "bank": "Bank Marketing", "german": "German Credit", "titanic": "Titanic", "compas": "COMPAS"}
ORDER = ["adult", "bank", "compas", "german", "titanic"]


def w(name, s):
    if name in ("tab_datasets", "tab_matching", "tab_mitigation", "tab_validation", "tab_top", "tab_probes", "tab_clfval"):
        s = s.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}}")
    open(os.path.join(OUT, name + ".tex"), "w").write(s)


def f(x, d=3):
    return f"{x:.{d}f}".replace("-", "$-$")


def ci(m, lo, hi, d=3):
    return f"{f(m, d)} [{f(lo, d)}, {f(hi, d)}]"


# ---- datasets table
info = pd.read_csv(f"{R}/tables/dataset_info.csv").set_index("dataset")
meta = {"adult": ("Income $>$50k", "sex", "male", "female"), "bank": ("Term deposit", "age", "$\\geq 25$", "$<25$"),
        "compas": ("No recidivism in 2 years", "race", "Caucasian", "African-American and others"),
        "german": ("Good credit", "sex", "male", "female"), "titanic": ("Survived", "sex", "female", "male")}
DSL = {"compas": "Correctional Offender Management Profiling for Alternative Sanctions (COMPAS)"}
rows = []
for d in ORDER:
    i = info.loc[d]; m = meta[d]
    rows.append(f"{DSL.get(d, DS[d])} & {m[0]} & {m[1]} (privileged: {m[2]}; unprivileged: {m[3]}) & {int(i.rows_full):,} & {int(i.rows_used):,} & {100 * i.positive_rate:.1f} & {100 * i.privileged_share:.1f} & {100 * i.incomplete_rows / i.rows_used:.1f}\\\\".replace(",", "\\,"))
w("tab_datasets", "\\begin{table}[t]\n\\centering\\small\n\\caption{Datasets. ``Used'' is the number of rows in the pipeline audits (we subsample Adult and Bank Marketing, stratified on label and group). ``Positive'' is the share of the favourable label, ``privileged'' is the share of the privileged group and ``incomplete'' is the share of rows with a missing value.}\n\\label{tab:datasets}\n\\begin{tabular}{@{}p{3.6cm}lp{4.2cm}rrrrr@{}}\n\\toprule\nDataset & Favourable label & Sensitive attribute & Rows & Used & Positive (\\%) & Privileged (\\%) & Incomplete (\\%)\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---- library table
full = {"LE": "label encoding", "OHE": "one-hot encoding", "SS": "standard scaling", "MMS": "min-max scaling", "PCA": "PCA", "SKB": "SelectKBest",
        "RFECV": "RFECV", "SVMS": "SVM selection", "MV": "imputation", "DROP": "listwise deletion", "RW": "reweighing", "SMOTE": "SMOTE",
        "USAMP": "undersampling", "FE": "feature engineering"}
CL = {"lr": "LR", "dt": "DT", "rf": "RF", "gb": "GB", "hgb": "HGB", "bag": "Bag", "svm": "SVM", "mlp": "MLP", "knn": "KNN", "nb": "NB"}
lines = []
for d in ORDER:
    items = [f"{n}: {'+'.join(st)} ({CL[c]})" for n, (st, c) in LIB.LIBRARY[d].items()]
    lines.append(f"{DS[d]} & " + "; ".join(items) + "\\\\[3pt]")
total = sum(len(v) for v in LIB.LIBRARY.values())
w("tab_library", "\\begin{table}[t]\n\\centering\\small\n\\caption{The " + str(total) + " short pipelines. Stage codes: Label Encoding (LE), One-Hot Encoding (OHE), Standard Scaling (SS), Min-Max Scaling (MMS), SelectKBest (SKB), SVM-based Selection (SVMS), Missing-Value imputation (MV), listwise deletion (DROP), Reweighing (RW), Undersampling (USAMP) and custom Feature Engineering (FE); PCA, RFECV and SMOTE keep their names. The classifier appears in brackets with the abbreviations of Section~\\ref{sec:library}.}\n\\label{tab:library}\n\\begin{tabular}{@{}lp{12.2cm}@{}}\n\\toprule\nDataset & Pipelines (stages in order)\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---- long pipelines
nm = {"clean": "cleaning", "impute": "imputation", "fe": "feature engineering", "onehot": "one-hot encoding", "standard": "standard scaling", "minmax": "min-max scaling",
      "selectk": "SelectKBest", "pca": "PCA", "smote": "SMOTE", "svm_select": "SVM selection", "undersample": "undersampling", "reweigh": "reweighing"}
names = ["L5a", "L5b", "L6a", "L6b", "L8a", "L8b"]
extra = {"L5a": ["clean", "impute", "onehot", "standard", "selectk"], "L5b": ["impute", "onehot", "standard", "pca", "reweigh"]}
rows = [f"{n} & {len(_LONG[n])} & " + ", ".join(nm[k] for k in _LONG[n]) + "\\\\" for n in names]
w("tab_long", "\\begin{table}[t]\n\\centering\\small\n\\caption{The six long pipelines. All six run with LR on all five datasets. Reweighing in L5b and L6b, SMOTE in L6b and L8a and undersampling in L8b change the training data only; every fitted stage fits on the training data only.}\n\\label{tab:long}\n\\begin{tabular}{@{}llp{9.5cm}@{}}\n\\toprule\nName & Count & Order of stages\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
all_keys = set(k for n in names for k in _LONG[n]) | set(LIB.KEY[a] for d in LIB.LIBRARY.values() for st, _ in d.values() for a in st)
open(os.path.join(OUT, "n_stage_types.txt"), "w").write(str(len(all_keys)))
print("stage types audited:", len(all_keys), sorted(all_keys))

# ---- matching quality
mq = pd.read_csv(f"{R}/tables/matching_quality.csv").set_index("dataset")
rows = [f"{DS[d]} & {mq.loc[d].unpriv_test:.0f} & {mq.loc[d].pairs:.0f} & {mq.loc[d].max_smd:.3f} & {100 * mq.loc[d].share_bal:.0f} & {100 * mq.loc[d].all_balanced:.0f}\\\\" for d in ORDER]
w("tab_matching", "\\begin{table}[t]\n\\centering\\small\n\\caption{Quality of the propensity-score matching behind PFC (means over the 10 splits of the short-pipeline audits). The balance criterion is an SMD below 0.1 for a covariate between matched groups.}\n\\label{tab:matching}\n\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nDataset & Unprivileged test rows & Matched pairs & Largest SMD & Covariates balanced (\\%) & Splits fully balanced (\\%)\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---- validation table
va = pd.read_csv(f"{R}/synthetic/synthetic_attribution.csv")
rows = []
for b in [0.1, 0.25, 0.5, 1.0]:
    cells = []
    for p in [0, 2, 4]:
        r = va[(va.position == p) & (va.strength == b)].iloc[0]
        cells.append(f"{f(r.PF_SPD_at_injected)} & {100 * r.localised_by_PF:.0f} & {100 * r.localised_by_CF:.0f}")
    rows.append(f"{b:g} & " + " & ".join(cells) + "\\\\")
z = va[va.strength == 0]
w("tab_validation", "\\begin{table}[t]\n\\centering\\small\n\\caption{Validation on synthetic data with a planted bias (30 seeds per cell). For each position of the planted stage in the five-stage pipeline (stage 1 and stage 3 precede PCA; stage 5 follows it) the table gives the estimated PF(SPD) of the planted stage and the percentage of seeds in which the planted stage has the strictly largest $|\\mathrm{PF}^{\\mathrm{SPD}}|$ (PF) or $|\\Delta\\mathrm{CF}|$ (CF) of all stages. With no planted bias ($\\beta=0$) the estimate is exactly " + f(z.PF_SPD_at_injected.abs().max()) + " at every position, and the localisation share has no definition.}\n\\label{tab:validation}\n\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n & \\multicolumn{3}{c}{Stage 1} & \\multicolumn{3}{c}{Stage 3} & \\multicolumn{3}{c}{Stage 5}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n$\\beta$ & PF(SPD) & PF (\\%) & CF (\\%) & PF(SPD) & PF (\\%) & CF (\\%) & PF(SPD) & PF (\\%) & CF (\\%)\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ---- top effects
Sh = pd.read_csv(f"{R}/tables/stage_instances_short.csv"); Sh = Sh[Sh.dataset != "titanic"]
top = Sh.reindex(Sh.PFSPD.abs().sort_values(ascending=False).index).head(10)
nmst = {"onehot": "one-hot encoding", "standard": "standard scaling", "minmax": "min-max scaling", "pca": "PCA", "selectk": "SelectKBest", "reweigh": "reweighing", "smote": "SMOTE", "undersample": "undersampling", "fe": "feature engineering", "ordinal": "label encoding", "impute": "imputation", "rfecv": "RFECV", "svm_select": "SVM selection", "drop_rows": "listwise deletion"}
rows = []
for _, r in top.iterrows():
    rows.append(f"{DS[r.dataset]} {r.pipeline} & {nmst[r.stage_key]} & {CL[r.classifier]} & {ci(r.PFSPD, r.PFSPD_lo, r.PFSPD_hi)} & {f(r.PFC_SPD)} & {f(r.CF_shift)} & {r.E_stage:+.0f}\\\\".replace("+", "$+$").replace("-", "$-$") if False else
                f"{DS[r.dataset]} {r.pipeline} & {nmst[r.stage_key]} & {CL[r.classifier]} & {ci(r.PFSPD, r.PFSPD_lo, r.PFSPD_hi)} & {f(r.PFC_SPD)} & {f(r.CF_shift)} & {f(r.E_stage, 0)}\\\\")
w("tab_top", "\\begin{table}[t]\n\\centering\\small\n\\caption{The ten short-pipeline stage instances with the largest $|\\mathrm{PF}^{\\mathrm{SPD}}|$ (Titanic excluded). The table gives PF(SPD) with its 95\\,\\% interval over 10 seeds; PFC denotes the matched-pair version, CF denotes the counterfactual shift and $\\Delta E$ denotes the change in the number of misclassified test rows that the stage causes. A positive PF(SPD) means that the stage moves the positive rate of the unprivileged group up relative to the privileged group.}\n\\label{tab:top}\n\\begin{tabular}{@{}llllrrr@{}}\n\\toprule\nPipeline & Stage & Classifier & PF(SPD) [95\\,\\% interval] & PFC & CF shift & $\\Delta E$\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print("tables written")

# ---- mitigation table
M = pd.read_csv(f"{R}/tables/mitigation_summary_both.csv")
VL = {"baseline_drop_rows": "Listwise deletion (baseline)", "global_impute": "Global mode imputation", "A_group_impute": "A: group-aware imputation", "A+J": "A+J: with jitter",
      "W_only": "W: IPW only", "A+W": "A+W", "A+J+W": "A+J+W"}
blocks = []
for c, nm_ in (("hgb", "HGB"), ("lr", "LR")):
    blocks.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{nm_}}}}}\\\\")
    for v in VL:
        r = M[(M.classifier == c) & (M.variant == v)].iloc[0]
        if v == "baseline_drop_rows":
            de = "-"; dacc = "-"
        else:
            de = f"{r.errors_d:+.0f} [{r.errors_dlo:+.0f}, {r.errors_dhi:+.0f}]".replace("+", "$+$").replace("-", "$-$")
            dacc = f"{100 * r.accuracy_incomplete_rows_d:+.1f}".replace("+", "$+$").replace("-", "$-$")
        blocks.append(f"{VL[v]} & {100 * r.accuracy:.1f} & {de} & {dacc} & {f(r.group_SPD)} & {f(r.group_EOD)} & {f(r.group_AOD)} & {f(r.group_ERD)}\\\\")
    blocks.append("\\addlinespace")
w("tab_mitigation", "\\begin{table}[t]\n\\centering\\small\n\\caption{Missing-value mitigation on Adult (sensitive attribute: age; unprivileged: younger than 25), 20 seeds, complete test set of 9{,}769 rows. Accuracy is in per cent. ``Errors'' is the paired difference in the number of misclassified test rows to the listwise-deletion baseline, with a 95\\,\\% interval over seeds. ``$\\Delta$ incomplete'' is the paired difference, in percentage points, of accuracy on test rows with a missing value (about 728 rows). SPD, EOD, AOD and ERD are the group metrics of the full pipeline; zero is parity, and a negative SPD, EOD or AOD means a disadvantage for the unprivileged group.}\n\\label{tab:mitig}\n\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nVariant & Accuracy & Errors relative to baseline & $\\Delta$ incomplete & SPD & EOD & AOD & ERD\\\\\n\\midrule\n" + "\n".join(blocks[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print("mitigation table written")

# ---- appendix: every short-pipeline instance
REP = {"onehot": "ordinal encoding", "impute": "constant fill"}
rows = []
Sa = pd.read_csv(f"{R}/tables/stage_instances_short.csv")
Sa["o"] = Sa.dataset.map({k: i for i, k in enumerate(ORDER)})
Sa = Sa.sort_values(["o", "pipeline", "position"])
for _, r in Sa.iterrows():
    rep = REP.get(r.stage_key, "identity")
    sig = "yes" if (r.PFSPD_lo > 0 or r.PFSPD_hi < 0) else "no"
    rows.append(f"{DS[r.dataset]} & {r.pipeline} & {nmst[r.stage_key]} & {rep} & {CL[r.classifier]} & {100 * r.accuracy_full:.1f} & {100 * r.accuracy_ablated:.1f} & {ci(r.PFSPD, r.PFSPD_lo, r.PFSPD_hi)} & {sig} & {f(r.E_stage, 0)}\\\\")
hdr = "Dataset & Pipeline & Stage & Replacement & Classifier & Full accuracy (\\%) & Ablated accuracy (\\%) & PF(SPD) [95\\,\\% interval] & Significant & $\\Delta E$\\\\"
w_ = ("{\\small\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{longtable}{@{}lllllrrlcr@{}}\n\\caption{Full before and after comparison of the " + str(len(Sa)) + " stage instances in the short pipelines (Titanic included; 10 seeds). ``Full accuracy'' is the accuracy of the full pipeline and ``Ablated accuracy'' is the accuracy after replacing the stage. PF(SPD) is the change in the statistical-parity difference that the stage causes; ``significant'' means that the 95\\,\\% interval excludes zero; $\\Delta E$ is the change in the number of misclassified test rows that the stage causes.}\n\\label{tab:appendix}\\\\\n\\toprule\n" + hdr + "\n\\midrule\n\\endfirsthead\n\\toprule\n" + hdr + "\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n" + "\n".join(rows) + "\n\\end{longtable}\n}\n")
open(os.path.join(OUT, "tab_appendix.tex"), "w").write(w_)
print("appendix rows", len(rows))


# ---- additional validation tables (Appendix B): other stage types next to the planted stage, other classifiers
pr = pd.read_csv(f"{R}/synthetic/probes/synthetic_probe_attribution.csv")
PROBE_NAME = {"minmax": "Min-max scaling", "selectk": "SelectKBest", "svm_select": "SVM selection", "rfecv": "RFECV",
              "fe": "Feature engineering", "smote": "SMOTE", "undersample": "Undersampling", "reweigh": "Reweighing",
              "pca": "PCA"}
ref1 = pr[(pr.probe == "none") & (pr.strength == 1.0)].iloc[0]
rows = []
for key in PROBE_NAME:
    cells = []
    for where in ["before", "after"]:
        a5 = pr[(pr.probe == key) & (pr["where"] == where) & (pr.strength == 0.5)].iloc[0]
        a10 = pr[(pr.probe == key) & (pr["where"] == where) & (pr.strength == 1.0)].iloc[0]
        cells.append(f"{f(a10.PF_SPD_at_injected)} & {100 * a5.localised_by_PF:.0f} & {100 * a10.localised_by_PF:.0f}")
    rows.append(f"{PROBE_NAME[key]} & " + " & ".join(cells) + "\\\\")
w("tab_probes", 
    "\\begin{table}[t]\n\\centering\\small\n\\caption{Planted-bias test with one other stage type next to the planted stage "
    "(four-stage pipeline: imputation, standard scaling, the planted stage and the stage type of the row, in the order "
    "stated by the column group; LR; 30 seeds per cell). The table gives the estimated PF(SPD) of the planted stage at "
    "$\\beta=1.0$ and the percentage of seeds in which the planted stage has the strictly largest $|\\mathrm{PF}^{\\mathrm{SPD}}|$ "
    "of all stages at $\\beta=0.5$ and $\\beta=1.0$. The pipeline without the extra stage type gives PF(SPD) = "
    + f(ref1.PF_SPD_at_injected) + " at $\\beta=1.0$ and 100\\,\\% localisation. The localisation by $|\\Delta\\mathrm{CF}|$ "
    "is 100\\,\\% in every cell except the cells with PCA before the planted stage (20\\,\\% and 23\\,\\%).}\n"
    "\\label{tab:probes}\n\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & \\multicolumn{3}{c}{Stage type before the planted stage} & "
    "\\multicolumn{3}{c}{Stage type after the planted stage}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
    "Stage type & PF(SPD) & PF (\\%), $\\beta=0.5$ & PF (\\%), $\\beta=1.0$ & PF(SPD) & PF (\\%), $\\beta=0.5$ & PF (\\%), $\\beta=1.0$\\\\\n"
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

rows = []
for clf, label, path in [("lr", "LR", "synthetic"), ("hgb", "HGB", "synthetic/hgb"), ("dt", "DT", "synthetic/dt")]:
    v = pd.read_csv(f"{R}/{path}/synthetic_attribution.csv")
    for p, plab in [(0, "1"), (2, "3"), (4, "5")]:
        cells = []
        for b in [0.5, 1.0]:
            r = v[(v.position == p) & (v.strength == b)].iloc[0]
            cells.append(f"{f(r.PF_SPD_at_injected)} & {100 * r.localised_by_PF:.0f} & {100 * r.localised_by_CF:.0f}")
        rows.append(f"{label if p == 0 else ''} & {plab} & " + " & ".join(cells) + "\\\\")
w("tab_clfval", 
    "\\begin{table}[t]\n\\centering\\small\n\\caption{Planted-bias test with three classifiers (five-stage pipeline of Table~\\ref{tab:validation}; "
    "30 seeds per cell). The planted stage is at position 1, 3 or 5; PCA is stage 4 of the neutral stages, so only position 5 follows PCA. "
    "PF (\\%) and CF (\\%) give the percentage of seeds in which the planted stage has the strictly largest $|\\mathrm{PF}^{\\mathrm{SPD}}|$ "
    "and $|\\Delta\\mathrm{CF}|$ of all stages.}\n\\label{tab:clfval}\n\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n & & "
    "\\multicolumn{3}{c}{$\\beta=0.5$} & \\multicolumn{3}{c}{$\\beta=1.0$}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
    "Classifier & Position & PF(SPD) & PF (\\%) & CF (\\%) & PF(SPD) & PF (\\%) & CF (\\%)\\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

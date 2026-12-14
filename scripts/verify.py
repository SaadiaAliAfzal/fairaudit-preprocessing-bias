"""Check that the code reproduces the stored results.

Usage:
    python scripts/verify.py                  # about 2 minutes: tables, figures, planted-bias results, PCA check
    python scripts/verify.py --extended       # adds the other-stage and other-classifier validation (about 20 minutes)
    python scripts/verify.py --mitigation     # adds the repair study (about 8 minutes)
    python scripts/verify.py --study          # adds the full study with triple terms (about 41 minutes, two cores)

Each step reruns a script into a temporary folder and compares its output with the files in results/.
A step prints "match" when every number agrees (tolerance 1e-9) and "differs" with the first difference
otherwise. The figures are compared by drawing them again from the stored tables; they are checked for existence
and size only, because the pixels depend on the matplotlib version and the installed fonts.
"""
import argparse
import glob
import os
import subprocess
import sys
import tempfile
import time

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PY = sys.executable
RESULTS = os.path.join(ROOT, "results")
TOL = 1e-9
SUMMARY = []


def run(args, label):
    t = time.time()
    p = subprocess.run([PY] + args, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"  {label}: script failed\n{p.stderr[-800:]}")
        return False
    print(f"  {label}: finished in {time.time() - t:.0f} s")
    return True


def compare_csv(stored, fresh, name):
    """Return None when the fresh file agrees with the stored one, else a short message."""
    if not os.path.exists(fresh):
        return f"{name}: not written"
    a, b = pd.read_csv(stored), pd.read_csv(fresh)
    if len(a) != len(b):
        return f"{name}: {len(a)} stored rows, {len(b)} fresh rows"
    for c in a.columns:
        if c not in b.columns:
            return f"{name}: column {c} missing in the fresh file"
        if pd.api.types.is_numeric_dtype(a[c]) and a[c].dtype != bool:
            d = (a[c].astype(float) - b[c].astype(float)).abs().max()
            if not (d <= TOL or pd.isna(d)):
                return f"{name}: column {c} differs by {d:.3g}"
        elif (a[c].astype(str) != b[c].astype(str)).any():
            return f"{name}: column {c} differs"
    return None


def report(step, problems):
    problems = [p for p in problems if p]
    SUMMARY.append((step, not problems))
    print(f"{step}: {'match' if not problems else 'differs'}")
    for p in problems[:5]:
        print("   ", p)


def step_tables(tmp):
    out = os.path.join(tmp, "tables")
    args = ["scripts/summarise.py", "--study", os.path.join(RESULTS, "study"), "--out", out]
    if os.path.isdir(os.path.join(RESULTS, "mitigation")):
        args += ["--mitigation", os.path.join(RESULTS, "mitigation")]
    ok = run(args, "summarise.py")
    probs = [compare_csv(f, os.path.join(out, os.path.basename(f)), os.path.basename(f))
             for f in sorted(glob.glob(os.path.join(RESULTS, "tables", "*.csv")))
             if os.path.basename(f) not in ("synthetic5_pca_mechanism.csv", "synthetic6_pca_mechanism.csv",
                                            "synthetic6_attribution.csv", "synthetic6_stage_rows.csv")]
    report("Summary tables (stage instances, decomposition, matching, classifiers, repair)", probs if ok else ["script failed"])


def step_latex(tmp):
    out = os.path.join(tmp, "tex")
    ok = run(["scripts/make_tables.py", "--results", RESULTS, "--out", out], "make_tables.py")
    probs = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "tex_tables", "tab_*.tex"))):
        g = os.path.join(out, os.path.basename(f))
        if not os.path.exists(g) or open(f, encoding="utf-8").read() != open(g, encoding="utf-8").read():
            probs.append(f"{os.path.basename(f)} differs")
    report("LaTeX tables of the paper (Tables 4 to 13)", probs if ok else ["script failed"])


def step_figures(tmp):
    out = os.path.join(tmp, "figures")
    ok = run(["scripts/make_figures.py", "--results", RESULTS, "--out", out], "make_figures.py")
    probs = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "figures", "fig*.png"))):
        g = os.path.join(out, os.path.basename(f))
        if not os.path.exists(g) or os.path.getsize(g) < 10000:
            probs.append(f"{os.path.basename(f)} not drawn")
    report("Figures 1 to 10 (drawn; compare with results/figures by eye)", probs if ok else ["script failed"])


def step_synthetic(tmp):
    out = os.path.join(tmp, "synthetic")
    ok = run(["scripts/run_synthetic.py", "--seeds", "30", "--out", out], "run_synthetic.py")
    probs = [compare_csv(os.path.join(RESULTS, "synthetic", n), os.path.join(out, n), n)
             for n in ("synthetic_stage_results.csv", "synthetic_attribution.csv", "synthetic_dose_response.csv")]
    report("Planted-bias experiment (Table 7, Figure 2)", probs if ok else ["script failed"])


def step_pca(tmp):
    probs = []
    for tag, extra in (("5", []), ("6", ["--six-stage"])):
        fresh = os.path.join(tmp, f"pca{tag}.csv")
        ok = run(["scripts/check_pca_interaction.py", "--out", fresh] + extra, f"check_pca_interaction.py ({tag} stages)")
        stored = os.path.join(RESULTS, "tables", f"synthetic{tag}_pca_mechanism.csv")
        probs.append(compare_csv(stored, fresh, os.path.basename(stored)) if ok else "script failed")
    report("PCA explanation of the localisation share (Section 5.1)", probs)


def step_extended(tmp):
    probs = []
    runs = [("probes", ["--probes", "--seeds", "30", "--strengths", "0", "0.5", "1.0"],
             ("synthetic_probe_results.csv", "synthetic_probe_attribution.csv")),
            ("hgb", ["--classifier", "hgb", "--seeds", "30", "--strengths", "0", "0.5", "1.0"],
             ("synthetic_stage_results.csv", "synthetic_attribution.csv")),
            ("dt", ["--classifier", "dt", "--seeds", "30", "--strengths", "0", "0.5", "1.0"],
             ("synthetic_stage_results.csv", "synthetic_attribution.csv"))]
    for name, args, files in runs:
        out = os.path.join(tmp, "ext", name)
        ok = run(["scripts/run_synthetic.py"] + args + ["--out", out], f"run_synthetic.py ({name})")
        for n in files:
            probs.append(compare_csv(os.path.join(RESULTS, "synthetic", name, n), os.path.join(out, n), f"{name}/{n}")
                         if ok else "script failed")
    report("Other stage types and other classifiers (Appendix B, Tables 12 and 13)", probs)


def step_mitigation(tmp):
    probs = []
    for c in ("hgb", "lr"):
        out = os.path.join(tmp, "mit", c)
        ok = run(["scripts/run_mitigation.py", "--classifier", c, "--seeds", "20", "--out", out], f"run_mitigation.py ({c})")
        for n in ("mitigation_runs.csv", "mitigation_summary.csv"):
            probs.append(compare_csv(os.path.join(RESULTS, "mitigation", c, n), os.path.join(out, n), f"{c}/{n}") if ok else "script failed")
    report("Repair study (Table 10, Figure 9)", probs)


def step_study(tmp):
    out = os.path.join(tmp, "study")
    ok = run(["scripts/run_study.py", "--out", out, "--seeds", "10", "--cap", "10000", "--triples", "--jobs", "2"],
             "run_study.py (about 41 minutes)")
    probs = []
    if ok:
        for f in sorted(glob.glob(os.path.join(RESULTS, "study", "*", "*.csv"))):
            rel = os.path.relpath(f, os.path.join(RESULTS, "study"))
            probs.append(compare_csv(f, os.path.join(out, rel), rel))
    report("Full study (Tables 6 and 8 to 11, Figures 3 to 8)", probs if ok else ["script failed"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extended", action="store_true", help="also rerun the other-stage and other-classifier validation")
    ap.add_argument("--mitigation", action="store_true", help="also rerun the repair study")
    ap.add_argument("--study", action="store_true", help="also rerun the full study")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        step_tables(tmp)
        step_latex(tmp)
        step_figures(tmp)
        step_synthetic(tmp)
        step_pca(tmp)
        if a.extended:
            step_extended(tmp)
        if a.mitigation:
            step_mitigation(tmp)
        if a.study:
            step_study(tmp)
    print("\nSummary")
    for s, ok in SUMMARY:
        print(f"  {'match ' if ok else 'DIFFERS'}  {s}")
    sys.exit(0 if all(ok for _, ok in SUMMARY) else 1)


if __name__ == "__main__":
    main()

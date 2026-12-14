"""Draw Figures 1 to 9 of the paper from the result tables.

Usage:  python scripts/make_figures.py --results results --out figures [--only 2 5 9]

Reads  results/tables/*.csv (written by scripts/summarise.py) and results/synthetic/synthetic_attribution.csv.
Writes fig1_framework.png, fig2_validation.png, fig3_stage_risk.png, fig4_perspectives.png,
fig5_decomposition.png, fig6_local_global.png, fig7_long_pipelines.png, fig8_classifier_sensitivity.png and
fig9_mitigation.png. Only matplotlib, numpy, pandas and scipy are needed.

What each figure shows (the plotted values come from the tables, nothing is typed in):
  1  schematic of the framework (no data)
  2  planted-bias validation: effect, localisation share and counterfactual shift against bias strength
  3  PF(SPD) and counterfactual shift of the 79 short-pipeline stage instances, by stage type
  4  group-level PF against the matched-pair PFC and the counterfactual shift
  5  total misprediction decomposition: Adult L8a example, composition by length, number of fits
  6  group-level against local PF(SPD) and the number of significant instances
  7  PF(SPD) of every stage in the 30 long-pipeline audits and the position of the largest effect
  8  stage effects for ten classifiers on COMPAS and German Credit
  9  missing-value repair study on Adult
  10 planted-bias test with other stage types and other classifiers (Appendix B)
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy import stats  # noqa: E402

# Colour is bound to meaning and reused in every figure (Okabe-Ito palette, colour-vision safe).
C = {"PF": "#0072B2", "PFC": "#E69F00", "CF": "#CC79A7", "ok": "#56B4E9", "alarm": "#D55E00",
     "grey": "#8C8C8C", "light": "#D9D9D9", "dark": "#333333", "teal": "#009E73"}
VS_COLORS = {0: "#D9D9D9", 1: "#56B4E9", 2: "#D55E00", 3: "#555555"}
DATASET_COLORS = {"Adult": "#0072B2", "Bank": "#E69F00", "German": "#009E73", "Titanic": "#CC79A7", "COMPAS": "#56B4E9"}
DS_NAME = {"adult": "Adult", "bank": "Bank", "german": "German", "titanic": "Titanic", "compas": "COMPAS"}
STAGE_LABEL = {"ordinal": "Ordinal encoding", "onehot": "One-hot encoding", "standard": "Standard scaling",
               "minmax": "Min-max scaling", "pca": "PCA", "selectk": "SelectKBest", "rfecv": "RFECV",
               "svm_select": "SVM selection", "impute": "Imputation", "knn_impute": "KNN imputation",
               "drop_rows": "Listwise deletion", "group_impute": "Group imputation", "reweigh": "Reweighing",
               "smote": "SMOTE", "undersample": "Undersampling", "fe": "Feature engineering", "clean": "Cleaning"}
CLF_LABEL = {"lr": "LR", "dt": "DT", "rf": "RF", "gb": "GB", "hgb": "HGB", "bag": "Bagging", "svm": "SVM",
             "mlp": "MLP", "knn": "KNN", "nb": "NB"}
FULL_W = 7.0


def start():
    """One style for all figures: three font sizes (9, 8, 7 pt), open frame, outward ticks, no legend frame."""
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 0.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("written", os.path.join(out, name))


def sigcol(d, c):
    return (d[c + "_lo"] > 0) | (d[c + "_hi"] < 0)


# --------------------------------------------------------------------------------------------- Figure 1
def fig1(res, out):
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec=C["dark"], ls="-", lw=1.0, tc=None, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec, ls=ls, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc or C["dark"])

    def arrow(x0, y0, x1, y1, color=C["dark"], lw=1.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=color, lw=lw))

    def row(y, label, replaced, yhat):
        ax.text(0, y + 11, label, fontsize=9, fontweight="bold", ha="left")
        x = 0
        for i, n in enumerate(["S1", "S2", "S3", "S4"]):
            if replaced and i == 1:
                box(x, y, 9, 7, "identity", ec=C["alarm"], ls=(0, (3, 2)), lw=1.4, tc=C["alarm"])
            else:
                box(x, y, 9, 7, n, fc="#EAF3FA", ec=C["PF"])
            arrow(x + 9.5, y + 3.5, x + 12.0, y + 3.5)
            x += 12.5
        box(x, y, 11, 7, "Classifier", fc="#F2F2F2")
        arrow(x + 11.5, y + 3.5, x + 14.3, y + 3.5)
        ax.text(x + 14.6, y + 3.5, yhat, fontsize=9, va="center")

    row(42, "Full pipeline P", False, r"$\hat{y}(P)$")
    row(25, "Ablated pipeline P*", True, r"$\hat{y}(P^{*})$")
    ax.text(12.5 + 4.5, 22.3, "stage S2 replaced", fontsize=7, color=C["alarm"], ha="center")
    ax.text(0, 39.6, "same split, seed and classifier", fontsize=7, color=C["grey"], ha="left")
    ax.add_patch(Circle((67.0, 36.5), 3.0, fc="white", ec=C["dark"], lw=1.0))
    ax.text(67.0, 36.5, r"$\neq$", ha="center", va="center", fontsize=9)
    arrow(62.5, 44.5, 65.7, 39.2); arrow(62.5, 28.5, 65.7, 33.8)
    ax.text(73, 54, "Diagnostics", fontsize=9, fontweight="bold", ha="left")
    diag = [("PF: group flip metrics", C["PF"], 47.0), ("PFC: matched pairs", C["PFC"], 39.5),
            ("CF: attribute flip", C["CF"], 32.0), ("VS, TMD: states, shares", C["alarm"], 24.5)]
    for t, col, y in diag:
        box(73, y - 3.0, 26, 6.0, "", ec=col, lw=1.5)
        ax.text(86, y, t, ha="center", va="center", fontsize=7, color=C["dark"])
        arrow(70.3, 36.5, 72.4, y, color=C["grey"], lw=0.8)
    ax.text(0, 15.0, "Audit and repair loop", fontsize=9, fontweight="bold", ha="left")
    x = 0
    for i, s in enumerate(["Compute", "Detect", "Diagnose", "Intervene", "Verify"]):
        box(x, 5.0, 15.5, 7, s, fc="#F2F2F2")
        if i < 4:
            arrow(x + 16.0, 8.5, x + 19.6, 8.5)
        x += 20.5
    ax.text(0, 0.5, "A change is accepted only if disparity falls below the tolerance and accuracy stays above the floor.",
            fontsize=7, color=C["grey"], ha="left")
    save(fig, out, "fig1_framework.png")


# --------------------------------------------------------------------------------------------- Figure 2
def fig2(res, out):
    r = pd.read_csv(os.path.join(res, "synthetic", "synthetic_attribution.csv"))
    groups = {"Stages 1 and 3 of 5 (before PCA)": (0, C["PF"]), "Stage 5 of 5 (after PCA)": (4, C["grey"])}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.42))
    for lab, (p, col) in groups.items():
        g = r[r.position == p]
        axs[0].errorbar(g.strength, g.PF_SPD_at_injected, yerr=[g.PF_SPD_at_injected - g.PF_SPD_lo, g.PF_SPD_hi - g.PF_SPD_at_injected],
                        color=col, marker="o", ms=4, lw=1.3, capsize=2, label=lab)
        m = g.strength > 0
        axs[1].plot(g.strength[m], g.localised_by_PF[m] * 100, color=col, marker="o", ms=4, lw=1.3)
        axs[2].errorbar(g.strength, g.CF_shift_at_injected, yerr=[g.CF_shift_at_injected - g.CF_lo, g.CF_hi - g.CF_shift_at_injected],
                        color=col, marker="o", ms=4, lw=1.3, capsize=2)
    axs[0].set_ylabel("PF (SPD) at injected stage"); axs[0].axhline(0, color=C["light"], lw=0.8, zorder=0)
    axs[1].set_ylabel("Seeds localising the stage (%)"); axs[1].set_ylim(0, 105)
    axs[2].set_ylabel("Counterfactual shift"); axs[2].axhline(0, color=C["light"], lw=0.8, zorder=0)
    for a in axs:
        a.set_xlabel("Injected bias (SD)"); a.margins(x=0.06)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    for a, lt in zip(axs, "abc"):
        panel_letter(a, lt)
    save(fig, out, "fig2_validation.png")


# --------------------------------------------------------------------------------------------- Figure 3
def fig3(res, out):
    T = pd.read_csv(os.path.join(res, "tables", "stage_instances_short.csv"))
    T["sig_pf"] = sigcol(T, "PFSPD"); T["sig_cf"] = sigcol(T, "CF_shift")
    order = T.groupby("stage_key").PFSPD.apply(lambda s: s.abs().mean()).sort_values().index.tolist()
    counts = T.groupby("stage_key").size()
    ds_col = {k: DATASET_COLORS[v] for k, v in DS_NAME.items()}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.3), sharey=True, gridspec_kw=dict(wspace=0.06))
    rng = np.random.default_rng(0)
    for ax, col, sig, xl in ((axs[0], "PFSPD", "sig_pf", "PF (SPD)"), (axs[1], "CF_shift", "sig_cf", "Counterfactual shift")):
        ax.axvline(0, color=C["light"], lw=0.9, zorder=0)
        for i, k in enumerate(order):
            d = T[T.stage_key == k]
            y = i + rng.uniform(-0.17, 0.17, len(d))
            for ds, g in d.groupby("dataset"):
                yy = y[d.dataset.values == ds]
                s = g[sig].values
                ax.scatter(g[col][s], yy[s], s=20, color=ds_col[ds], edgecolor="white", lw=0.4, zorder=3)
                ax.scatter(g[col][~s], yy[~s], s=20, facecolor="white", edgecolor=ds_col[ds], lw=0.9, zorder=3)
        ax.set_xlabel(xl); ax.margins(x=0.06)
    axs[0].set_yticks(range(len(order)))
    axs[0].set_yticklabels([f"{STAGE_LABEL[k]} (n={counts[k]})" for k in order])
    axs[0].set_ylim(-0.7, len(order) - 0.3)
    h = [Line2D([], [], marker="o", ls="", color=ds_col[k], label=DS_NAME[k], ms=5) for k in DS_NAME]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=C["dark"], label="interval includes 0", ms=5),
          Line2D([], [], marker="o", ls="", color=C["dark"], label="interval excludes 0", ms=5)]
    fig.legend(handles=h, loc="upper center", ncol=7, fontsize=7, bbox_to_anchor=(0.5, 1.03), columnspacing=1.0, handletextpad=0.3)
    for a, l in zip(axs, "ab"):
        panel_letter(a, l, dx=-0.06 if a is axs[1] else -0.5)
    save(fig, out, "fig3_stage_risk.png")


# --------------------------------------------------------------------------------------------- Figure 4
def fig4(res, out):
    act = pd.read_csv(os.path.join(res, "tables", "perspective_instances.csv"))
    a = act.dropna(subset=["PFSPD", "CF_shift", "PFC_SPD"])
    r_abs = stats.spearmanr(a.PFSPD.abs(), a.CF_shift.abs())[0]
    r_pf_pfc = stats.spearmanr(a.PFSPD, a.PFC_SPD)[0]
    ds_col = DATASET_COLORS
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), gridspec_kw=dict(wspace=0.32))
    for ax in axs:
        ax.axhline(0, color=C["light"], lw=0.8, zorder=0); ax.axvline(0, color=C["light"], lw=0.8, zorder=0)
    for ds, d in act.groupby("dataset"):
        col = ds_col[DS_NAME[ds]]
        for flag in (True, False):
            g = d[d.balanced == flag]
            kw = dict(s=16, color=col, edgecolor="white", lw=0.3) if flag else dict(s=16, facecolor="white", edgecolor=col, lw=0.9)
            axs[0].scatter(g.PFSPD, g.PFC_SPD, zorder=3, **kw)
            axs[1].scatter(g.PFSPD.abs(), g.CF_shift.abs(), zorder=3, **kw)
    lim = max(act.PFSPD.abs().max(), act.PFC_SPD.abs().max()) * 1.05
    axs[0].plot([-lim, lim], [-lim, lim], ls="--", color="0.55", lw=0.8, zorder=1)
    axs[0].set_xlabel("PF (SPD), group level"); axs[0].set_ylabel("PFC (SPD), matched pairs")
    axs[1].set_xlabel("|PF (SPD)|, group level"); axs[1].set_ylabel("|Counterfactual shift|")
    for ax in axs:
        ax.margins(0.06)
    axs[0].set_title(f"Spearman ρ = {r_pf_pfc:.2f}", loc="right", fontsize=7)
    axs[1].set_title(f"Spearman ρ = {r_abs:.2f}", loc="right", fontsize=7)
    h = [Line2D([], [], marker="o", ls="", color=ds_col[k], label=k, ms=5) for k in ds_col]
    h += [Line2D([], [], marker="o", ls="", mfc="white", mec=C["dark"], label="balance check failed", ms=5),
          Line2D([], [], marker="o", ls="", color=C["dark"], label="balance check passed", ms=5)]
    fig.legend(handles=h, loc="upper center", ncol=7, fontsize=7, bbox_to_anchor=(0.5, 1.07), columnspacing=1.0, handletextpad=0.3)
    for ax, l in zip(axs, "ab"):
        panel_letter(ax, l)
    save(fig, out, "fig4_perspectives.png")


# --------------------------------------------------------------------------------------------- Figure 5
def fig5(res, out):
    S = pd.read_csv(os.path.join(res, "tables", "tmd_by_run_triple_signed.csv"))
    L = pd.read_csv(os.path.join(res, "tables", "tmd_by_length_triple.csv"))
    G0 = pd.read_csv(os.path.join(res, "tables", "tmd_by_length.csv")); G0 = G0[G0.tag == "short"].copy(); G0["r_triple"] = 0.0
    cols_ = ["tag", "n", "r_stage", "r_pair", "r_triple", "r_residual"]
    G = pd.concat([G0[cols_], L[cols_]])
    order = [("short", 1), ("short", 2), ("short", 3), ("long", 5), ("long", 6), ("long", 8)]
    G = G.set_index(["tag", "n"]).loc[order].reset_index()
    ex = S[(S.dataset == "adult") & (S.pipeline == "L8a")]
    vals = [ex.data.mean(), ex.stage.mean(), ex.pair.mean(), ex.triple.mean(), ex.residual.mean()]; M = ex.errors_full.mean()
    n = np.arange(1, 11); c2 = 1 + n + n * (n - 1) // 2; c3 = c2 + n * (n - 1) * (n - 2) // 6
    fig = plt.figure(figsize=(7.0, 3.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.35, 0.9], wspace=0.62)
    ax = fig.add_subplot(gs[0])
    labels = ["Data", "Stages", "Pairs", "Triples", "Resid.", "Total"]
    cum = np.cumsum([0] + vals); cols = [C["dark"], VS_COLORS[1], VS_COLORS[2], VS_COLORS[3], "#999999"]
    for i, v in enumerate(vals):
        lo, hi = sorted((cum[i], cum[i + 1])); ax.bar(i, hi - lo, bottom=lo, color=cols[i], width=0.7)
    ax.bar(5, M, color=C["dark"], width=0.7, alpha=0.35)
    ax.axhline(0, color=C["light"], lw=0.8, zorder=0)
    ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Misclassified test rows"); ax.margins(y=0.08)
    ax2 = fig.add_subplot(gs[1]); x = np.arange(len(G)); bot = np.zeros(len(G))
    for col, lab, c in (("r_stage", "Stage terms", VS_COLORS[1]), ("r_pair", "Pair terms", VS_COLORS[2]),
                        ("r_triple", "Triple terms", VS_COLORS[3]), ("r_residual", "Residual", "#999999")):
        ax2.bar(x, G[col], bottom=bot, label=lab, color=c, width=0.7); bot += G[col].values
    ax2.set_xticks(x); ax2.set_xticklabels([f"{'S' if t == 'short' else 'L'}{k}" for t, k in zip(G.tag, G.n)], fontsize=7)
    ax2.set_ylabel("Sum of |terms| / total errors"); ax2.set_xlabel("Pipeline length (stages)")
    ax2.set_ylim(0, 7.4); ax2.legend(fontsize=6.5, loc="upper left", ncol=1)
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(n, c3, color=VS_COLORS[3], lw=1.3); ax3.plot(n, c2, color=VS_COLORS[2], lw=1.3)
    sl = np.array([1, 2, 3, 5, 6, 8]); lg = np.array([5, 6, 8])
    ax3.scatter(lg, 1 + lg + lg * (lg - 1) // 2 + lg * (lg - 1) * (lg - 2) // 6, color=VS_COLORS[3], s=18, zorder=3)
    ax3.scatter(sl, 1 + sl + sl * (sl - 1) // 2, color=VS_COLORS[2], s=14, zorder=3)
    ax3.text(1.6, 150, "up to triples", color=VS_COLORS[3], fontsize=7, ha="left")
    ax3.text(9.9, 8, "up to pairs", color=VS_COLORS[2], fontsize=7, ha="right")
    ax3.set_xlabel("Number of stages n"); ax3.set_ylabel("Pipeline fits per run"); ax3.margins(0.06)
    for a, l in zip((ax, ax2, ax3), "abc"):
        panel_letter(a, l, dx=-0.3)
    save(fig, out, "fig5_decomposition.png")


# --------------------------------------------------------------------------------------------- Figure 6
def fig6(res, out):
    ok = pd.read_csv(os.path.join(res, "tables", "local_global_instances.csv"))
    cnt = pd.Series(np.select([ok.sg & ok.sl, ok.sg & ~ok.sl, ~ok.sg & ok.sl], ["both", "global only", "local only"], "neither")).value_counts()
    ok["lz"] = ok.PFlocal_SPD.abs().clip(lower=1e-3)
    ds_col = DATASET_COLORS
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(wspace=0.38, width_ratios=[1.25, 1]))
    ax = axs[0]
    for ds, d in ok.groupby("dataset"):
        ax.scatter(d.PFSPD.abs(), d.lz, s=18, color=ds_col[DS_NAME[ds]], edgecolor="white", lw=0.3, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); lims = [0.004, 3.0]
    ax.plot(lims, lims, ls="--", color="0.55", lw=0.8, zorder=1); ax.set_xlim(lims); ax.set_ylim(0.0007, 3.0)
    ax.set_xlabel("|PF (SPD)|, all test rows"); ax.set_ylabel("|PF (SPD)|, harmed rows only")
    ax = axs[1]; keys = ["both", "global only", "local only", "neither"]
    ax.barh(range(4), [cnt.get(k, 0) for k in keys], color=[VS_COLORS[2], VS_COLORS[1], "#E69F00", "#BBBBBB"], height=0.65)
    ax.set_yticks(range(4)); ax.set_yticklabels(["Both", "Global only", "Local only", "Neither"]); ax.invert_yaxis()
    for i, k in enumerate(keys):
        ax.text(cnt.get(k, 0) + 0.8, i, str(cnt.get(k, 0)), va="center", fontsize=7)
    ax.set_xlabel("Stage instances with interval excluding 0"); ax.margins(x=0.12)
    h = [Line2D([], [], marker="o", ls="", color=ds_col[DS_NAME[k]], label=f"{DS_NAME[k]} ({(ok.dataset == k).sum()})", ms=5)
         for k in ["adult", "bank", "compas", "german", "titanic"]]
    fig.legend(handles=h, loc="upper center", ncol=5, fontsize=7, bbox_to_anchor=(0.32, 1.04), columnspacing=1.0, handletextpad=0.3)
    for a, l in zip(axs, "ab"):
        panel_letter(a, l, dx=-0.2)
    save(fig, out, "fig6_local_global.png")


# --------------------------------------------------------------------------------------------- Figure 7
def fig7(res, out):
    TL = pd.read_csv(os.path.join(res, "tables", "stage_instances_long.csv")); TL["sig"] = sigcol(TL, "PFSPD")
    big = TL.loc[TL.groupby(["dataset", "pipeline"]).PFSPD.apply(lambda s: s.abs().idxmax())]
    P = TL.pivot_table(index=["dataset", "pipeline"], columns="position", values="PFSPD", aggfunc="first")
    Sg = TL.pivot_table(index=["dataset", "pipeline"], columns="position", values="sig", aggfunc="first").reindex_like(P)
    order = sorted(P.index, key=lambda t: (["adult", "bank", "compas", "german", "titanic"].index(t[0]), t[1])); P = P.loc[order]; Sg = Sg.loc[order]
    Mx = P.values.astype(float); lab = [f"{DS_NAME[d]} {p}" for d, p in P.index]
    fig = plt.figure(figsize=(7.0, 5.4)); gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.6)
    ax = fig.add_subplot(gs[0]); cm = plt.get_cmap("RdBu_r").copy(); cm.set_bad("#EDEDED")
    im = ax.imshow(np.ma.masked_invalid(Mx), aspect="auto", cmap=cm, norm=mcolors.TwoSlopeNorm(0, -0.3, 0.3), interpolation="nearest")
    im.set_clim(-0.3, 0.3)
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            if Sg.values[i, j] == True:  # noqa: E712
                ax.plot(j, i, marker="o", color="k", ms=2.2)
    ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab, fontsize=7); ax.set_xticks(range(Mx.shape[1]))
    ax.set_xticklabels([str(c) for c in P.columns]); ax.set_xlabel("Stage position"); ax.tick_params(length=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, extend="both"); cb.set_label("PF (SPD)")
    ax2 = fig.add_subplot(gs[1]); pos_all = np.arange(1, 9); tot = big.position.value_counts().reindex(pos_all, fill_value=0)
    ax2.bar(pos_all, tot.values, color=VS_COLORS[2], width=0.7); ax2.set_xlabel("Position of the largest-effect stage")
    ax2.set_ylabel("Pipelines"); ax2.set_xticks(pos_all); ax2.margins(y=0.1)
    panel_letter(ax, "a", dx=-0.32); panel_letter(ax2, "b", dx=-0.3)
    save(fig, out, "fig7_long_pipelines.png")


# --------------------------------------------------------------------------------------------- Figure 8
def fig8(res, out):
    K = pd.read_csv(os.path.join(res, "tables", "classifier_sensitivity.csv")); K = K[K.stage_key.isin(["onehot", "standard"])]
    clf_order = ["lr", "svm", "mlp", "knn", "nb", "dt", "rf", "bag", "gb", "hgb"]
    cols = [("PFSPD", "onehot", "One-hot\nPF"), ("PFSPD", "standard", "Scaling\nPF"),
            ("CF_shift", "onehot", "One-hot\nCF"), ("CF_shift", "standard", "Scaling\nCF")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, ds in zip(axs, ("compas", "german")):
        d = K[K.dataset == ds]; Mx = np.full((len(clf_order), 4), np.nan); Sx = np.zeros_like(Mx, dtype=bool)
        for j, (col, st, _) in enumerate(cols):
            g = d[d.stage_key == st].set_index("classifier").reindex(clf_order)
            Mx[:, j] = g[col].values; Sx[:, j] = ((g[col + "_lo"] > 0) | (g[col + "_hi"] < 0)).values
        im = ax.imshow(Mx, aspect="auto", cmap="RdBu_r", norm=mcolors.TwoSlopeNorm(0, -0.15, 0.15)); im.set_clim(-0.15, 0.15)
        for i in range(Mx.shape[0]):
            for j in range(4):
                if Sx[i, j]:
                    ax.plot(j, i, marker="o", color="k", ms=2.6)
        ax.axvline(1.5, color="white", lw=2.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([c[2] for c in cols], fontsize=7)
        ax.set_title(DS_NAME[ds], fontsize=8, pad=6); ax.tick_params(length=2)
    axs[0].set_yticks(range(len(clf_order))); axs[0].set_yticklabels([CLF_LABEL[c] for c in clf_order])
    cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.02, extend="both"); cb.set_label("Mean over seeds")
    panel_letter(axs[0], "a", dx=-0.22); panel_letter(axs[1], "b", dx=-0.06)
    save(fig, out, "fig8_classifier_sensitivity.png")


# --------------------------------------------------------------------------------------------- Figure 9
def fig9(res, out):
    T = pd.read_csv(os.path.join(res, "tables", "mitigation_summary_both.csv"))
    V = ["baseline_drop_rows", "global_impute", "A_group_impute", "A+J", "W_only", "A+W", "A+J+W"]
    VL = ["Deletion\n(baseline)", "Global\nimputation", "A", "A+J", "W", "A+W", "A+J+W"]
    metrics = [("accuracy", "Accuracy"), ("group_SPD", "SPD"), ("group_EOD", "EOD"), ("group_ERD", "ERD")]
    cols = {"hgb": "#0072B2", "lr": "#D55E00"}; mk = {"hgb": "o", "lr": "s"}
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 3.0), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (m, lab) in zip(axs, metrics):
        for k, c in enumerate(("hgb", "lr")):
            t = T[T.classifier == c].set_index("variant").loc[V]
            y = np.arange(len(V)) + (k - 0.5) * 0.28
            ax.errorbar(t[m], y, xerr=[t[m] - t[m + "_lo"], t[m + "_hi"] - t[m]], fmt=mk[c], color=cols[c], ms=3.6, lw=0.9,
                        capsize=0, label={"hgb": "Gradient boosting", "lr": "Logistic regression"}[c])
        if m != "accuracy":
            ax.axvline(0, color=C["light"], lw=0.8, zorder=0)
        ax.set_xlabel(lab); ax.margins(x=0.08); ax.tick_params(axis="x", labelsize=7)
    axs[0].set_yticks(range(len(V))); axs[0].set_yticklabels(VL, fontsize=7); axs[0].invert_yaxis()
    axs[0].set_xlim(0.76, 0.89)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.06))
    for a, lt in zip(axs, "abcd"):
        panel_letter(a, lt, dx=-0.08 if a is not axs[0] else -0.55)
    save(fig, out, "fig9_mitigation.png")


# --------------------------------------------------------------------------------------------- Figure 10
def fig10(res, out):
    pr = pd.read_csv(os.path.join(res, "synthetic", "probes", "synthetic_probe_attribution.csv"))
    pr = pr[pr.strength == 1.0]
    order = ["pca", "fe", "svm_select", "rfecv", "selectk", "undersample", "smote", "reweigh", "minmax"]
    lab = {"pca": "PCA", "fe": "Feature engineering", "svm_select": "SVM selection", "rfecv": "RFECV", "selectk": "SelectKBest",
           "undersample": "Undersampling", "smote": "SMOTE", "reweigh": "Reweighing", "minmax": "Min-max scaling"}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1, 1], wspace=0.5))
    sty = {"before": (C["PF"], "o"), "after": (C["PFC"], "s")}
    for k, st in enumerate(order):
        for w, off in (("before", -0.13), ("after", 0.13)):
            r = pr[(pr.probe == st) & (pr["where"] == w)].iloc[0]
            col, mk = sty[w]
            axs[0].scatter(100 * r.localised_by_PF, k + off, color=col, marker=mk, s=22, zorder=3)
            axs[1].scatter(r.effect_ratio_to_reference, k + off, color=col, marker=mk, s=22, zorder=3)
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([lab[k] for k in order], fontsize=7); axs[0].invert_yaxis()
    axs[1].set_yticks(range(len(order))); axs[1].set_yticklabels([]); axs[1].invert_yaxis()
    axs[0].set_xlabel("Seeds localising (%)"); axs[0].set_xlim(0, 105)
    axs[1].set_xlabel("Effect relative to reference"); axs[1].axvline(1, color=C["light"], lw=0.8, zorder=0); axs[1].set_xlim(0, 1.15)
    h = [Line2D([], [], marker="o", ls="", color=C["PF"], label="extra stage before the planted stage", ms=5),
         Line2D([], [], marker="s", ls="", color=C["PFC"], label="extra stage after the planted stage", ms=5)]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.36, 1.03), columnspacing=1.2, handletextpad=0.3)
    cols = {"lr": C["PF"], "hgb": C["teal"], "dt": C["CF"]}
    paths = {"lr": "synthetic_attribution.csv", "hgb": os.path.join("hgb", "synthetic_attribution.csv"), "dt": os.path.join("dt", "synthetic_attribution.csv")}
    for c, mk in (("lr", "o"), ("hgb", "s"), ("dt", "^")):
        v = pd.read_csv(os.path.join(res, "synthetic", paths[c])); v = v[v.strength == 1.0].sort_values("position")
        axs[2].plot(range(3), 100 * v.localised_by_PF.values, color=cols[c], marker=mk, ms=4, lw=1.2, label=CLF_LABEL[c])
    axs[2].set_xticks(range(3)); axs[2].set_xticklabels(["1", "3", "5\n(after PCA)"], fontsize=7)
    axs[2].set_xlabel("Planted stage position"); axs[2].set_ylabel("Seeds localising (%)"); axs[2].set_ylim(0, 105); axs[2].margins(x=0.1)
    axs[2].legend(fontsize=7, loc="lower left")
    for a, l in zip(axs, "abc"):
        panel_letter(a, l, dx=-0.55 if a is axs[0] else -0.3)
    save(fig, out, "fig10_other_stages_classifiers.png")


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8, 9: fig9, 10: fig10}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--only", type=int, nargs="+", default=list(FIGS))
    a = ap.parse_args()
    start()
    for k in a.only:
        FIGS[k](a.results, a.out)


if __name__ == "__main__":
    main()

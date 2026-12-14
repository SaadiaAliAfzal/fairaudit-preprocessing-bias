# fairaudit

Code for the paper "Beyond Output Auditing: Diagnosing Preprocessing Bias in Machine Learning Pipelines". It implements controlled ablation of preprocessing stages and the diagnostics defined
in the paper (Equations 2 to 11).

## Installation and tests

    pip install -r requirements.txt
    python -m pytest -q tests          # 48 tests, about 10 seconds

## Contents

| Path | Purpose |
|---|---|
| `fairaudit/metrics.py` | Preprocessing-fairness (PF) metrics SPD, EOD, AOD, ERD; local scope; Volatility Score; counterfactual shift; confidence intervals |
| `fairaudit/matching.py` | Propensity-score matching (1:1, no replacement, caliper 0.2 SD, SMD check) |
| `fairaudit/stages.py` | 18 preprocessing stages, each with a defined replacement for the ablation |
| `fairaudit/pipeline.py` | `PipelineSpec` and `AuditPipeline` (fit, predict, ablate) |
| `fairaudit/audit.py` | Audit of one pipeline on one split: ablations, diagnostics, decomposition |
| `fairaudit/synthetic.py` | Planted-bias validation experiment |
| `fairaudit/mitigation.py` | Missing-value mitigation study on Adult with component ablation |
| `fairaudit/configs.py` | Long (5, 6, 8 stage) pipelines and generic short pipelines |
| `fairaudit/library.py` | The 51 short pipelines of the study (stage lists and classifiers per dataset) |
| `scripts/` | Command-line runners (`run_study.py` runs the full study), `summarise.py`, `make_tables.py`, `make_figures.py` (tables and figures of the paper) and `verify.py` (compares a fresh run with the stored results) |

## Quick start

    python scripts/run_audit.py --dataset compas --pipelines long --classifier lr --seeds 30 --out results/compas_long
    python scripts/run_synthetic.py --seeds 30 --out results/synthetic
    python scripts/run_mitigation.py --classifier hgb --seeds 30 --out results/mitigation

Public datasets are downloaded on first use into `FAIRAUDIT_DATA` (default: the `data_cache` folder next to
`fairaudit/`; the URLs are in `fairaudit/datasets.py`). The SHA-256 hash of each data file is written to the
results. The Adult data are the full 48,842-row file and the Bank Marketing data the 41,188-row file
(semicolon-separated, `duration` removed); `--data-path` overrides the download.

## Reproducing the study

Run the commands in this order from the folder that holds `fairaudit/` and `scripts/`:

    python scripts/run_study.py --out results/study --seeds 10 --cap 10000 --triples --jobs 2   # 1. audits: short, long, classifiers, triple terms
    python scripts/run_synthetic.py --seeds 30 --out results/synthetic                           # 2. planted-bias experiment
    python scripts/run_synthetic.py --probes --seeds 30 --strengths 0 0.5 1.0 --out results/synthetic/probes   # 2b. other stage types
    python scripts/run_synthetic.py --classifier hgb --seeds 30 --strengths 0 0.5 1.0 --out results/synthetic/hgb   # 2c. other classifiers
    python scripts/run_synthetic.py --classifier dt  --seeds 30 --strengths 0 0.5 1.0 --out results/synthetic/dt
    python scripts/check_pca_interaction.py --out results/tables/synthetic5_pca_mechanism.csv    # 3. PCA check, five stages
    python scripts/check_pca_interaction.py --six-stage --out results/tables/synthetic6_pca_mechanism.csv
    python scripts/run_mitigation.py --classifier hgb --seeds 20 --out results/mitigation/hgb    # 4. repair study
    python scripts/run_mitigation.py --classifier lr  --seeds 20 --out results/mitigation/lr
    python scripts/summarise.py --study results/study --mitigation results/mitigation --out results/tables   # 5. derived tables
    python scripts/make_tables.py --results results --out results/tex_tables                     # 6. LaTeX tables of the paper
    python scripts/make_figures.py --results results --out results/figures                       # 7. Figures 1 to 10

`run_study.py` subsamples Adult and Bank Marketing to `--cap` rows (stratified on label and group) for the
pipeline audits, runs the 51 short pipelines and the six long pipelines (logistic regression), and runs ten
classifiers on COMPAS and German Credit. With `--triples` it also fits every set of three stages for the six
long pipelines (26, 42 and 93 fits per run for 5, 6 and 8 stages) and writes `long_tmd_triple_results.csv`.
The full run with triples took about 41 minutes on a two-core machine.

Steps 2b and 2c extend the planted-bias test of step 2: step 2b puts nine other stage types directly before or after the planted stage in four-stage pipelines (Appendix B, Table 12), and step 2c repeats the five-stage test with gradient boosting and a decision tree (Table 13).

Steps 5 to 7 read only the files in `results/` and take under a minute together. The regenerated tables use the
column names `r_stage`, `r_pair`, `r_triple` and `r_residual` for the shares of the decomposition.
`make_figures.py` needs only matplotlib, numpy, pandas and scipy. Figure pixels depend on the matplotlib version
and the installed fonts; the plotted values do not.

### Checking the stored results

    python scripts/verify.py                 # about 2 minutes: tables, figures, planted-bias experiment, PCA check
    python scripts/verify.py --extended      # adds the other-stage and other-classifier validation (about 20 minutes)
    python scripts/verify.py --mitigation    # adds the repair study (about 8 minutes)
    python scripts/verify.py --study         # adds the full study with triple terms (about 41 minutes)

Each check reruns a script into a temporary folder and compares its output with `results/`. A line "match"
means that every number agrees (tolerance 1e-9); "differs" lists the first difference. Nothing in `results/` is
overwritten.

Exact reproduction of the study needs `--jobs 2`: a single-process run changes one or two errors in some fits
that contain PCA, because the lbfgs solver of logistic regression stops at its iteration limit and its result
depends on the order of floating-point operations in the linear algebra library. The reported results were
checked in this way: a fresh run of the commands above gave the stored results again (46 output files of the
study, the planted-bias results, the repair-study results for both classifiers and the PCA check, with
differences of at most 1e-15 in the derived tables).
`results/tables/` holds the summary tables derived from the study output, `results/tex_tables/` the LaTeX tables
and `results/figures/` the figures of the paper.

## How an audit works

1. One seed gives one stratified train/test split.
2. The full pipeline P is fitted and predicts the test set.
3. For each stage, the ablated pipeline P* is fitted on the same split with the same classifier and seed.
   The stage is replaced by the identity, except an imputer (constant fill) and a one-hot encoder (ordinal
   encoding).
4. All diagnostics are computed from these stored predictions.
5. In the Total Misprediction Decomposition the classifier term is the residual, so the terms sum to the total
   by construction.

`S2 + S3 = M(P)` (Volatility Score) and the closure of the decomposition are identities. They check the code.
The planted-bias experiment checks the attributions.

## Defining a pipeline

    from fairaudit.pipeline import PipelineSpec
    spec = PipelineSpec("example", [("impute", {}), ("onehot", {}), ("standard", {}), ("selectk", {"k": 10})], "rf")

Stage names are the keys of `fairaudit.stages.STAGE_REGISTRY`. Stages that need complete numeric data
(selectk, svm_select, rfecv, pca, smote) raise an error if an imputer or encoder is missing. Use
`fairaudit.configs.with_prerequisites` to add them as a fixed, unaudited prefix.

## Planted-bias experiment

Files are in `results/synthetic/` (30 seeds, logistic regression, 4,000 rows, bias injected at one of five stages; the paper uses positions 1, 3 and 5).

* Strength 0: the estimated effect at the injected stage is 0 and all other stages are below 0.01 in absolute PF(SPD).
* Stage 1 or 3 of 5: the injected stage has the largest effect in 30 of 30 seeds at every strength from 0.1 to 1.0,
  and the effect grows with strength.
* Stage 5 (after PCA): the injected stage is found in 40 to 57% of seeds. Removing PCA changes which
  columns the injected shift acts on, so the PCA ablation carries an effect equal to the injected effect after PCA
  minus the injected effect at the first position (checked on every seed). Ablation measures a stage given the others.

## Limits

* Ablation attributes effects given the other stages. Pair terms are estimated, and third-order terms are available with `run_audit(..., triple_terms=True)` or `scripts/run_study.py --triples`; interactions of four or more stages and the classifier contribution stay in the residual. The number of fits per run is `1 + n + n(n-1)/2 + n(n-1)(n-2)/6` with triples.
* The replacements (constant fill, ordinal encoding) are design choices and can affect results.
* The pipelines in `configs.py` are examples.

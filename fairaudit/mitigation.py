"""Missing-value mitigation study for Adult (AC-3), with a component ablation.

Design
------
Every variant uses the same split, the same seed, the same classifier settings and the
same complete test set. Listwise deletion removes rows from the TRAINING data only.
Missing test values are filled by the final preparation step, which is the same for
every variant.

The three parts of the intervention are tested separately:

* A : group-aware imputation (group median or mode),
* J : jitter (draw the fill value from the group's observed values),
* W : inverse-prevalence weighting (IPW) by group and label.

Note: in the Adult data only three text columns have missing values
(workclass, occupation, native-country), so the group-aware imputation uses
subgroup modes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import metrics as M
from .pipeline import AuditPipeline, PipelineSpec

TAIL = [("onehot", {}), ("standard", {})]

VARIANTS = {
    "baseline_drop_rows": [("drop_rows", {})] + TAIL,
    "global_impute": [("impute", {})] + TAIL,
    "A_group_impute": [("group_impute", {"jitter": False})] + TAIL,
    "A+J": [("group_impute", {"jitter": True})] + TAIL,
    "W_only": [("drop_rows", {}), ("ipw", {})] + TAIL,
    "A+W": [("group_impute", {"jitter": False}), ("ipw", {})] + TAIL,
    "A+J+W": [("group_impute", {"jitter": True}), ("ipw", {})] + TAIL,
}


def run_mitigation_study(dataset, seeds, classifier: str = "hgb", test_size=None,
                         variants=None) -> pd.DataFrame:
    """One row per (seed, variant) with accuracy, F1 and group metrics.

    ``dataset`` should be ``load_adult(sensitive='age')`` so that the groups are
    the age groups of the paper (unprivileged: younger than 25).
    """
    variants = variants or VARIANTS
    rows = []
    for seed in seeds:
        Xtr, ytr, Xte, yte = dataset.split(seed, test_size)
        a = dataset.group(Xte)
        incomplete = Xte.isna().any(axis=1).values
        preds = {}
        for name, stages in variants.items():
            spec = PipelineSpec(name, stages, classifier)
            preds[name] = AuditPipeline(spec, dataset).fit(Xtr, ytr, seed).predict(Xte)
        base_err = int(np.sum(preds["baseline_drop_rows"] != yte)) if "baseline_drop_rows" in preds else None
        for name, pr in preds.items():
            err = int(np.sum(pr != yte))
            row = {"seed": seed, "variant": name, "classifier": classifier, "n_test": len(yte),
                   "n_incomplete_test_rows": int(incomplete.sum()),
                   "errors": err, "accuracy": 1 - err / len(yte), "f1": float(f1_score(yte, pr)),
                   "accuracy_incomplete_rows": float(np.mean(pr[incomplete] == yte[incomplete])),
                   "accuracy_complete_rows": float(np.mean(pr[~incomplete] == yte[~incomplete])),
                   "positive_rate_unprivileged": float(pr[a == 0].mean()),
                   "positive_rate_privileged": float(pr[a == 1].mean())}
            if base_err is not None:
                row["errors_change_vs_baseline"] = err - base_err
            row.update({f"group_{k}": v for k, v in M.standard_metrics(yte, pr, a).items()})
            rows.append(row)
    return pd.DataFrame(rows)

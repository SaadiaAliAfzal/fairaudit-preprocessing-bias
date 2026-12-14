"""Ready-made pipeline definitions: short pipelines and longer (5 to 8 stage) pipelines.

:func:`short_pipelines` builds one, two and three stage pipelines, and :func:`long_pipelines` adds
pipelines of five, six and eight stages from the same stage library.

These are example pipelines. To reproduce a specific study, replace the lists
below by your own definitions (one ``PipelineSpec`` per pipeline).

Prerequisites
-------------
Some stages need complete numeric data (SelectKBest, SVM selection, RFECV,
PCA, SMOTE). :func:`with_prerequisites` adds the missing imputation and
encoding steps in front as a fixed prefix. The prefix is identical in P and in
every ablated pipeline P*, and it is never audited.
"""

from __future__ import annotations

from .pipeline import PipelineSpec

IMPUTERS = {"impute", "knn_impute", "group_impute", "drop_rows"}
ENCODERS = {"onehot", "ordinal"}
NEEDS_COMPLETE_NUMERIC = {"selectk", "svm_select", "rfecv", "pca", "smote"}


def with_prerequisites(name: str, stages, classifier: str = "lr", classifier_kwargs=None) -> PipelineSpec:
    """Build a spec and add the imputation and encoding steps that later stages need."""
    stages = [(s, {}) if isinstance(s, str) else (s[0], dict(s[1])) for s in stages]
    keys = [k for k, _ in stages]
    prefix = []
    for i, k in enumerate(keys):
        if k not in NEEDS_COMPLETE_NUMERIC:
            continue
        before = set(keys[:i])
        if not before & IMPUTERS and ("impute", {}) not in prefix:
            prefix.append(("impute", {}))
        if not before & ENCODERS and ("onehot", {}) not in prefix:
            prefix.append(("onehot", {}))
    return PipelineSpec(name, stages, classifier, classifier_kwargs or {}, prefix)


# ---------------------------------------------------------------------------
# Short pipelines (one to three stages)
# ---------------------------------------------------------------------------
_SHORT = {
    1: [["impute"], ["drop_rows"], ["group_impute"], ["onehot"], ["standard"], ["minmax"], ["fe"],
        ["selectk"], ["pca"], ["smote"], ["undersample"], ["reweigh"], ["ipw"]],
    2: [["impute", "onehot"], ["onehot", "standard"], ["impute", "standard"], ["impute", "smote"],
        ["onehot", "selectk"], ["impute", "reweigh"], ["drop_rows", "onehot"], ["onehot", "pca"]],
    3: [["impute", "onehot", "standard"], ["impute", "onehot", "selectk"],
        ["clean", "impute", "onehot"], ["impute", "onehot", "smote"],
        ["group_impute", "onehot", "standard"], ["impute", "onehot", "reweigh"]],
}


def short_pipelines(classifier: str = "lr"):
    """One-, two- and three-stage pipelines."""
    out = []
    for n, lists in _SHORT.items():
        for keys in lists:
            out.append(with_prerequisites(f"short{n}_" + "-".join(keys), keys, classifier))
    return out


# ---------------------------------------------------------------------------
# Longer pipelines (five, six and eight stages)
# ---------------------------------------------------------------------------
_LONG = {
    "L5a": ["clean", "impute", "onehot", "standard", "selectk"],
    "L5b": ["impute", "onehot", "standard", "pca", "reweigh"],
    "L5c": ["clean", "impute", "onehot", "minmax", "smote"],
    "L6a": ["clean", "impute", "fe", "onehot", "standard", "selectk"],
    "L6b": ["clean", "impute", "onehot", "standard", "smote", "pca"],
    "L6c": ["clean", "group_impute", "onehot", "standard", "selectk", "reweigh"],
    "L8a": ["clean", "impute", "fe", "onehot", "standard", "smote", "selectk", "pca"],
    "L8b": ["clean", "impute", "fe", "onehot", "minmax", "svm_select", "undersample", "reweigh"],
}


def long_pipelines(classifier: str = "lr", names=None):
    """Pipelines with 5, 6 or 8 audited stages (name starts with L5, L6 or L8)."""
    return [with_prerequisites(n, keys, classifier) for n, keys in _LONG.items()
            if names is None or n in names]


def all_stage_keys():
    from .stages import STAGE_REGISTRY

    return sorted(STAGE_REGISTRY)

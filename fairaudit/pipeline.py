"""Pipelines that can be ablated stage by stage.

A pipeline is described by a :class:`PipelineSpec` (stage keys, their options
and the classifier). :class:`AuditPipeline` fits and predicts, and can replace
any set of stages by their compatible replacement (see ``stages.py``) while the
split, the seed and the classifier stay exactly the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from .stages import STAGE_REGISTRY, FinalPrep

# --------------------------------------------------------------------------
# Classifiers
# --------------------------------------------------------------------------
CLASSIFIERS_SUPPORTING_WEIGHTS = {"lr", "dt", "rf", "gb", "hgb", "svm", "bag", "nb", "xgb"}


def make_classifier(name: str, seed: int = 0, **kw):
    """Create a classifier by short name.

    lr  logistic regression        dt  decision tree        rf  random forest
    gb  gradient boosting          hgb histogram boosting   mlp neural network
    knn k nearest neighbours       svm RBF support vector   nb  Gaussian naive Bayes
    bag bagged trees               xgb XGBoost (if installed)
    """
    name = name.lower()
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000, random_state=seed, **kw)
    if name == "dt":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=seed, **kw)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=kw.pop("n_estimators", 200), random_state=seed,
                                      n_jobs=-1, **kw)
    if name == "gb":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(random_state=seed, **kw)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(random_state=seed, **kw)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(max_iter=300, random_state=seed, **kw)
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(**kw)
    if name == "svm":
        from sklearn.svm import SVC
        return SVC(random_state=seed, **kw)
    if name == "nb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB(**kw)
    if name == "bag":
        from sklearn.ensemble import BaggingClassifier
        return BaggingClassifier(random_state=seed, **kw)
    if name == "xgb":
        from xgboost import XGBClassifier  # optional dependency
        return XGBClassifier(random_state=seed, verbosity=0, **kw)
    raise ValueError(f"Unknown classifier '{name}'")


# --------------------------------------------------------------------------
# Specification
# --------------------------------------------------------------------------
@dataclass
class PipelineSpec:
    """Description of a pipeline.

    ``stages`` is a list of ``(key, options)`` pairs, where ``key`` is a name from
    ``STAGE_REGISTRY``. Stage names inside the pipeline are made unique:
    ``S1_impute``, ``S2_onehot``, and so on.
    """

    name: str
    stages: list = field(default_factory=list)
    classifier: str = "lr"
    classifier_kwargs: dict = field(default_factory=dict)
    # Prerequisite steps (for example an encoder that a later PCA needs). They run
    # first, are identical in P and in every P*, and are never audited.
    prefix: list = field(default_factory=list)

    def stage_names(self):
        return [f"S{i + 1}_{key}" for i, (key, _) in enumerate(self.stages)]

    def __len__(self):
        return len(self.stages)


class AuditPipeline:
    """A fitted pipeline that follows a :class:`PipelineSpec`."""

    def __init__(self, spec: PipelineSpec, dataset, replaced: Iterable[str] = ()):
        self.spec = spec
        self.dataset = dataset
        self.replaced = frozenset(replaced)
        unknown = self.replaced - set(spec.stage_names())
        if unknown:
            raise ValueError(f"Unknown stage names: {sorted(unknown)}")

    # ----------------------------------------------------------------
    def _build_stages(self):
        stages = []
        for i, (key, opts) in enumerate(self.spec.prefix):
            if key not in STAGE_REGISTRY:
                raise NotImplementedError(f"Stage '{key}' is not implemented.")
            stages.append((f"pre{i + 1}_{key}", STAGE_REGISTRY[key](**(opts or {}))))
        for name, (key, opts) in zip(self.spec.stage_names(), self.spec.stages):
            if key not in STAGE_REGISTRY:
                raise NotImplementedError(f"Stage '{key}' is not implemented.")
            st = STAGE_REGISTRY[key](**(opts or {}))
            if name in self.replaced:
                st = st.replacement()
            stages.append((name, st))
        return stages

    def _model_input(self, X: pd.DataFrame) -> pd.DataFrame:
        """Drop the sensitive column when it must not be a model feature."""
        if self.dataset.sensitive_is_feature:
            return X
        return X.drop(columns=[self.dataset.sensitive_col])

    # ----------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y, seed: int = 0):
        a = self.dataset.group(X)
        Xt, y = self._model_input(X).reset_index(drop=True), np.asarray(y).astype(int)
        w = None
        self.stages = self._build_stages()
        for _, st in self.stages:
            st.set_seed(seed)
            Xt, y, a, w = st.fit_transform(Xt, y, a, w)
        self.prep = FinalPrep().fit(Xt)
        Z = self.prep.transform(Xt)
        self.clf = make_classifier(self.spec.classifier, seed, **self.spec.classifier_kwargs)
        if w is not None:
            if self.spec.classifier.lower() not in CLASSIFIERS_SUPPORTING_WEIGHTS:
                raise ValueError(f"Classifier '{self.spec.classifier}' does not accept sample "
                                 "weights, so it cannot be used with reweighing or IPW stages.")
            self.clf.fit(Z, y, sample_weight=w)
        else:
            self.clf.fit(Z, y)
        self.n_train = len(y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        a = self.dataset.group(X)
        Xt = self._model_input(X)
        for _, st in self.stages:
            Xt = st.transform(Xt, a)
        return np.asarray(self.clf.predict(self.prep.transform(Xt))).astype(int)


def dummy_errors(y_train, y_test) -> int:
    """Errors of a classifier that always predicts the training majority class."""
    d = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    return int(np.sum(d.predict(np.zeros((len(y_test), 1))) != np.asarray(y_test)))

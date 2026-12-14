"""Preprocessing stages with an explicit replacement for ablation.

Every stage has the same interface:

* ``fit_transform(X, y, a, w)`` learns from the training data and returns the
  transformed training data ``(X, y, a, w)``. Resampling stages may change the
  number of rows. ``a`` is the group indicator (1 = privileged) and ``w`` the
  optional sample weights.
* ``transform(X, a)`` transforms new data. It never changes the rows.
* ``replacement()`` returns the stage that takes its place in the ablated
  pipeline P*. Most stages are replaced by the identity. Two stages cannot be,
  because later steps would break:

    - an imputer is replaced by a naive constant fill (numeric -1, categorical
      "missing"), so that the classifier still receives complete data;
    - a one-hot encoder is replaced by an ordinal encoder.

  This is the "compatible replacement" described in Section 3.1.

Stages that need numeric data without missing values raise a clear error
instead of guessing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import KNNImputer
from sklearn.neighbors import NearestNeighbors

MISSING_TOKEN = "missing"


def num_cols(X: pd.DataFrame):
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


def cat_cols(X: pd.DataFrame):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]


def require_numeric(X: pd.DataFrame, stage: str):
    """Raise a clear error if ``X`` has text columns or missing values."""
    if cat_cols(X):
        raise ValueError(f"Stage '{stage}' needs numeric data, but these columns are "
                         f"not numeric: {cat_cols(X)[:5]}. Add an encoder before it.")
    if X.isna().any().any():
        raise ValueError(f"Stage '{stage}' needs data without missing values. "
                         "Add an imputer before it.")


class Stage:
    """Base class. The base class itself is the identity stage."""

    key = "identity"

    def __init__(self):
        self.seed = 0

    def set_seed(self, seed: int):
        self.seed = int(seed)

    def fit_transform(self, X, y, a, w):
        self._fit(X, y, a)
        return self.transform(X, a), y, a, w

    def _fit(self, X, y, a):
        pass

    def transform(self, X, a):
        return X

    def replacement(self):
        return Stage()


# --------------------------------------------------------------------------
# Cleaning and imputation
# --------------------------------------------------------------------------
def _strip_text(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in cat_cols(X):
        X[c] = X[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    return X


class CleanStage(Stage):
    """Trim text values; remove duplicate rows from the training data only."""

    key = "clean"

    def fit_transform(self, X, y, a, w):
        X = _strip_text(X).reset_index(drop=True)
        keep = ~X.assign(_y=np.asarray(y)).duplicated().values
        w2 = None if w is None else w[keep]
        return X[keep].reset_index(drop=True), np.asarray(y)[keep], np.asarray(a)[keep], w2

    def transform(self, X, a):
        return _strip_text(X)


class NaiveFillStage(Stage):
    """Constant fill: numeric -1, categorical "missing". Used as the replacement
    of every imputer, so that the ablated pipeline can still run."""

    key = "naive_fill"

    def transform(self, X, a):
        X = X.copy()
        for c in num_cols(X):
            X[c] = X[c].fillna(-1.0)
        for c in cat_cols(X):
            X[c] = X[c].where(X[c].notna(), MISSING_TOKEN)
        return X


class ImputeStage(Stage):
    """Median (numeric) and mode (categorical) imputation, or KNN for numeric."""

    key = "impute"

    def __init__(self, strategy: str = "simple", n_neighbors: int = 5):
        super().__init__()
        if strategy not in ("simple", "knn"):
            raise ValueError("strategy must be 'simple' or 'knn'")
        self.strategy, self.n_neighbors = strategy, n_neighbors

    def _fit(self, X, y, a):
        nc, cc = num_cols(X), cat_cols(X)
        self.nc, self.cc = nc, cc
        self.median = X[nc].median() if nc else pd.Series(dtype=float)
        self.mode = {}
        for c in cc:
            m = X[c].mode(dropna=True)
            self.mode[c] = m.iloc[0] if len(m) else MISSING_TOKEN
        if self.strategy == "knn" and nc:
            self.knn = KNNImputer(n_neighbors=self.n_neighbors).fit(X[nc].values)

    def transform(self, X, a):
        X = X.copy()
        if self.nc:
            if self.strategy == "knn" and X[self.nc].isna().any().any():
                X[self.nc] = self.knn.transform(X[self.nc].values)
            X[self.nc] = X[self.nc].fillna(self.median)
        for c in self.cc:
            X[c] = X[c].where(X[c].notna(), self.mode[c])
        return X

    def replacement(self):
        return NaiveFillStage()


class DropIncompleteStage(Stage):
    """Listwise deletion of incomplete rows from the TRAINING data only.

    The test set is never shortened, so that every pipeline is evaluated on the
    same instances.
    Missing test values are filled by the final preparation step.
    """

    key = "drop_rows"

    def fit_transform(self, X, y, a, w):
        X = X.reset_index(drop=True)
        keep = ~X.isna().any(axis=1).values
        w2 = None if w is None else w[keep]
        return X[keep].reset_index(drop=True), np.asarray(y)[keep], np.asarray(a)[keep], w2


class GroupImputeStage(Stage):
    """Group-aware imputation (the mitigation studied in Section 5.3).

    ``jitter=False`` : fill with the group's median or mode.
    ``jitter=True``  : draw each fill value from the group's observed values
                       (hot-deck sampling), which preserves the variance and
                       the category frequencies inside the group.
    """

    key = "group_impute"

    def __init__(self, jitter: bool = False):
        super().__init__()
        self.jitter = bool(jitter)

    def _fit(self, X, y, a):
        a = np.asarray(a).astype(int)
        self.nc, self.cc = num_cols(X), cat_cols(X)
        self.pool, self.center = {}, {}
        for g in (0, 1):
            sub = X[a == g]
            for c in self.nc + self.cc:
                obs = sub[c].dropna()
                if len(obs) == 0:
                    obs = X[c].dropna()
                self.pool[(g, c)] = obs.values
                if c in self.nc:
                    self.center[(g, c)] = float(np.median(obs.values)) if len(obs) else -1.0
                else:
                    self.center[(g, c)] = (obs.mode().iloc[0] if len(obs) else MISSING_TOKEN)

    def transform(self, X, a):
        a = np.asarray(a).astype(int)
        X = X.copy()
        rng = np.random.default_rng(self.seed)
        for c in self.nc + self.cc:
            miss = X[c].isna().values
            if not miss.any():
                continue
            col = X[c].astype(object).values.copy()
            for g in (0, 1):
                idx = np.flatnonzero(miss & (a == g))
                if len(idx) == 0:
                    continue
                pool = self.pool[(g, c)]
                if self.jitter and len(pool) > 0:
                    col[idx] = rng.choice(pool, size=len(idx))
                else:
                    col[idx] = self.center[(g, c)]
            X[c] = pd.Series(col, index=X.index).infer_objects()
        return X

    def replacement(self):
        return NaiveFillStage()


# --------------------------------------------------------------------------
# Feature construction and encoding
# --------------------------------------------------------------------------
class FeatureEngineeringStage(Stage):
    """Add interaction and binned features.

    Adds the products of up to three non-binary numeric columns and, if there
    is an ``age`` column, an age band. Needs numeric columns without missing
    values for the columns it uses (place it after an imputer).
    """

    key = "fe"

    def _fit(self, X, y, a):
        cand = [c for c in num_cols(X) if X[c].nunique() > 2][:3]
        self.pairs = [(cand[i], cand[j]) for i in range(len(cand)) for j in range(i + 1, len(cand))]

    def transform(self, X, a):
        X = X.copy()
        for c1, c2 in self.pairs:
            X[f"{c1}_x_{c2}"] = X[c1] * X[c2]
        if "age" in X.columns and pd.api.types.is_numeric_dtype(X["age"]):
            X["age_band"] = np.digitize(X["age"].fillna(-1).values, [25, 35, 45, 55, 65]).astype(float)
        return X


class EncodeStage(Stage):
    """One-hot (``onehot``) or ordinal (``ordinal``) encoding of text columns."""

    key = "encode"

    def __init__(self, kind: str = "onehot"):
        super().__init__()
        if kind not in ("onehot", "ordinal"):
            raise ValueError("kind must be 'onehot' or 'ordinal'")
        self.kind = kind

    def _fit(self, X, y, a):
        self.cc = cat_cols(X)
        self.levels = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.cc}

    def transform(self, X, a):
        out = {}
        for c in X.columns:
            if c not in self.levels:
                out[c] = X[c].astype(float) if pd.api.types.is_numeric_dtype(X[c]) else X[c]
                continue
            s = X[c].astype(object).where(X[c].notna(), None).map(lambda v: None if v is None else str(v))
            if self.kind == "onehot":
                for lv in self.levels[c]:
                    out[f"{c}={lv}"] = (s == lv).astype(float)
            else:
                lookup = {lv: float(i) for i, lv in enumerate(self.levels[c])}
                out[c] = s.map(lambda v: lookup.get(v, -1.0) if v is not None else -1.0).astype(float)
        return pd.DataFrame(out, index=X.index)

    def replacement(self):
        return EncodeStage("ordinal") if self.kind == "onehot" else Stage()


# --------------------------------------------------------------------------
# Scaling, selection and dimensionality reduction
# --------------------------------------------------------------------------
class ScaleStage(Stage):
    """Standard (zero mean, unit variance) or min-max scaling of numeric columns."""

    key = "scale"

    def __init__(self, kind: str = "standard"):
        super().__init__()
        if kind not in ("standard", "minmax"):
            raise ValueError("kind must be 'standard' or 'minmax'")
        self.kind = kind

    def _fit(self, X, y, a):
        self.nc = num_cols(X)
        d = X[self.nc]
        if self.kind == "standard":
            self.shift = d.mean()
            self.scale = d.std(ddof=0).replace(0, 1.0)
        else:
            self.shift = d.min()
            self.scale = (d.max() - d.min()).replace(0, 1.0)

    def transform(self, X, a):
        X = X.copy()
        X[self.nc] = (X[self.nc] - self.shift) / self.scale
        return X


class SelectKBestStage(Stage):
    """Keep the k columns with the highest ANOVA F score against the label."""

    key = "selectk"

    def __init__(self, k: int = 10):
        super().__init__()
        self.k = int(k)

    def _fit(self, X, y, a):
        require_numeric(X, self.key)
        k = min(self.k, X.shape[1])
        sel = SelectKBest(f_classif, k=k).fit(X.values, y)
        self.cols = list(X.columns[sel.get_support()])

    def transform(self, X, a):
        require_numeric(X, self.key)
        return X[self.cols]


class SVMSelectStage(Stage):
    """Feature selection with an L1-penalised linear SVM."""

    key = "svm_select"

    def __init__(self, C: float = 0.05):
        super().__init__()
        self.C = C

    def _fit(self, X, y, a):
        from sklearn.feature_selection import SelectFromModel
        from sklearn.svm import LinearSVC

        require_numeric(X, self.key)
        svm = LinearSVC(C=self.C, penalty="l1", dual=False, max_iter=5000, random_state=self.seed)
        sel = SelectFromModel(svm).fit(X.values, y)
        cols = list(X.columns[sel.get_support()])
        self.cols = cols if cols else list(X.columns)

    def transform(self, X, a):
        require_numeric(X, self.key)
        return X[self.cols]


class RFECVStage(Stage):
    """Recursive feature elimination with cross-validation (logistic regression)."""

    key = "rfecv"

    def _fit(self, X, y, a):
        from sklearn.feature_selection import RFECV
        from sklearn.linear_model import LogisticRegression

        require_numeric(X, self.key)
        est = LogisticRegression(max_iter=500)
        sel = RFECV(est, step=max(1, X.shape[1] // 10), cv=3, min_features_to_select=1).fit(X.values, y)
        self.cols = list(X.columns[sel.get_support()])

    def transform(self, X, a):
        require_numeric(X, self.key)
        return X[self.cols]


class PCAStage(Stage):
    """Principal component analysis keeping the given share of variance."""

    key = "pca"

    def __init__(self, variance: float = 0.95):
        super().__init__()
        self.variance = variance

    def _fit(self, X, y, a):
        require_numeric(X, self.key)
        self.pca = PCA(n_components=self.variance, svd_solver="full", random_state=self.seed).fit(X.values)

    def transform(self, X, a):
        require_numeric(X, self.key)
        z = self.pca.transform(X.values)
        return pd.DataFrame(z, index=X.index, columns=[f"pc{i}" for i in range(z.shape[1])])


# --------------------------------------------------------------------------
# Resampling and reweighing (training data only)
# --------------------------------------------------------------------------
class SMOTEStage(Stage):
    """Synthetic minority oversampling to a 1:1 class ratio (training data only)."""

    key = "smote"

    def __init__(self, k: int = 5):
        super().__init__()
        self.k = k

    def fit_transform(self, X, y, a, w):
        require_numeric(X, self.key)
        X = X.reset_index(drop=True)
        y, a = np.asarray(y).astype(int), np.asarray(a).astype(int)
        n1, n0 = int(y.sum()), int((y == 0).sum())
        minority = 1 if n1 < n0 else 0
        need = abs(n0 - n1)
        idx_min = np.flatnonzero(y == minority)
        if need == 0 or len(idx_min) < 2:
            return X, y, a, w
        rng = np.random.default_rng(self.seed)
        k = min(self.k, len(idx_min) - 1)
        data = X.values[idx_min]
        nbr = NearestNeighbors(n_neighbors=k + 1).fit(data).kneighbors(data, return_distance=False)[:, 1:]
        base = rng.integers(0, len(idx_min), size=need)
        other = nbr[base, rng.integers(0, k, size=need)]
        lam = rng.random((need, 1))
        new = data[base] + lam * (data[other] - data[base])
        X_new = pd.DataFrame(new, columns=X.columns)
        w_new = None if w is None else np.concatenate([w, w[idx_min[base]]])
        return (pd.concat([X, X_new], ignore_index=True),
                np.concatenate([y, np.full(need, minority)]),
                np.concatenate([a, a[idx_min[base]]]), w_new)


class UndersampleStage(Stage):
    """Random undersampling of the majority class to a 1:1 ratio (training data only)."""

    key = "undersample"

    def fit_transform(self, X, y, a, w):
        X = X.reset_index(drop=True)
        y, a = np.asarray(y).astype(int), np.asarray(a).astype(int)
        n1, n0 = int(y.sum()), int((y == 0).sum())
        major = 1 if n1 > n0 else 0
        n_keep = min(n1, n0)
        rng = np.random.default_rng(self.seed)
        idx_major = rng.choice(np.flatnonzero(y == major), size=n_keep, replace=False)
        keep = np.sort(np.concatenate([np.flatnonzero(y != major), idx_major]))
        w2 = None if w is None else w[keep]
        return X.iloc[keep].reset_index(drop=True), y[keep], a[keep], w2


def _combine(w, new):
    return new if w is None else w * new


class ReweighStage(Stage):
    """Kamiran-Calders reweighing: w = P(group) P(label) / P(group, label)."""

    key = "reweigh"

    def fit_transform(self, X, y, a, w):
        y, a = np.asarray(y).astype(int), np.asarray(a).astype(int)
        n = len(y)
        new = np.ones(n)
        for g in (0, 1):
            for lab in (0, 1):
                cell = (a == g) & (y == lab)
                if cell.any():
                    new[cell] = ((a == g).mean() * (y == lab).mean()) / (cell.sum() / n)
        return X, y, a, _combine(w, new)


class InversePrevalenceStage(Stage):
    """Inverse-prevalence weighting (IPW): weight = 1 / P(group, label), mean 1.

    The weights are normalised so that their mean is 1.
    """

    key = "ipw"

    def fit_transform(self, X, y, a, w):
        y, a = np.asarray(y).astype(int), np.asarray(a).astype(int)
        n = len(y)
        new = np.ones(n)
        for g in (0, 1):
            for lab in (0, 1):
                cell = (a == g) & (y == lab)
                if cell.any():
                    new[cell] = n / cell.sum()
        new = new / new.mean()
        return X, y, a, _combine(w, new)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
STAGE_REGISTRY = {
    "clean": lambda **k: CleanStage(),
    "impute": lambda **k: ImputeStage("simple", **k),
    "knn_impute": lambda **k: ImputeStage("knn", **k),
    "drop_rows": lambda **k: DropIncompleteStage(),
    "group_impute": lambda **k: GroupImputeStage(**k),
    "fe": lambda **k: FeatureEngineeringStage(),
    "onehot": lambda **k: EncodeStage("onehot"),
    "ordinal": lambda **k: EncodeStage("ordinal"),
    "standard": lambda **k: ScaleStage("standard"),
    "minmax": lambda **k: ScaleStage("minmax"),
    "selectk": lambda **k: SelectKBestStage(**k),
    "svm_select": lambda **k: SVMSelectStage(**k),
    "rfecv": lambda **k: RFECVStage(),
    "pca": lambda **k: PCAStage(**k),
    "smote": lambda **k: SMOTEStage(**k),
    "undersample": lambda **k: UndersampleStage(),
    "reweigh": lambda **k: ReweighStage(),
    "ipw": lambda **k: InversePrevalenceStage(),
}


class FinalPrep:
    """Last step before the classifier. It is not an audited stage.

    It turns any remaining text columns into ordinal codes and fills any
    remaining missing values with -1, so that every pipeline (and every
    ablated pipeline) can be given to the classifier. It is identical in P and
    in every P*.
    """

    def fit(self, X):
        self.cc = cat_cols(X)
        self.levels = {c: sorted(X[c].dropna().astype(str).unique()) for c in self.cc}
        self.columns = list(X.columns)
        return self

    def transform(self, X):
        out = X.reindex(columns=self.columns).copy()
        for c in self.cc:
            lookup = {lv: float(i) for i, lv in enumerate(self.levels[c])}
            out[c] = out[c].map(lambda v: lookup.get(str(v), -1.0) if pd.notna(v) else -1.0).astype(float)
        return out.astype(float).fillna(-1.0).values

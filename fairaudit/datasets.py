"""Dataset loaders and group definitions.

Each loader returns a :class:`Dataset` with

* ``X``       : features (a DataFrame that still contains the sensitive column),
* ``y``       : labels, 1 = favourable outcome (the convention of Section 3.1),
* the rule that marks the privileged group,
* the rule that flips the sensitive attribute (used for counterfactuals),
* ``source``  : the file or URL, and ``sha256`` of the file bytes, so that the
  exact data version can be reported .

Tested on real data: Adult (training file), COMPAS, German Credit, Titanic.
Not tested (the file could not be downloaded here): Bank Marketing.
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CACHE_DIR = os.environ.get("FAIRAUDIT_DATA", os.path.join(os.path.dirname(__file__), "..", "data_cache"))

URLS = {
    "adult": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv",
    "bank": "https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv",
    "compas": "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
    "titanic": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
    "german": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv",
}


def read_bytes(name: str, path: Optional[str] = None) -> tuple[bytes, str]:
    """Read a data file from ``path`` or from the cache, downloading if needed."""
    if path is None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        path = os.path.join(CACHE_DIR, os.path.basename(URLS[name]))
        if not os.path.exists(path):
            with urllib.request.urlopen(URLS[name], timeout=60) as r:
                data = r.read()
            with open(path, "wb") as f:
                f.write(data)
    with open(path, "rb") as f:
        return f.read(), path


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    sensitive_col: str
    is_privileged: Callable[[pd.Series], np.ndarray]
    flip_values: Callable[[pd.Series], pd.Series]
    test_size: float = 0.2
    sensitive_is_feature: bool = True
    fairness_use: bool = True
    source: str = ""
    sha256: str = ""
    notes: str = ""
    meta: dict = field(default_factory=dict)

    def group(self, X: pd.DataFrame) -> np.ndarray:
        """1 = privileged, 0 = unprivileged."""
        return np.asarray(self.is_privileged(X[self.sensitive_col])).astype(int)

    def flip(self, X: pd.DataFrame) -> pd.DataFrame:
        """Counterfactual copy of X with the sensitive attribute flipped."""
        X2 = X.copy()
        X2[self.sensitive_col] = self.flip_values(X[self.sensitive_col])
        return X2

    def split(self, seed: int, test_size: Optional[float] = None):
        """Stratified split on label and group, so both groups appear in the test set."""
        ts = self.test_size if test_size is None else test_size
        strata = self.y * 2 + self.group(self.X)
        idx = np.arange(len(self.y))
        tr, te = train_test_split(idx, test_size=ts, random_state=seed, stratify=strata)
        return (self.X.iloc[tr].reset_index(drop=True), self.y[tr],
                self.X.iloc[te].reset_index(drop=True), self.y[te])

    def subsample(self, n: int, seed: int = 0) -> "Dataset":
        """Stratified subsample, for quick tests."""
        if n >= len(self.y):
            return self
        strata = self.y * 2 + self.group(self.X)
        idx, _ = train_test_split(np.arange(len(self.y)), train_size=n, random_state=seed, stratify=strata)
        idx = np.sort(idx)
        d = Dataset(**{**self.__dict__})
        d.X = self.X.iloc[idx].reset_index(drop=True)
        d.y = self.y[idx]
        return d


def _flip_binary(priv_value, unpriv_value):
    """Flip rule: privileged value <-> a representative unprivileged value."""
    def f(s: pd.Series) -> pd.Series:
        return s.map(lambda v: unpriv_value if v == priv_value else priv_value)
    return f


# --------------------------------------------------------------------------
# Adult
# --------------------------------------------------------------------------
ADULT_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
                 "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
                 "hours-per-week", "native-country", "income"]


def load_adult(sensitive: str = "race", train_path: Optional[str] = None,
               test_path: Optional[str] = None) -> Dataset:
    """Adult census income. If ``test_path`` is given, the official test file is
    appended; the audit then re-splits the combined 48,842 rows, as the paper does.

    ``sensitive`` is ``race`` (privileged: White), ``sex`` (privileged: Male) or
    ``age`` (privileged: age >= 25). For ``age`` the numeric column is kept as a feature.
    """
    raw, path = read_bytes("adult", train_path)
    frames = [pd.read_csv(io.BytesIO(raw), header=None, names=ADULT_COLUMNS,
                          skipinitialspace=True, na_values="?")]
    digest = hashlib.sha256(raw).hexdigest()
    if test_path:
        with open(test_path, "rb") as f:
            tb = f.read()
        digest += "+" + hashlib.sha256(tb).hexdigest()
        # The official test file has a comment line first and a "." after the label.
        frames.append(pd.read_csv(io.BytesIO(tb), header=None, names=ADULT_COLUMNS,
                                  skipinitialspace=True, na_values="?", skiprows=1))
    df = pd.concat(frames, ignore_index=True)
    df["income"] = df["income"].astype(str).str.strip().str.rstrip(".")
    df = df[df["income"].isin(["<=50K", ">50K"])].reset_index(drop=True)
    y = (df["income"] == ">50K").astype(int).values
    X = df.drop(columns=["income"])

    if sensitive == "race":
        priv = lambda s: (s == "White").values
        flip = _flip_binary("White", "Black")
    elif sensitive == "sex":
        priv = lambda s: (s == "Male").values
        flip = _flip_binary("Male", "Female")
    elif sensitive == "age":
        priv = lambda s: (s >= 25).values
        flip = lambda s: s.map(lambda v: 22 if v >= 25 else 40)
    else:
        raise ValueError("sensitive must be 'race', 'sex' or 'age'")
    return Dataset("adult", X, y, sensitive, priv, flip, test_size=0.2, source=path, sha256=digest,
                   notes=f"Adult, {len(df)} rows; privileged group defined by {sensitive}.")


# --------------------------------------------------------------------------
# COMPAS
# --------------------------------------------------------------------------
def load_compas(path: Optional[str] = None) -> Dataset:
    """ProPublica COMPAS two-year recidivism file with ProPublica's standard filters.

    The label is 1 for "no recidivism within two years" (the favourable outcome).
    Privileged group: race == Caucasian.
    """
    raw, p = read_bytes("compas", path)
    df = pd.read_csv(io.BytesIO(raw))
    n_raw = len(df)
    df = df[(df["days_b_screening_arrest"] <= 30) & (df["days_b_screening_arrest"] >= -30)
            & (df["is_recid"] != -1) & (df["c_charge_degree"] != "O")
            & (df["score_text"] != "N/A")].reset_index(drop=True)
    y = (1 - df["two_year_recid"]).astype(int).values
    cols = ["sex", "age", "age_cat", "race", "juv_fel_count", "juv_misd_count",
            "juv_other_count", "priors_count", "c_charge_degree"]
    X = df[cols].copy()
    return Dataset("compas", X, y, "race", lambda s: (s == "Caucasian").values,
                   _flip_binary("Caucasian", "African-American"), test_size=0.3,
                   source=p, sha256=hashlib.sha256(raw).hexdigest(),
                   notes=f"COMPAS two-year file: {n_raw} raw rows, {len(df)} after ProPublica filters.",
                   meta={"n_raw": n_raw, "n_filtered": len(df)})


# --------------------------------------------------------------------------
# German Credit
# --------------------------------------------------------------------------
GERMAN_COLUMNS = ["checking", "duration", "credit_history", "purpose", "credit_amount", "savings",
                  "employment", "installment_rate", "personal_status", "other_debtors",
                  "residence_since", "property", "age", "other_installment", "housing",
                  "existing_credits", "job", "dependents", "telephone", "foreign_worker", "credit"]


def load_german(path: Optional[str] = None, sensitive: str = "sex") -> Dataset:
    """German Credit (UCI, coded with A-values). Label: credit == 1 (good) is favourable.

    ``sensitive='sex'`` is derived from ``personal_status`` (A92, A95 are female);
    privileged: male. ``sensitive='age'``: privileged is age >= 25.
    """
    raw, p = read_bytes("german", path)
    df = pd.read_csv(io.BytesIO(raw), header=None, names=GERMAN_COLUMNS)
    y = (df["credit"] == 1).astype(int).values
    X = df.drop(columns=["credit"])
    if sensitive == "sex":
        X["sex"] = X["personal_status"].map(lambda v: "female" if v in ("A92", "A95") else "male")
        X = X.drop(columns=["personal_status"])
        priv, flip, col = (lambda s: (s == "male").values), _flip_binary("male", "female"), "sex"
    elif sensitive == "age":
        priv, col = (lambda s: (s >= 25).values), "age"
        flip = lambda s: s.map(lambda v: 22 if v >= 25 else 40)
    else:
        raise ValueError("sensitive must be 'sex' or 'age'")
    return Dataset("german", X, y, col, priv, flip, test_size=0.3, source=p,
                   sha256=hashlib.sha256(raw).hexdigest(),
                   notes=f"German Credit, {len(df)} rows; privileged group defined by {sensitive}.")


# --------------------------------------------------------------------------
# Titanic (behaviour check only)
# --------------------------------------------------------------------------
def load_titanic(path: Optional[str] = None) -> Dataset:
    """Titanic (Kaggle training schema). Label: Survived == 1. Privileged: female.

    ``fairness_use`` is False: Titanic is used only to check how the framework
    behaves, and it must be excluded from every fairness conclusion
    .
    """
    raw, p = read_bytes("titanic", path)
    df = pd.read_csv(io.BytesIO(raw))
    y = df["Survived"].astype(int).values
    X = df.drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"])
    return Dataset("titanic", X, y, "Sex", lambda s: (s == "female").values,
                   _flip_binary("female", "male"), test_size=0.3, fairness_use=False,
                   source=p, sha256=hashlib.sha256(raw).hexdigest(),
                   notes="Titanic: behaviour check only, not used for fairness conclusions.")


# --------------------------------------------------------------------------
# Bank Marketing
# --------------------------------------------------------------------------
def load_bank(path: Optional[str] = None, sensitive: str = "age") -> Dataset:
    """Bank Marketing (UCI ``bank-additional-full.csv``, separator ';').

    The ``duration`` column is dropped: it is only known after the call and
    leaks the label. Privileged group: age >= 25. Label: y == 'yes'.
    """
    raw, path = read_bytes("bank", path)
    df = pd.read_csv(io.BytesIO(raw), sep=";")
    y = (df["y"] == "yes").astype(int).values
    X = df.drop(columns=["y", "duration"])
    if sensitive != "age":
        raise ValueError("only sensitive='age' is implemented for Bank Marketing")
    return Dataset("bank", X, y, "age", lambda s: (s >= 25).values,
                   lambda s: s.map(lambda v: 22 if v >= 25 else 40), test_size=0.2,
                   source=path, sha256=hashlib.sha256(raw).hexdigest(),
                   notes="Bank Marketing; 'duration' removed (label leakage). ")


LOADERS = {"adult": load_adult, "compas": load_compas, "german": load_german,
           "titanic": load_titanic, "bank": load_bank}

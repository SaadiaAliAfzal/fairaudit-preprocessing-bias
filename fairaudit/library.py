"""Pipeline library of the study: 51 short pipelines on five datasets and 6 long pipelines.

Stage abbreviations used in the paper tables
    LE  label (ordinal) encoding     OHE one-hot encoding         SS   standard scaling
    MMS min-max scaling              PCA principal components     SKB  SelectKBest
    RFECV recursive elimination      SVMS SVM-based selection     MV   imputation
    KNNI KNN imputation              DROP listwise deletion       RW   reweighing
    SMOTE oversampling               USAMP undersampling          FE   custom feature engineering
    CLEAN custom cleaning

Two choices differ from a literal reading of the original pipeline list:
* "Stratification" is not a stage here, because every split in this study is stratified on label and group.
* Linear mixed-model residualisation (CR-8, BB-2) is not part of the library, because it has no
  identity replacement that leaves the rest of the pipeline unchanged.
"""

from __future__ import annotations

from .configs import with_prerequisites

KEY = {"LE": "ordinal", "OHE": "onehot", "SS": "standard", "MMS": "minmax", "PCA": "pca", "SKB": "selectk",
       "RFECV": "rfecv", "SVMS": "svm_select", "MV": "impute", "KNNI": "knn_impute", "DROP": "drop_rows",
       "RW": "reweigh", "SMOTE": "smote", "USAMP": "undersample", "FE": "fe", "CLEAN": "clean"}

# name: (stages, classifier)
ADULT = {
    "AC-1": (["LE", "SS"], "rf"), "AC-2": (["OHE", "MMS"], "svm"), "AC-3": (["DROP"], "gb"),
    "AC-4": (["PCA", "SS"], "knn"), "AC-5": (["LE"], "hgb"), "AC-6": (["SS"], "dt"),
    "AC-7": (["MV"], "dt"), "AC-8": (["FE"], "dt"), "AC-9": (["SS", "FE"], "dt"),
    "AC-10": (["PCA", "SS", "FE"], "dt"),
}
TITANIC = {
    "TT-1": (["MV", "FE", "OHE"], "hgb"), "TT-2": (["MV", "FE"], "rf"), "TT-3": (["FE", "MV"], "bag"),
    "TT-4": (["FE", "MV", "RFECV"], "lr"), "TT-5": (["FE"], "gb"), "TT-6": (["FE"], "hgb"),
    "TT-7": (["SS", "LE", "FE"], "rf"), "TT-8": (["FE"], "rf"), "TT-9": (["RW"], "svm"),
    "TT-10": (["SMOTE"], "dt"), "TT-11": (["USAMP"], "rf"),
}
GERMAN = {
    "GC-1": (["PCA", "SKB"], "rf"), "GC-2": (["SMOTE", "SS"], "hgb"), "GC-3": (["PCA"], "hgb"),
    "GC-4": (["LE", "SS"], "hgb"), "GC-5": (["SS"], "mlp"), "GC-6": (["PCA", "SS", "LE"], "rf"),
    "GC-7": (["PCA", "SKB"], "lr"), "GC-8": (["SVMS", "SMOTE"], "dt"), "GC-9": (["SMOTE"], "dt"),
    "GC-10": (["USAMP"], "dt"),
}
BANK = {
    "BB-1": (["LE"], "hgb"), "BB-2": (["LE", "SS"], "lr"), "BB-3": (["SS"], "dt"), "BB-4": (["RW"], "rf"),
    "BB-5": (["FE"], "mlp"), "BB-6": (["PCA"], "gb"), "BB-7": (["SMOTE"], "lr"), "BB-8": (["USAMP"], "dt"),
    "BB-9": (["SKB", "SS"], "dt"), "BB-10": (["SKB", "SS"], "lr"),
}
COMPAS = {
    "CR-1": (["RW"], "lr"), "CR-2": (["SS"], "dt"), "CR-3": (["FE"], "mlp"), "CR-4": (["PCA"], "rf"),
    "CR-5": (["SMOTE"], "gb"), "CR-6": (["USAMP"], "knn"), "CR-7": (["LE", "SS", "FE"], "svm"),
    "CR-8": (["SS"], "nb"), "CR-9": (["LE", "FE"], "dt"), "CR-10": (["SS", "FE"], "lr"),
}
LIBRARY = {"adult": ADULT, "titanic": TITANIC, "german": GERMAN, "bank": BANK, "compas": COMPAS}


def short_library(dataset_name: str):
    """The short pipelines of one dataset as ``PipelineSpec`` objects."""
    return [with_prerequisites(name, [KEY[a] for a in stages], clf)
            for name, (stages, clf) in LIBRARY[dataset_name].items()]


def abbreviations(name: str, dataset_name: str):
    return LIBRARY[dataset_name][name][0]

# Sample weights (reweighing) need a classifier that accepts them. scikit-learn's MLP does not,
# so TT-9 uses an SVM instead of a neural network.

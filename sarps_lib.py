"""Shared library for SARPS: data loading, preprocessing, feature selection, pipelines.

Imported by both the experiment script (train.py) and the Streamlit app so that the
deployed model uses exactly the preprocessing used during training.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PASS_MARK = 10  # G3 < 10 on the 0-20 Portuguese grading scale -> "At Risk"
TARGET = "at_risk"

BINARY_CATS = {
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["R", "U"],
    "famsize": ["GT3", "LE3"], "Pstatus": ["A", "T"],
    "schoolsup": ["no", "yes"], "famsup": ["no", "yes"], "paid": ["no", "yes"],
    "activities": ["no", "yes"], "nursery": ["no", "yes"], "higher": ["no", "yes"],
    "internet": ["no", "yes"], "romantic": ["no", "yes"],
}
NOMINAL_CATS = {
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
}
NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
           "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2"]
CAT_COLS = list(BINARY_CATS) + list(NOMINAL_CATS)
ALL_FEATURES = CAT_COLS + NUMERIC

LABELS = {
    "school": "School", "sex": "Sex", "age": "Age", "address": "Home address type",
    "famsize": "Family size", "Pstatus": "Parents' cohabitation", "Medu": "Mother's education",
    "Fedu": "Father's education", "Mjob": "Mother's job", "Fjob": "Father's job",
    "reason": "Reason for choosing school", "guardian": "Guardian",
    "traveltime": "Travel time to school", "studytime": "Weekly study time",
    "failures": "Past class failures", "schoolsup": "Extra school support",
    "famsup": "Family educational support", "paid": "Extra paid classes",
    "activities": "Extra-curricular activities", "nursery": "Attended nursery",
    "higher": "Wants higher education", "internet": "Home internet access",
    "romantic": "Romantic relationship", "famrel": "Family relationship quality",
    "freetime": "Free time after school", "goout": "Going out with friends",
    "Dalc": "Workday alcohol use", "Walc": "Weekend alcohol use", "health": "Health status",
    "absences": "School absences", "G1": "First-period grade (G1)", "G2": "Second-period grade (G2)",
}


def load_data(path):
    """Load a UCI student-performance CSV and derive the binary target."""
    df = pd.read_csv(path, sep=";")
    df[TARGET] = (df["G3"] < PASS_MARK).astype(int)
    return df


def make_preprocessor(features):
    cats = [c for c in features if c in CAT_COLS]
    nums = [c for c in features if c in NUMERIC]
    cat_spec = [BINARY_CATS.get(c) or NOMINAL_CATS[c] for c in cats]
    enc = OneHotEncoder(categories=cat_spec, drop="if_binary", handle_unknown="ignore",
                        sparse_output=False)
    return ColumnTransformer([("cat", enc, cats), ("num", "passthrough", nums)],
                             verbose_feature_names_out=False)


class TopKImportanceSelector(BaseEstimator, TransformerMixin):
    """Embedded feature selection: keep the k features with the highest Random Forest
    (mean-decrease-impurity) importance, estimated on the data passed to fit() only.
    k=None keeps all features. Because it is a pipeline step, it is re-fitted inside every
    cross-validation training fold, so no information from validation/test data is used."""

    def __init__(self, k=None, n_estimators=200, random_state=42):
        self.k = k
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        n = X.shape[1]
        if self.k is None or self.k >= n:
            self.support_ = np.ones(n, dtype=bool)
            self.importances_ = None
            return self
        rf = RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state,
                                    n_jobs=1).fit(X, y)
        order = np.argsort(-rf.feature_importances_, kind="stable")[: self.k]
        self.support_ = np.zeros(n, dtype=bool)
        self.support_[order] = True
        self.importances_ = rf.feature_importances_
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]

    def get_support(self):
        return self.support_


def build_pipeline(features, k=None, **rf_params):
    rf_defaults = dict(random_state=42, n_jobs=1)
    rf_defaults.update(rf_params)
    return Pipeline([
        ("pre", make_preprocessor(features)),
        ("fs", TopKImportanceSelector(k=k)),
        ("rf", RandomForestClassifier(**rf_defaults)),
    ])


def selected_encoded_features(pipe):
    names = np.asarray(pipe.named_steps["pre"].get_feature_names_out())
    return list(names[pipe.named_steps["fs"].get_support()])


def encoded_to_original(name):
    """Map an encoded column name (e.g. 'Mjob_teacher') back to its original attribute."""
    if name in ALL_FEATURES:
        return name
    for c in NOMINAL_CATS:
        if name.startswith(c + "_"):
            return c
    for c in BINARY_CATS:  # drop='if_binary' gives e.g. 'sex_M'
        if name.startswith(c + "_"):
            return c
    return name

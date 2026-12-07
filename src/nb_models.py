"""Naive Bayes model builders shared by Q2 and Q5 (no side effects on import)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from common import ADULT_CAT, ADULT_NUM, preprocessor


class ShiftUp(BaseEstimator, TransformerMixin):
    """Ordinal codes with unknown=-1 -> shift to >=0 so that CategoricalNB
    sees unknown categories as an (unseen, smoothed) category 0."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X) + 1


def catnb_pre(n_bins):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                                   strategy="quantile",
                                                   quantile_method="averaged_inverted_cdf"))]),
         ADULT_NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                 unknown_value=-1))]), ADULT_CAT),
    ])


def make_nb(params):
    if params["repr"] == "gaussian (scaled + one-hot)":
        return Pipeline([("pre", preprocessor()), ("clf", GaussianNB(var_smoothing=params["smoothing"]))])
    return Pipeline([("pre", catnb_pre(int(params["n_bins"]))), ("shift", ShiftUp()),
                     ("clf", CategoricalNB(alpha=params["smoothing"]))])

"""Shared utilities for the CENG 463 take-home midterm.

Everything that defines the experimental protocol lives here so that every
question uses exactly the same data, split, seed and preprocessing.
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
FIG = RES / "figures"
TAB = RES / "tables"
for p in (RES, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

ADULT_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
HOUSING_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"

ADULT_COLS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
# Predictors kept after the audit (see Q1): fnlwgt is a census sampling weight,
# not an attribute of the person; education is a 1:1 duplicate of education_num.
ADULT_NUM = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
ADULT_CAT = ["workclass", "marital_status", "occupation", "relationship", "race",
             "sex", "native_country"]
TARGET = "income"
CLASS_NAMES = ["<=50K", ">50K"]


def _ensure(path: Path, url: str) -> Path:
    if not path.exists():
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_adult_raw() -> pd.DataFrame:
    """Raw UCI Adult (train+test merged, 48,842 rows); '?' marks missing."""
    p = _ensure(DATA / "adult.csv", ADULT_URL)
    return pd.read_csv(p, header=None, names=ADULT_COLS, na_values="?",
                       skipinitialspace=True)


def load_adult() -> tuple[pd.DataFrame, pd.Series]:
    """Cleaned Adult: exact duplicate rows removed, label encoded 0/1."""
    df = load_adult_raw().drop_duplicates().reset_index(drop=True)
    y = (df[TARGET] == ">50K").astype(int)
    X = df[ADULT_NUM + ADULT_CAT]
    return X, y


def split_adult(stratify: bool = True):
    """Fixed 60/20/20 train/validation/test split (seed 42)."""
    X, y = load_adult()
    strat = y if stratify else None
    X_tmp, X_te, y_tmp, y_te = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=strat)
    strat2 = y_tmp if stratify else None
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=strat2)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def preprocessor(scale: bool = True, onehot: bool = True) -> ColumnTransformer:
    """Leakage-safe preprocessing; it is always fitted inside a Pipeline.

    numeric : median imputation (+ standardisation for distance/linear models)
    categorical : most-frequent imputation + one-hot with handle_unknown='ignore'
                  (or ordinal codes with an 'unknown' value for tree models)
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    if onehot:
        cat_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20,
                                sparse_output=False)
    else:
        cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value",
                                 unknown_value=-1)
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                 ("encode", cat_enc)]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), ADULT_NUM),
        ("cat", Pipeline(cat_steps), ADULT_CAT),
    ], verbose_feature_names_out=False)


# --------------------------------------------------------------------- output
def save_table(df: pd.DataFrame, name: str, index: bool = False,
               float_fmt: str = "%.4f", caption: str | None = None) -> None:
    """CSV (full precision) + LaTeX tabular body (booktabs, no float wrapper).

    The report wraps each tabular in its own table environment, so long
    tables can be resized; the suggested caption is collected in
    results/tables/_captions.json.
    """
    df.to_csv(TAB / f"{name}.csv", index=index)
    out = df.copy()
    out.columns = [str(c).replace("_", " ") for c in out.columns]
    tex = out.to_latex(index=index, float_format=float_fmt.__mod__, escape=True, na_rep="--")
    (TAB / f"{name}.tex").write_text(tex)
    cap_file = TAB / "_captions.json"
    caps = json.loads(cap_file.read_text()) if cap_file.exists() else {}
    caps[name] = caption or ""
    cap_file.write_text(json.dumps(caps, indent=2, sort_keys=True))


def save_json(obj, name: str) -> None:
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))


def load_json(name: str):
    return json.loads((RES / f"{name}.json").read_text())


def savefig(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


def environment() -> dict:
    import matplotlib, scipy, sklearn
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__, "seed": SEED,
    }

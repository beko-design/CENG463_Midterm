"""Frozen classification candidates for Q5 (hyper-parameters from Q2 and Q4)."""
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import SEED, load_json, preprocessor
from nb_models import make_nb


def build_candidates():
    p2, p4 = load_json("q2_best_params"), load_json("q4_best_params")
    tree_pre = lambda: preprocessor(scale=False, onehot=False)

    CANDIDATES = {
        "LogReg": Pipeline([("pre", preprocessor()), ("clf", LogisticRegression(
            C=p2["LogReg"]["C"], class_weight=p2["LogReg"]["class_weight"], max_iter=3000, random_state=SEED))]),
        "NaiveBayes": make_nb(p2["NB"]),
        "kNN": Pipeline([("pre", preprocessor()), ("clf", KNeighborsClassifier(
            n_neighbors=p2["kNN"]["k"], weights=p2["kNN"]["weights"], n_jobs=-1))]),
        "DecisionTree": Pipeline([("pre", tree_pre()), ("clf", DecisionTreeClassifier(random_state=SEED, **p4["DecisionTree"]))]),
        "RandomForest": Pipeline([("pre", tree_pre()), ("clf", RandomForestClassifier(n_jobs=-1, random_state=SEED, **p4["RandomForest"]))]),
        "AdaBoost": Pipeline([("pre", tree_pre()), ("clf", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED, **p4["AdaBoost"]))]),
        "GradientBoosting": Pipeline([("pre", tree_pre()), ("clf", GradientBoostingClassifier(
            max_depth=3, random_state=SEED, **p4["GradientBoosting"]))]),
    }
    return CANDIDATES, p2, p4

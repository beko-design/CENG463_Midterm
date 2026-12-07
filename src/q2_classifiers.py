"""Question 2 - Logistic Regression, Naive Bayes, k-NN, dummy baseline.

Hyper-parameters are chosen on the fixed validation split (Macro-F1).
The test split is not loaded in this script.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from nb_models import make_nb
from common import (CLASS_NAMES, SEED, Timer, preprocessor, save_json, save_table, savefig,
                    split_adult)

X_tr, X_va, _X_te, y_tr, y_va, _y_te = split_adult()
del _X_te, _y_te  # test split is locked until Q5(e)


def make(model, params):
    if model == "Dummy":
        return Pipeline([("pre", preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))])
    if model == "LogReg":
        return Pipeline([("pre", preprocessor()),
                         ("clf", LogisticRegression(C=params["C"], class_weight=params["class_weight"],
                                                    max_iter=3000, random_state=SEED))])
    if model == "kNN":
        return Pipeline([("pre", preprocessor()),
                         ("clf", KNeighborsClassifier(n_neighbors=params["k"], weights=params["weights"],
                                                      n_jobs=-1))])
    if model == "NB":
        return make_nb(params)
    raise ValueError(model)


GRIDS = {
    "Dummy": [{"strategy": "most_frequent"}],
    "LogReg": [{"C": C, "class_weight": cw} for C in [0.001, 0.01, 0.1, 1, 10, 100]
               for cw in [None, "balanced"]],
    "NB": ([{"repr": "gaussian (scaled + one-hot)", "smoothing": s, "n_bins": None}
            for s in [1e-9, 1e-6, 1e-3, 1e-1]] +
           [{"repr": "categorical (quantile bins + codes)", "smoothing": a, "n_bins": b}
            for a in [0.01, 0.1, 1, 10] for b in [5, 10, 20]]),
    "kNN": [{"k": k, "weights": w} for k in [5, 15, 31, 51, 101] for w in ["uniform", "distance"]],
}


def scores(pipe, X, y):
    p = pipe.predict_proba(X)[:, 1]
    yhat = (p >= 0.5).astype(int)
    return p, yhat, {"accuracy": accuracy_score(y, yhat),
                     "macro_f1": f1_score(y, yhat, average="macro"),
                     "roc_auc": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
                     "pr_auc": average_precision_score(y, p)}


# ---------------------------------------------------------- (a)(b) tuning
rows, best = [], {}
for model, grid in GRIDS.items():
    for params in grid:
        pipe = make(model, params)
        with Timer() as t:
            pipe.fit(X_tr, y_tr)
        _, _, s_va = scores(pipe, X_va, y_va)
        tr_f1 = f1_score(y_tr, pipe.predict(X_tr), average="macro") if model != "kNN" else np.nan
        row = {"model": model, **{k: v for k, v in params.items()}, "train_macro_f1": tr_f1,
               **{f"val_{k}": v for k, v in s_va.items()}, "fit_s": t.s}
        rows.append(row)
        if model not in best or s_va["macro_f1"] > best[model][1]:
            best[model] = (params, s_va["macro_f1"])
    print(model, best[model])
tune = pd.DataFrame(rows)
for model in GRIDS:
    sub = tune[tune.model == model].dropna(axis=1, how="all")
    save_table(sub, f"q2_grid_{model}", float_fmt="%.4g", caption=f"Validation grid for {model} (selection metric: Macro-F1).")
save_json({m: v[0] for m, v in best.items()}, "q2_best_params")

# sensitivity plots
fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
lr = tune[tune.model == "LogReg"]
for cw, g in lr.groupby(lr.class_weight.fillna("None")):
    ax[0].semilogx(g.C, g.val_macro_f1, "o-", label=f"class_weight={cw}")
ax[0].set_xlabel("C (inverse regularisation)"); ax[0].set_ylabel("validation Macro-F1"); ax[0].legend(); ax[0].set_title("Logistic Regression")
nb = tune[(tune.model == "NB") & (tune["repr"].str.startswith("categorical"))]
for b, g in nb.groupby("n_bins"):
    ax[1].semilogx(g.smoothing, g.val_macro_f1, "o-", label=f"CategoricalNB, {int(b)} bins")
gn = tune[(tune.model == "NB") & (tune["repr"].str.startswith("gaussian"))]
ax[1].semilogx(gn.smoothing, gn.val_macro_f1, "s--", label="GaussianNB (var_smoothing)")
ax[1].set_xlabel("smoothing (alpha / var_smoothing)"); ax[1].legend(fontsize=7); ax[1].set_title("Naive Bayes")
kn = tune[tune.model == "kNN"]
for w, g in kn.groupby("weights"):
    ax[2].plot(g.k, g.val_macro_f1, "o-", label=f"weights={w}")
ax[2].set_xlabel("k"); ax[2].legend(); ax[2].set_title("k-NN")
savefig(fig, "q2_sensitivity")

# ------------------------------------------------------- (c) full metrics
final = {m: make(m, best[m][0]).fit(X_tr, y_tr) for m in GRIDS}
mrows, probs = [], {}
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, (m, pipe) in zip(axes, final.items()):
    p, yhat, s = scores(pipe, X_va, y_va)
    probs[m] = p
    P, R, F, S = precision_recall_fscore_support(y_va, yhat, zero_division=0)
    mrows.append({"model": m, **s,
                  **{f"P[{c}]": P[i] for i, c in enumerate(CLASS_NAMES)},
                  **{f"R[{c}]": R[i] for i, c in enumerate(CLASS_NAMES)},
                  **{f"F1[{c}]": F[i] for i, c in enumerate(CLASS_NAMES)}})
    ConfusionMatrixDisplay(confusion_matrix(y_va, yhat), display_labels=CLASS_NAMES).plot(
        ax=ax, colorbar=False, values_format="d")
    ax.set_title(m)
savefig(fig, "q2_confusion_matrices")
metrics = pd.DataFrame(mrows)
save_table(metrics, "q2_validation_metrics",
           caption="Validation metrics of the tuned classifiers (threshold 0.5).")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for m, p in probs.items():
    fpr, tpr, _ = roc_curve(y_va, p); ax[0].plot(fpr, tpr, label=f"{m} (AUC={roc_auc_score(y_va, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_va, p); ax[1].plot(rc, pr, label=f"{m} (AP={average_precision_score(y_va, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].set_title("ROC (validation)"); ax[0].legend(fontsize=8)
ax[1].axhline(y_va.mean(), color="k", ls=":"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-Recall (validation)"); ax[1].legend(fontsize=8)
savefig(fig, "q2_roc_pr")

# decision threshold: chosen on out-of-fold training predictions, applied to validation
best_lr = make("LogReg", best["LogReg"][0])
oof = cross_val_predict(best_lr, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        method="predict_proba")[:, 1]
ths = np.round(np.arange(0.05, 0.951, 0.01), 2)
oof_f1 = [f1_score(y_tr, (oof >= t).astype(int), average="macro") for t in ths]
t_star = float(ths[int(np.argmax(oof_f1))])
va_f1 = [f1_score(y_va, (probs["LogReg"] >= t).astype(int), average="macro") for t in ths]
fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.plot(ths, oof_f1, label="train out-of-fold (used to choose)"); ax.plot(ths, va_f1, label="validation (reported)")
ax.axvline(t_star, color="k", ls="--", label=f"chosen t={t_star:.2f}"); ax.axvline(0.5, color="gray", ls=":")
ax.set_xlabel("decision threshold"); ax.set_ylabel("Macro-F1"); ax.legend(fontsize=8); ax.set_title("Logistic Regression threshold")
savefig(fig, "q2_threshold")
yhat_t = (probs["LogReg"] >= t_star).astype(int)
thr_tab = pd.DataFrame([
    {"threshold": 0.5, "accuracy": accuracy_score(y_va, (probs["LogReg"] >= .5).astype(int)),
     "macro_f1": f1_score(y_va, (probs["LogReg"] >= .5).astype(int), average="macro"),
     "recall_>50K": ((probs["LogReg"] >= .5) & (y_va == 1)).sum() / y_va.sum()},
    {"threshold": t_star, "accuracy": accuracy_score(y_va, yhat_t),
     "macro_f1": f1_score(y_va, yhat_t, average="macro"),
     "recall_>50K": (yhat_t & (y_va == 1)).sum() / y_va.sum()}])
save_table(thr_tab, "q2_threshold", caption="Effect of the decision threshold (LogReg; threshold chosen on training OOF predictions).")

# ------------------------------------------------- (d) imbalance interventions
rng = np.random.default_rng(SEED)


def resample(X, y, how):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if how == "random oversampling (train only)":
        extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
        idx = np.concatenate([neg, pos, extra])
    elif how == "random undersampling (train only)":
        idx = np.concatenate([rng.choice(neg, size=len(pos), replace=False), pos])
    else:
        idx = np.arange(len(y))
    return X.iloc[idx], y.iloc[idx]


irows = []
for m in ["LogReg", "NB", "kNN"]:
    params = dict(best[m][0])
    if m == "LogReg":
        params["class_weight"] = None
    for how in ["none", "class_weight='balanced'", "random oversampling (train only)",
                "random undersampling (train only)"]:
        if how == "class_weight='balanced'" and m != "LogReg":
            continue
        pp = dict(params)
        if how.startswith("class_weight"):
            pp["class_weight"] = "balanced"
        Xr, yr = resample(X_tr, y_tr, how)
        pipe = make(m, pp).fit(Xr, yr)
        yhat = pipe.predict(X_va)
        cm = confusion_matrix(y_va, yhat)
        irows.append({"model": m, "intervention": how, "train_pos_rate": yr.mean(),
                      "accuracy": accuracy_score(y_va, yhat),
                      "macro_f1": f1_score(y_va, yhat, average="macro"),
                      "recall_<=50K": cm[0, 0] / cm[0].sum(), "recall_>50K": cm[1, 1] / cm[1].sum(),
                      "FN(>50K missed)": int(cm[1, 0]), "FP": int(cm[0, 1])})
imb = pd.DataFrame(irows)
save_table(imb, "q2_imbalance", caption="Controlled class-imbalance interventions (validation split).")

# ---------------------------------------------------------- (e) error analysis
cand = max(["LogReg", "NB", "kNN"], key=lambda m: best[m][1])
p = probs[cand]; yhat = (p >= 0.5).astype(int)
va = X_va.copy(); va["y_true"] = np.where(y_va == 1, ">50K", "<=50K"); va["p(>50K)"] = p
va["error"] = np.where((yhat == 1) & (y_va == 0), "FP", np.where((yhat == 0) & (y_va == 1), "FN", "ok"))
wrong = va[va.error != "ok"].copy()
wrong["confidence"] = np.abs(wrong["p(>50K)"] - 0.5)
sample = pd.concat([wrong[wrong.error == "FN"].nlargest(8, "confidence"),
                    wrong[wrong.error == "FP"].nlargest(8, "confidence"),
                    wrong[wrong.error == "FN"].nsmallest(2, "confidence"),
                    wrong[wrong.error == "FP"].nsmallest(2, "confidence")])
cols = ["error", "p(>50K)", "age", "education_num", "marital_status", "relationship", "occupation",
        "workclass", "sex", "hours_per_week", "capital_gain", "capital_loss", "native_country"]
save_table(sample[cols].reset_index().rename(columns={"index": "row_id"}), "q2_error_examples",
           float_fmt="%.3f", caption=f"Misclassified validation examples ({cand}): 8 most confident FN and FP, 2 borderline each.")

va["is_err"] = va.error != "ok"
va["capital_gain>0"] = va.capital_gain > 0
va["any_missing"] = X_va.isna().any(axis=1)
va["edu_band"] = pd.cut(va.education_num, [0, 8, 9, 10, 12, 13, 16], labels=["<HS", "HS", "some coll.", "assoc.", "bachelor", "postgrad"])
va["hours_band"] = pd.cut(va.hours_per_week, [0, 34, 40, 49, 99], labels=["<35", "35-40", "41-49", "50+"])
grp = []
for g in ["relationship", "edu_band", "hours_band", "capital_gain>0", "any_missing", "sex"]:
    t = va.groupby(g, observed=True).agg(n=("is_err", "size"), error_rate=("is_err", "mean"),
                                         pos_rate=("y_true", lambda s: (s == ">50K").mean()),
                                         FN=("error", lambda s: (s == "FN").sum()),
                                         FP=("error", lambda s: (s == "FP").sum())).reset_index()
    t.insert(0, "group_by", g); t = t.rename(columns={g: "level"}); t["level"] = t["level"].astype(str)
    grp.append(t)
grp = pd.concat(grp)
save_table(grp, "q2_error_by_group", caption=f"Validation error rate of {cand} by input characteristic.")
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(p[y_va == 0], bins=40, alpha=.6, label="true <=50K"); ax.hist(p[y_va == 1], bins=40, alpha=.6, label="true >50K")
ax.axvline(0.5, color="k", ls="--"); ax.set_xlabel("predicted P(>50K)"); ax.set_yscale("log"); ax.legend(); ax.set_title(f"{cand}: validation score distribution")
savefig(fig, "q2_score_hist")
save_json({"error_analysis_model": cand, "n_errors": int(len(wrong)),
           "n_FN": int((wrong.error == "FN").sum()), "n_FP": int((wrong.error == "FP").sum()),
           "threshold_oof": t_star}, "q2_facts")

print(metrics.to_string()); print(imb.to_string()); print(thr_tab.to_string()); print(grp.to_string())

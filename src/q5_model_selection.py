"""Question 5 - CV comparison, robustness, paired bootstrap, multi-criteria
selection, and the single final test evaluation.

Order of operations is fixed: (a)-(d) use only train/validation data. The
selection rule is frozen and written to results/q5_frozen_rule.json BEFORE
the test split is evaluated by q5e_final_test.py.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

from candidates import build_candidates
from common import (ADULT_NUM, SEED, Timer, save_json, save_table, savefig,
                    split_adult)

X_tr, X_va, _X_te, y_tr, y_va, _y_te = split_adult()
del _X_te, _y_te          # test split is not used in this script
CANDIDATES, p2, p4 = build_candidates()
mf1 = lambda y, p: f1_score(y, p, average="macro")

# --------------------------------------------- (a) 5-fold CV on train+validation
X_dev, y_dev = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
folds = list(cv.split(X_dev, y_dev))
cv_rows, oof = [], {}
for name, m in CANDIDATES.items():
    pred = np.zeros(len(y_dev), dtype=int); prob = np.zeros(len(y_dev))
    fs = []
    for k, (a, b) in enumerate(folds):
        mm = clone(m).fit(X_dev.iloc[a], y_dev.iloc[a])
        prob[b] = mm.predict_proba(X_dev.iloc[b])[:, 1]; pred[b] = (prob[b] >= .5).astype(int)
        fs.append({"f1": mf1(y_dev.iloc[b], pred[b]), "acc": accuracy_score(y_dev.iloc[b], pred[b]),
                   "auc": roc_auc_score(y_dev.iloc[b], prob[b])})
    fs = pd.DataFrame(fs); oof[name] = (pred, prob)
    cv_rows.append({"model": name, "cv_macro_f1_mean": fs.f1.mean(), "cv_macro_f1_sd": fs.f1.std(ddof=1),
                    "cv_acc_mean": fs.acc.mean(), "cv_acc_sd": fs.acc.std(ddof=1),
                    "cv_roc_auc_mean": fs.auc.mean(), "cv_roc_auc_sd": fs.auc.std(ddof=1),
                    **{f"fold{i+1}_f1": v for i, v in enumerate(fs.f1)}})
    print(name, fs.f1.mean())
cvt = pd.DataFrame(cv_rows)
save_table(cvt, "q5_cv", caption="Frozen candidates: 5-fold stratified CV on train+validation (Macro-F1 per fold).")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.boxplot([cvt.loc[i, [f"fold{k}_f1" for k in range(1, 6)]].astype(float) for i in cvt.index],
           tick_labels=cvt.model)
ax.set_ylabel("Macro-F1 per fold"); ax.set_title("5-fold CV (train+validation)"); plt.xticks(rotation=20)
savefig(fig, "q5_cv_box")

# ------------------------------------------------------ (b) robustness study
fitted = {n: clone(m).fit(X_tr, y_tr) for n, m in CANDIDATES.items()}
sd = X_tr[ADULT_NUM].std()
lo, hi = X_tr[ADULT_NUM].min(), X_tr[ADULT_NUM].max()
SEV = [0.0, 0.1, 0.25, 0.5, 1.0]
MISS = [0.0, 0.1, 0.2, 0.4, 0.6]


def noisy(X, s, seed):
    r = np.random.default_rng(seed); Z = X.copy()
    Z[ADULT_NUM] = (Z[ADULT_NUM] + r.standard_normal(Z[ADULT_NUM].shape) * (s * sd.values)).clip(lo, hi, axis=1)
    return Z


def missing(X, rate, seed):
    r = np.random.default_rng(seed); Z = X.copy().astype(object)
    mask = r.random(Z.shape) < rate
    Z = Z.mask(mask)
    for c in ADULT_NUM:
        Z[c] = pd.to_numeric(Z[c])
    return Z


rob = []
for scen, levels, fn in [("gaussian noise on numeric features (x train SD)", SEV, noisy),
                         ("features missing completely at random (rate)", MISS, missing)]:
    for s in levels:
        Xc = fn(X_va, s, SEED + 7)                     # same corrupted copy for every model
        for n, m in fitted.items():
            rob.append({"scenario": scen, "severity": s, "model": n, "macro_f1": mf1(y_va, m.predict(Xc))})
rob = pd.DataFrame(rob)
save_table(rob.pivot_table(index=["scenario", "severity"], columns="model", values="macro_f1").reset_index(),
           "q5_robustness", caption="Validation Macro-F1 under corruption (identical perturbed copy for all models).")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for i, scen in enumerate(rob.scenario.unique()):
    for n, g in rob[rob.scenario == scen].groupby("model"):
        ax[i].plot(g.severity, g.macro_f1, "o-", label=n)
    ax[i].set_xlabel("severity"); ax[i].set_ylabel("validation Macro-F1"); ax[i].set_title(scen, fontsize=9)
ax[0].legend(fontsize=7)
savefig(fig, "q5_robustness")

# ----------------------------------------------------- (c) paired bootstrap
B = 5000
rng = np.random.default_rng(SEED)
yv = y_dev.values
idx = rng.integers(0, len(yv), size=(B, len(yv)))           # sampling unit: individual example


def boot_f1(pred):
    out = np.empty(B)
    for i in range(B):
        out[i] = f1_score(yv[idx[i]], pred[idx[i]], average="macro")
    return out


top = cvt.sort_values("cv_macro_f1_mean", ascending=False).model.tolist()
pairs = [(top[0], top[1]), (top[0], "LogReg") if top[0] != "LogReg" else (top[0], top[2])]
boot_rows, boot_store = [], {}
for a, b in pairs:
    fa, fb = boot_f1(oof[a][0]), boot_f1(oof[b][0])
    d = fa - fb
    boot_store[(a, b)] = d
    boot_rows.append({"model_A": a, "model_B": b, "observed_diff": mf1(yv, oof[a][0]) - mf1(yv, oof[b][0]),
                      "boot_mean_diff": d.mean(), "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5),
                      "share_diff_le_0": (d <= 0).mean(), "B": B, "n": len(yv),
                      "unit": "example (OOF predictions, train+validation)"})
boot = pd.DataFrame(boot_rows)
save_table(boot, "q5_bootstrap", caption="Paired bootstrap of the Macro-F1 difference (out-of-fold predictions).")
fig, ax = plt.subplots(1, len(boot_store), figsize=(11, 3.4))
for axx, ((a, b), d) in zip(np.atleast_1d(ax), boot_store.items()):
    axx.hist(d, bins=60); axx.axvline(0, color="k"); axx.axvline(np.percentile(d, 2.5), color="r", ls="--"); axx.axvline(np.percentile(d, 97.5), color="r", ls="--")
    axx.set_title(f"Macro-F1({a}) - Macro-F1({b})", fontsize=9); axx.set_xlabel("bootstrap difference")
savefig(fig, "q5_bootstrap")

# ------------------------------------------------ (d) multi-criteria selection
cost = {}
for n, m in CANDIDATES.items():
    with Timer() as t:
        mm = clone(m).fit(X_tr, y_tr)
    with Timer() as ti:
        mm.predict(X_va)
    cost[n] = (t.s, ti.s)
noise_auc = rob[rob.scenario.str.startswith("gaussian")].groupby("model").macro_f1.mean()
miss_auc = rob[rob.scenario.str.startswith("features")].groupby("model").macro_f1.mean()
# Ordinal expert ratings (1 = worst, 5 = best). Rationale is stated in the report.
INTERPRETABILITY = {"LogReg": 5, "NaiveBayes": 4, "DecisionTree": 4, "kNN": 2, "AdaBoost": 3,
                    "RandomForest": 2, "GradientBoosting": 2}
SIMPLICITY = {"LogReg": 5, "NaiveBayes": 4, "DecisionTree": 4, "kNN": 4, "AdaBoost": 2,
              "RandomForest": 3, "GradientBoosting": 2}
mc = pd.DataFrame({
    "cv_macro_f1": cvt.set_index("model").cv_macro_f1_mean,
    "robustness_mean_f1": (noise_auc + miss_auc) / 2,
    "interpretability_1to5": pd.Series(INTERPRETABILITY),
    "train_plus_inference_s": pd.Series({n: sum(v) for n, v in cost.items()}),
    "simplicity_1to5": pd.Series(SIMPLICITY),
})
crit = {"cv_macro_f1": +1, "robustness_mean_f1": +1, "interpretability_1to5": +1,
        "train_plus_inference_s": -1, "simplicity_1to5": +1}
BASE_W = {"cv_macro_f1": 0.45, "robustness_mean_f1": 0.15, "interpretability_1to5": 0.20,
          "train_plus_inference_s": 0.10, "simplicity_1to5": 0.10}


def normalise(df):
    out = pd.DataFrame(index=df.index)
    for c, sgn in crit.items():
        v = np.log10(df[c]) if c == "train_plus_inference_s" else df[c]
        r = (v - v.min()) / (v.max() - v.min())
        out[c] = r if sgn > 0 else 1 - r
    return out


N = normalise(mc)
score = lambda w: (N * pd.Series(w)).sum(axis=1)
mc["weighted_score"] = score(BASE_W)
mc = mc.sort_values("weighted_score", ascending=False)
selected = mc.index[0]
save_table(mc.reset_index().rename(columns={"index": "model"}), "q5_multicriteria",
           caption="Multi-criteria table (min-max normalised; cost on log scale; base weights).")

# sensitivity: (i) one criterion's weight x0.5 / x2 then renormalised, (ii) random Dirichlet weights
sens = []
for c in BASE_W:
    for f in [0.0, 0.5, 2.0, 3.0]:
        w = dict(BASE_W); w[c] *= f; s = sum(w.values()); w = {k: v / s for k, v in w.items()}
        sc = score(w).sort_values(ascending=False)
        sens.append({"perturbed_criterion": c, "factor": f, "winner": sc.index[0], "runner_up": sc.index[1],
                     "margin": sc.iloc[0] - sc.iloc[1]})
sens = pd.DataFrame(sens)
save_table(sens, "q5_weight_sensitivity", caption="One-at-a-time weight sensitivity (weights renormalised).")
W = np.random.default_rng(SEED).dirichlet(np.ones(len(BASE_W)) * 5, size=5000)
wins = pd.Series([score(dict(zip(BASE_W, w))).idxmax() for w in W]).value_counts(normalize=True)
save_table(wins.rename("win_share").reset_index().rename(columns={"index": "model"}), "q5_dirichlet_wins",
           caption="Share of 5,000 random weight vectors (Dirichlet, concentration 5) under which each model wins.")

frozen = {"selection_rule": "highest weighted multi-criteria score with base weights",
          "base_weights": BASE_W, "selected_model": selected,
          "hyperparameters": {"q2": p2, "q4": p4}, "final_training_data": "train+validation (fixed split)",
          "threshold": 0.5}
save_json(frozen, "q5_frozen_rule")   # written before the test set is used

print(cvt.iloc[:, :7].to_string()); print(boot.to_string()); print(mc.to_string()); print(wins.to_string())
print(sens.to_string())
print("Selection rule frozen -> results/q5_frozen_rule.json. Run q5e_final_test.py ONCE for the test evaluation.")

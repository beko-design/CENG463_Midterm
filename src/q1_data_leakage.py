"""Question 1 - data audit, partitioning, leakage-safe pipeline, leakage demo."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from common import (SEED, TARGET, environment, load_adult, load_adult_raw, preprocessor,
                    save_json, save_table, savefig, split_adult)

rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------ (a) audit
raw = load_adult_raw()
n_raw, n_dup = len(raw), int(raw.duplicated().sum())
rows = []
for c in raw.columns:
    s = raw[c]
    num = pd.api.types.is_numeric_dtype(s)
    rows.append({
        "feature": c,
        "type": "numeric" if num else "categorical",
        "n_unique": s.nunique(),
        "missing": int(s.isna().sum()),
        "missing_pct": 100 * s.isna().mean(),
        "min": s.min() if num else "",
        "median": s.median() if num else "",
        "max": s.max() if num else "",
        "top_level_pct": "" if num else round(100 * s.value_counts(normalize=True).iloc[0], 1),
    })
audit = pd.DataFrame(rows)
notes = {
    "fnlwgt": "census sampling weight, not a person attribute -> dropped",
    "education": "1:1 duplicate of education_num -> dropped",
    "capital_gain": "zero-inflated; 99999 is a top-code",
    "capital_loss": "zero-inflated",
    "age": "top-coded at 90",
    "hours_per_week": "values 1 and 99 are extremes",
    "native_country": "high cardinality, rare levels",
    "workclass": "missing ('?')", "occupation": "missing ('?')",
    "income": "target",
}
audit["note"] = audit["feature"].map(notes).fillna("")
save_table(audit, "q1_audit", float_fmt="%.2f",
           caption="Dataset audit of UCI Adult (raw, 48,842 rows).")

# anomaly counts
anom = {
    "rows_raw": n_raw, "exact_duplicates": n_dup, "rows_after_dedup": n_raw - n_dup,
    "rows_any_missing": int(raw.isna().any(axis=1).sum()),
    "capital_gain_99999": int((raw.capital_gain == 99999).sum()),
    "capital_gain_zero_pct": float(100 * (raw.capital_gain == 0).mean()),
    "capital_loss_zero_pct": float(100 * (raw.capital_loss == 0).mean()),
    "age_eq_90": int((raw.age == 90).sum()),
    "hours_eq_99": int((raw.hours_per_week == 99).sum()),
    "native_country_levels_lt20": int((raw.native_country.value_counts() < 20).sum()),
    "education_to_education_num_is_1to1": bool(
        raw.groupby("education").education_num.nunique().max() == 1
        and raw.groupby("education_num").education.nunique().max() == 1),
    "class_counts": raw[TARGET].value_counts().to_dict(),
}
X, y = load_adult()
anom["positive_rate_after_dedup"] = float(y.mean())

# class distribution figure
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
vc = raw[TARGET].value_counts()
ax[0].bar(vc.index, vc.values, color=["#4C72B0", "#DD8452"])
ax[0].set_title("Class distribution"); ax[0].set_ylabel("count")
for i, v in enumerate(vc.values):
    ax[0].text(i, v, f"{v}\n({100*v/vc.sum():.1f}%)", ha="center", va="bottom", fontsize=8)
ax[0].set_ylim(0, vc.max() * 1.25)
miss = raw.isna().mean().mul(100).loc[lambda s: s > 0]
ax[1].barh(miss.index, miss.values, color="#55A868")
ax[1].set_xlabel("% missing"); ax[1].set_title("Missingness by feature")
savefig(fig, "q1_class_missing")

# --------------------------------------------- (b) stratified vs random split
X_tr, X_va, X_te, y_tr, y_va, y_te = split_adult(stratify=True)
overall = y.mean()
sizes = pd.DataFrame({
    "partition": ["train", "validation", "test", "total"],
    "n": [len(y_tr), len(y_va), len(y_te), len(y)],
    "pct_of_total": [100 * len(v) / len(y) for v in (y_tr, y_va, y_te, y)],
    "n_pos(>50K)": [int(v.sum()) for v in (y_tr, y_va, y_te, y)],
    "pos_rate": [v.mean() for v in (y_tr, y_va, y_te, y)],
})
save_table(sizes, "q1_split_sizes", caption="Fixed stratified 60/20/20 split (seed 42).")


def deviations(stratify: bool, seed: int, Xs=X, ys=y):
    strat = ys if stratify else None
    Xa, Xt, ya, yt = train_test_split(Xs, ys, test_size=0.2, random_state=seed, stratify=strat)
    strat2 = ya if stratify else None
    Xtr_, Xva_, ytr_, yva_ = train_test_split(Xa, ya, test_size=0.25, random_state=seed, stratify=strat2)
    base = ys.mean()
    return [abs(v.mean() - base) * 100 for v in (ytr_, yva_, yt)]


rows = []
N_REP = 200
for scen, (Xs, ys) in {
    "full data (n=%d)" % len(y): (X, y),
    "subsample n=500": (X.sample(500, random_state=SEED), y.sample(500, random_state=SEED)),
}.items():
    for strat in (True, False):
        d = np.array([deviations(strat, s, Xs, ys) for s in range(N_REP)])
        for j, part in enumerate(["train", "validation", "test"]):
            rows.append({"scenario": scen, "sampling": "stratified" if strat else "random",
                         "partition": part, "mean_abs_dev_pp": d[:, j].mean(),
                         "p95_abs_dev_pp": np.percentile(d[:, j], 95),
                         "max_abs_dev_pp": d[:, j].max()})
dev = pd.DataFrame(rows)
save_table(dev, "q1_strat_vs_random",
           caption=f"Absolute deviation (percentage points) of the >50K rate of each partition "
                   f"from the full-data rate over {N_REP} random seeds.")

# --------------------------------- (c) preprocessing relevance per model family
fam = pd.DataFrame([
    ["Logistic Regression", "median impute + standardise", "mode impute + one-hot (ignore unknown)", "required (regularisation and optimisation are scale-sensitive)"],
    ["k-NN", "median impute + standardise", "mode impute + one-hot (ignore unknown)", "required (Euclidean distance)"],
    ["Gaussian NB", "median impute (+ standardise, harmless)", "one-hot treated as Gaussian (approximation)", "not required (per-feature variances)"],
    ["Categorical NB", "median impute + quantile binning", "mode impute + ordinal codes", "not applicable (counts)"],
    ["Trees / ensembles", "median impute, no scaling", "mode impute + ordinal codes (unknown -> -1)", "not required (split thresholds invariant to monotone transforms)"],
], columns=["model family", "numeric", "categorical", "scaling"])
save_table(fam, "q1_preprocessing_by_family", caption="Preprocessing relevance per model family.")

# ------------------------------------------------------- (d) leakage demo
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
Xdev = pd.concat([X_tr, X_va]); ydev = pd.concat([y_tr, y_va])   # test never touched
leak_rows = []

# D1: feature selection on all rows with 2000 pure-noise features
N_NOISE, K = 2000, 20
Xs_small = Xdev.sample(2000, random_state=SEED); ys_small = ydev.loc[Xs_small.index]
# use only noise features so that any signal found is spurious by construction
noise_dev = rng.standard_normal((len(ys_small), N_NOISE))
lr = LogisticRegression(max_iter=2000)
valid = Pipeline([("sel", SelectKBest(f_classif, k=K)), ("clf", lr)])
r_valid = cross_validate(valid, noise_dev, ys_small, cv=cv, scoring=["roc_auc", "f1_macro"])
sel_all = SelectKBest(f_classif, k=K).fit(noise_dev, ys_small)  # INVALID: sees all labels
r_invalid = cross_validate(lr, sel_all.transform(noise_dev), ys_small, cv=cv,
                           scoring=["roc_auc", "f1_macro"])
for name, r in [("VALID: SelectKBest inside each CV fold", r_valid),
                ("INVALID: SelectKBest fitted on all rows before CV", r_invalid)]:
    leak_rows.append({"experiment": "D1 noise-only features (2000 noise, k=20, n=2000)",
                      "procedure": name, "cv_roc_auc_mean": r["test_roc_auc"].mean(),
                      "cv_roc_auc_std": r["test_roc_auc"].std(),
                      "cv_macro_f1_mean": r["test_f1_macro"].mean()})

# D2: target-derived feature: target-mean encoding of a high-cardinality key
key_cols = ["occupation", "native_country", "education_num", "age"]


def make_key(df):
    out = df[key_cols[0]].fillna("NA").astype(str)
    for c in key_cols[1:]:
        out = out + "|" + df[c].fillna("NA").astype(str)
    return out


def te_fit(keys, target, smooth=0):
    g = pd.DataFrame({"k": keys.values, "y": target.values}).groupby("k").y.agg(["sum", "count"])
    prior = target.mean()
    return ((g["sum"] + smooth * prior) / (g["count"] + smooth)).to_dict(), prior


key_dev = make_key(Xdev)
base_pipe = Pipeline([("pre", preprocessor()), ("clf", LogisticRegression(max_iter=2000))])


def cv_with_te(invalid: bool):
    aucs, f1s = [], []
    if invalid:  # INVALID: encoding computed once on all rows, incl. each row's own label
        mp, prior = te_fit(key_dev, ydev)
        te_all = key_dev.map(mp).fillna(prior)
    for tr, te in cv.split(Xdev, ydev):
        Xa, Xb = Xdev.iloc[tr].copy(), Xdev.iloc[te].copy()
        if invalid:
            fa, fb = te_all.iloc[tr].values, te_all.iloc[te].values
        else:   # VALID: encoding learned on the training fold only (smoothed)
            mp, prior = te_fit(key_dev.iloc[tr], ydev.iloc[tr], smooth=10)
            fa = key_dev.iloc[tr].map(mp).fillna(prior).values
            fb = key_dev.iloc[te].map(mp).fillna(prior).values
        pre = preprocessor().fit(Xa)
        A = np.column_stack([pre.transform(Xa), fa]); B = np.column_stack([pre.transform(Xb), fb])
        m = LogisticRegression(max_iter=2000).fit(A, ydev.iloc[tr])
        aucs.append(roc_auc_score(ydev.iloc[te], m.predict_proba(B)[:, 1]))
        f1s.append(f1_score(ydev.iloc[te], m.predict(B), average="macro"))
    return np.array(aucs), np.array(f1s)


r0 = cross_validate(base_pipe, Xdev, ydev, cv=cv, scoring=["roc_auc", "f1_macro"])
leak_rows.append({"experiment": "D2 target-mean encoding of high-cardinality key",
                  "procedure": "VALID: no encoded key (reference pipeline)",
                  "cv_roc_auc_mean": r0["test_roc_auc"].mean(), "cv_roc_auc_std": r0["test_roc_auc"].std(),
                  "cv_macro_f1_mean": r0["test_f1_macro"].mean()})
for inv, name in [(False, "VALID: encoding fitted on training fold only"),
                  (True, "INVALID: encoding fitted on all rows (uses own label)")]:
    a, f = cv_with_te(inv)
    leak_rows.append({"experiment": "D2 target-mean encoding of high-cardinality key",
                      "procedure": name, "cv_roc_auc_mean": a.mean(), "cv_roc_auc_std": a.std(),
                      "cv_macro_f1_mean": f.mean()})

# honest check for D2: train on train split, score the validation split
mp_tr, prior_tr = te_fit(make_key(X_tr), y_tr)                    # invalid-style map, train only
mp_tr_s, _ = te_fit(make_key(X_tr), y_tr, smooth=10)
pre = preprocessor().fit(X_tr)
for name, mp in [("INVALID procedure, scored on untouched validation split", mp_tr),
                 ("VALID procedure, scored on untouched validation split", mp_tr_s)]:
    fa = make_key(X_tr).map(mp).fillna(prior_tr).values
    fb = make_key(X_va).map(mp).fillna(prior_tr).values
    m = LogisticRegression(max_iter=2000).fit(np.column_stack([pre.transform(X_tr), fa]), y_tr)
    p = m.predict_proba(np.column_stack([pre.transform(X_va), fb]))[:, 1]
    leak_rows.append({"experiment": "D2 target-mean encoding of high-cardinality key",
                      "procedure": name, "cv_roc_auc_mean": roc_auc_score(y_va, p),
                      "cv_roc_auc_std": np.nan,
                      "cv_macro_f1_mean": f1_score(y_va, (p >= .5).astype(int), average="macro")})
leak = pd.DataFrame(leak_rows)
save_table(leak, "q1_leakage_demo",
           caption="Controlled leakage demonstration (5-fold stratified CV on train+validation; "
                   "test split never used). INVALID rows are deliberately wrong.")
anom["n_unique_te_key_dev"] = int(key_dev.nunique())
anom["te_key_singleton_share_dev"] = float((key_dev.map(key_dev.value_counts()) == 1).mean())

# ------------------------------------------------- (e) protocol diagram
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.axis("off")
ax.set_xlim(0, 11); ax.set_ylim(0, 5)


def box(x, y, w, h, t, c):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="k", lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5)


def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->", mutation_scale=12))


box(0.1, 2.0, 1.7, 1.0, "UCI Adult\n48,842 rows\n-52 duplicates", "#eeeeee")
box(2.3, 2.0, 1.9, 1.0, "Stratified split\nseed = 42\n60 / 20 / 20", "#dde8f5")
box(4.8, 3.6, 2.0, 0.9, f"Train\n{len(y_tr):,}", "#cfe8cf")
box(4.8, 2.05, 2.0, 0.9, f"Validation\n{len(y_va):,}", "#fff2c6")
box(4.8, 0.5, 2.0, 0.9, f"Test (locked)\n{len(y_te):,}", "#f6cccc")
box(7.3, 3.6, 3.5, 0.9, "Pipeline.fit on train only:\nimpute -> scale -> one-hot -> model", "#cfe8cf")
box(7.3, 2.05, 3.5, 0.9, "Hyper-parameter selection\n(validation Macro-F1; 5-fold CV on train for Q5)", "#fff2c6")
box(7.3, 0.5, 3.5, 0.9, "Single final evaluation of frozen\ncandidates (Q5e only)", "#f6cccc")
arr(1.8, 2.5, 2.3, 2.5)
for yy in (4.05, 2.5, 0.95):
    arr(4.2, 2.5, 4.8, yy); arr(6.8, yy, 7.3, yy)
arr(9.05, 3.6, 9.05, 2.95); arr(9.05, 2.05, 9.05, 1.4)
ax.set_title("Experimental protocol (classification, Q1/Q2/Q4/Q5)")
savefig(fig, "q1_protocol_diagram")

save_json(anom, "q1_facts")
save_json(environment(), "environment")
print(sizes.to_string()); print(dev.to_string()); print(leak.to_string()); print(anom)

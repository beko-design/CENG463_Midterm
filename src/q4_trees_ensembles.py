"""Question 4 - decision tree, random forest, AdaBoost, gradient boosting.

Same fixed split and validation protocol as Q2 (selection metric: validation
Macro-F1). The test split is not loaded.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import SEED, Timer, load_json, preprocessor, save_json, save_table, savefig, split_adult

X_tr, X_va, _X_te, y_tr, y_va, _y_te = split_adult()
del _X_te, _y_te
TREE_PRE = lambda: preprocessor(scale=False, onehot=False)   # ordinal codes, no scaling


def mf1(y, p):
    return f1_score(y, p, average="macro")


def pipe(est, pre=None):
    return Pipeline([("pre", pre or TREE_PRE()), ("clf", est)])


best = {}

# ------------------------------------------------------------ (b) decision tree
rows = []
for crit in ["gini", "entropy"]:
    for depth in [3, 5, 8, 12, 16, None]:
        for leaf in [1, 10, 50]:
            for ccp in [0.0, 1e-4, 1e-3]:
                m = pipe(DecisionTreeClassifier(criterion=crit, max_depth=depth, min_samples_leaf=leaf,
                                                ccp_alpha=ccp, random_state=SEED)).fit(X_tr, y_tr)
                rows.append({"criterion": crit, "max_depth": depth if depth else "None", "min_samples_leaf": leaf,
                             "ccp_alpha": ccp, "n_leaves": m["clf"].get_n_leaves(),
                             "train_macro_f1": mf1(y_tr, m.predict(X_tr)), "val_macro_f1": mf1(y_va, m.predict(X_va))})
dt = pd.DataFrame(rows)
save_table(dt, "q4_dt_grid", caption="Decision-tree validation grid.")
b = dt.loc[dt.val_macro_f1.idxmax()]
best["DecisionTree"] = {"criterion": b.criterion, "max_depth": None if b.max_depth == "None" else int(b.max_depth),
                        "min_samples_leaf": int(b.min_samples_leaf), "ccp_alpha": float(b.ccp_alpha)}
crit_cmp = dt.groupby("criterion").val_macro_f1.agg(["max", "mean"]).reset_index()
save_table(crit_cmp, "q4_dt_criterion", caption="Gini vs entropy: best and mean validation Macro-F1 over the grid.")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for crit in ["gini", "entropy"]:
    g = dt[(dt.criterion == crit) & (dt.min_samples_leaf == 1) & (dt.ccp_alpha == 0)]
    x = [20 if d == "None" else d for d in g.max_depth]
    ax[0].plot(x, g.train_macro_f1, "o--", label=f"{crit} train"); ax[0].plot(x, g.val_macro_f1, "o-", label=f"{crit} val")
ax[0].set_xlabel("max_depth (20 = unlimited)"); ax[0].set_ylabel("Macro-F1"); ax[0].set_title("Tree depth (leaf=1, ccp=0)"); ax[0].legend(fontsize=7)
for leaf in [1, 10, 50]:
    g = dt[(dt.criterion == b.criterion) & (dt.min_samples_leaf == leaf) & (dt.ccp_alpha == 0)]
    ax[1].plot([20 if d == "None" else d for d in g.max_depth], g.val_macro_f1, "o-", label=f"min_samples_leaf={leaf}")
ax[1].set_xlabel("max_depth (20 = unlimited)"); ax[1].set_title(f"Validation Macro-F1 ({b.criterion})"); ax[1].legend(fontsize=7)
savefig(fig, "q4_dt_complexity")

# small interpretable tree (one-hot so splits are readable)
small = pipe(DecisionTreeClassifier(max_depth=3, criterion=b.criterion, random_state=SEED),
             pre=preprocessor(scale=False, onehot=True)).fit(X_tr, y_tr)
fn = small["pre"].get_feature_names_out()
fig, ax = plt.subplots(figsize=(16, 6))
plot_tree(small["clf"], feature_names=fn, class_names=["<=50K", ">50K"], filled=True, impurity=True,
          proportion=True, rounded=True, fontsize=7, ax=ax)
savefig(fig, "q4_small_tree")
# decision paths of three validation examples
Z = small["pre"].transform(X_va)
leaf_id = small["clf"].apply(Z)
tr = small["clf"].tree_
paths = []
chosen = [np.where(leaf_id == l)[0][0] for l in pd.Series(leaf_id).value_counts().index[:3]]
for i in chosen:
    node_ids = small["clf"].decision_path(Z[i:i + 1]).indices
    steps = []
    for n in node_ids:
        if tr.children_left[n] == -1:
            v = tr.value[n][0]; v = v / v.sum()
            steps.append(f"leaf {n}: P(>50K)={v[1]:.2f}, n_train={tr.n_node_samples[n]}")
        else:
            f, t = fn[tr.feature[n]], tr.threshold[n]
            steps.append(f"{f} {'<=' if Z[i, tr.feature[n]] <= t else '>'} {t:.2f}")
    paths.append({"val_row": int(X_va.index[i]), "true": ">50K" if y_va.iloc[i] else "<=50K",
                  "path": " -> ".join(steps), "leaf_share_of_val": float((leaf_id == leaf_id[i]).mean())})
save_table(pd.DataFrame(paths), "q4_decision_paths", float_fmt="%.3f",
           caption="Decision paths of three validation examples through the depth-3 tree (most populated leaves).")
small_scores = {"small_tree_val_macro_f1": mf1(y_va, small.predict(X_va))}

# ------------------------------------------------------------ (c) random forest
rows = []
for n in [50, 100, 200, 400]:
    for depth in [8, 16, None]:
        for mf in ["sqrt", 0.5, 1.0]:
            m = pipe(RandomForestClassifier(n_estimators=n, max_depth=depth, max_features=mf, n_jobs=-1,
                                            random_state=SEED))
            with Timer() as t:
                m.fit(X_tr, y_tr)
            rows.append({"n_estimators": n, "max_depth": depth if depth else "None", "max_features": str(mf),
                         "train_macro_f1": mf1(y_tr, m.predict(X_tr)), "val_macro_f1": mf1(y_va, m.predict(X_va)),
                         "fit_s": t.s})
rf = pd.DataFrame(rows)
save_table(rf, "q4_rf_grid", caption="Random-forest validation grid.")
b = rf.loc[rf.val_macro_f1.idxmax()]
best["RandomForest"] = {"n_estimators": int(b.n_estimators),
                        "max_depth": None if b.max_depth == "None" else int(b.max_depth),
                        "max_features": b.max_features if b.max_features == "sqrt" else float(b.max_features)}

# tree correlation vs max_features (variance-reduction mechanism)
corr_rows = []
pre_fit = TREE_PRE().fit(X_tr); Zt, Zv = pre_fit.transform(X_tr), pre_fit.transform(X_va)
for mf in [1, "sqrt", 0.5, 1.0]:
    for bs in [True, False] if mf == 1.0 else [True]:
        f = RandomForestClassifier(n_estimators=100, max_features=mf, bootstrap=bs, n_jobs=-1, random_state=SEED).fit(Zt, y_tr)
        P = np.array([t.predict_proba(Zv)[:, 1] for t in f.estimators_])
        C = np.corrcoef(P); rho = C[np.triu_indices_from(C, 1)].mean()
        single = np.mean([mf1(y_va, (p >= .5).astype(int)) for p in P])
        corr_rows.append({"max_features": str(mf), "bootstrap": bs, "mean_pairwise_tree_corr": rho,
                          "mean_single_tree_val_f1": single, "forest_val_f1": mf1(y_va, f.predict(Zv)),
                          "mean_tree_pred_variance": P.var(axis=0).mean()})
corr_tab = pd.DataFrame(corr_rows)
save_table(corr_tab, "q4_rf_tree_correlation",
           caption="Random forest (100 fully grown trees): correlation between trees vs feature subsampling.")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
for mf, g in rf[rf.max_depth == "None"].groupby("max_features"):
    ax[0].plot(g.n_estimators, g.val_macro_f1, "o-", label=f"max_features={mf}")
ax[0].set_xscale("log"); ax[0].set_xlabel("n_estimators"); ax[0].set_ylabel("validation Macro-F1"); ax[0].set_title("RF (max_depth=None)"); ax[0].legend(fontsize=7)
g = rf[(rf.n_estimators == 200) & (rf.max_features == "sqrt")]
xd = [30 if d == "None" else d for d in g.max_depth]
ax[1].plot(xd, g.train_macro_f1, "o--", label="train"); ax[1].plot(xd, g.val_macro_f1, "o-", label="validation")
ax[1].set_xlabel("max_depth (30 = unlimited)"); ax[1].set_title("RF 200 trees, sqrt"); ax[1].legend()
ax[2].bar(corr_tab.max_features + np.where(corr_tab.bootstrap, "", "\n(no bootstrap)"), corr_tab.mean_pairwise_tree_corr)
ax[2].set_ylabel("mean pairwise tree correlation"); ax[2].set_xlabel("max_features"); ax[2].set_title("Decorrelation of trees")
savefig(fig, "q4_rf")

# -------------------------------------------------------------- (d) boosting
# AdaBoost peaked at the 1000-tree edge of the original grid, so its range is extended to 4000
# (staged predictions make every intermediate size free); Gradient Boosting already peaks inside 1000.
STAGES = [10, 25, 50, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000]
ADA_MAX = 4000
boost_rows, curves = [], {}
for name, make in [
    ("AdaBoost", lambda lr: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=ADA_MAX,
                                               learning_rate=lr, random_state=SEED)),
    ("GradientBoosting", lambda lr: GradientBoostingClassifier(n_estimators=1000, learning_rate=lr, max_depth=3,
                                                               random_state=SEED)),
]:
    for lr in [0.05, 0.1, 0.5, 1.0]:
        m = pipe(make(lr))
        with Timer() as t:
            m.fit(X_tr, y_tr)
        Zt_, Zv_ = m["pre"].transform(X_tr), m["pre"].transform(X_va)
        tr_curve = [mf1(y_tr, p) for p in m["clf"].staged_predict(Zt_)]
        va_curve = [mf1(y_va, p) for p in m["clf"].staged_predict(Zv_)]
        curves[(name, lr)] = (tr_curve, va_curve)
        for s in STAGES:
            if s <= len(va_curve):
                boost_rows.append({"model": name, "learning_rate": lr, "n_estimators": s,
                                   "train_macro_f1": tr_curve[s - 1], "val_macro_f1": va_curve[s - 1],
                                   "fit_s_full": t.s})
boost = pd.DataFrame(boost_rows)
for name in ["AdaBoost", "GradientBoosting"]:
    sub = boost[boost.model == name]
    save_table(sub, f"q4_{name.lower()}_grid", caption=f"{name}: validation grid (n_estimators via staged predictions).")
    b = sub.loc[sub.val_macro_f1.idxmax()]
    best[name] = {"learning_rate": float(b.learning_rate), "n_estimators": int(b.n_estimators)}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for i, name in enumerate(["AdaBoost", "GradientBoosting"]):
    for lr in [0.05, 0.1, 0.5, 1.0]:
        trc, vac = curves[(name, lr)]
        l, = ax[i].plot(range(1, len(vac) + 1), vac, label=f"lr={lr} val")
        ax[i].plot(range(1, len(trc) + 1), trc, ls=":", color=l.get_color())
    ax[i].set_xscale("log"); ax[i].set_xlabel("number of estimators"); ax[i].set_ylabel("Macro-F1")
    ax[i].set_title(f"{name} (solid: validation, dotted: train)"); ax[i].legend(fontsize=7)
savefig(fig, "q4_boosting_curves")

# ---------------------------------------------------------------- (e) comparison
q2 = load_json("q2_best_params")["LogReg"]
final = {
    "LogReg (Q2 reference)": Pipeline([("pre", preprocessor()), ("clf", LogisticRegression(
        C=q2["C"], class_weight=q2["class_weight"], max_iter=3000, random_state=SEED))]),
    "DecisionTree": pipe(DecisionTreeClassifier(random_state=SEED, **best["DecisionTree"])),
    "RandomForest": pipe(RandomForestClassifier(n_jobs=-1, random_state=SEED, **best["RandomForest"])),
    "AdaBoost": pipe(AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED, **best["AdaBoost"])),
    "GradientBoosting": pipe(GradientBoostingClassifier(max_depth=3, random_state=SEED, **best["GradientBoosting"])),
}
cmp_rows, imps = [], {}
for name, m in final.items():
    with Timer() as t:
        m.fit(X_tr, y_tr)
    reps = []
    for _ in range(3):
        with Timer() as ti:
            pred = m.predict(X_va)
        reps.append(ti.s)
    cmp_rows.append({"model": name, "accuracy": accuracy_score(y_va, pred), "macro_f1": mf1(y_va, pred),
                     "train_macro_f1": mf1(y_tr, m.predict(X_tr)), "train_time_s": t.s,
                     "inference_ms_per_1000": 1000 * np.median(reps) / len(X_va) * 1000})
cmp = pd.DataFrame(cmp_rows)
save_table(cmp, "q4_comparison", caption="Trees and ensembles vs the Q2 reference (validation split).")

feat = list(X_tr.columns)
imp_rows = []
for name in ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting"]:
    m = final[name]
    built = pd.Series(m["clf"].feature_importances_, index=m["pre"].get_feature_names_out())
    perm = permutation_importance(m, X_va, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=-1)
    for f in feat:
        imp_rows.append({"model": name, "feature": f, "builtin_impurity": built[f],
                         "perm_mean_drop_macro_f1": perm.importances_mean[feat.index(f)],
                         "perm_sd": perm.importances_std[feat.index(f)]})
lr_m = final["LogReg (Q2 reference)"]
perm = permutation_importance(lr_m, X_va, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=-1)
for f in feat:
    imp_rows.append({"model": "LogReg (Q2 reference)", "feature": f, "builtin_impurity": np.nan,
                     "perm_mean_drop_macro_f1": perm.importances_mean[feat.index(f)], "perm_sd": perm.importances_std[feat.index(f)]})
imp = pd.DataFrame(imp_rows)
save_table(imp, "q4_feature_importance", caption="Built-in (impurity) vs permutation importance on validation data.")
fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
order = imp[imp.model == "RandomForest"].sort_values("perm_mean_drop_macro_f1").feature
for ax, name in zip(axes, ["DecisionTree", "RandomForest", "AdaBoost", "GradientBoosting"]):
    g = imp[imp.model == name].set_index("feature").loc[order]
    yy = np.arange(len(g))
    ax.barh(yy - .2, g.builtin_impurity / g.builtin_impurity.sum(), .4, label="built-in (normalised)")
    ax.barh(yy + .2, g.perm_mean_drop_macro_f1 / max(g.perm_mean_drop_macro_f1.clip(lower=0).sum(), 1e-12), .4,
            xerr=g.perm_sd / max(g.perm_mean_drop_macro_f1.clip(lower=0).sum(), 1e-12), label="permutation (normalised)")
    ax.set_yticks(yy); ax.set_yticklabels(g.index); ax.set_title(name)
axes[0].legend(fontsize=7)
savefig(fig, "q4_importance")

save_json(best, "q4_best_params")
save_json(small_scores, "q4_facts")
print(cmp.to_string()); print(crit_cmp.to_string()); print(corr_tab.to_string()); print(best)
print(imp.pivot(index="feature", columns="model", values="perm_mean_drop_macro_f1").round(4).to_string())

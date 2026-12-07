"""Question 3 - regression on California Housing (1990 census, block groups).

Target: median_house_value in USD. Fixed 60/20/20 random split (seed 42).
The test split is evaluated once at the end of this script, after all choices
were made on validation / CV (the regression study is separate from Q5).
"""
import warnings
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", message=".*Objective did not converge.*")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import DATA, HOUSING_URL, SEED, Timer, _ensure, save_json, save_table, savefig

df = pd.read_csv(_ensure(DATA / "housing.csv", HOUSING_URL))
T = "median_house_value"
NUM = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
       "population", "households", "median_income"]
CAT = ["ocean_proximity"]

# ------------------------------------------------------------------ (a) audit
facts = {"n_rows": len(df), "n_duplicates": int(df.duplicated().sum()),
         "missing": df.isna().sum()[lambda s: s > 0].to_dict(),
         "target_capped_500001": int((df[T] >= 500001).sum()),
         "median_income_capped_15.0001": int((df.median_income >= 15.0001).sum()),
         "housing_median_age_capped_52": int((df.housing_median_age >= 52).sum()),
         "ocean_proximity_counts": df.ocean_proximity.value_counts().to_dict(),
         "target_skew": float(df[T].skew())}
desc = df[NUM + [T]].describe().T
q1, q3 = df[NUM].quantile(.25), df[NUM].quantile(.75)
desc["iqr_outliers"] = list(((df[NUM] < q1 - 3 * (q3 - q1)) | (df[NUM] > q3 + 3 * (q3 - q1))).sum()) + [np.nan]
desc["missing"] = df[NUM + [T]].isna().sum()
save_table(desc.reset_index().rename(columns={"index": "variable"}), "q3_audit", float_fmt="%.2f",
           caption="California Housing audit (outliers: beyond 3 IQR).")
corr = df[NUM + [T]].corr()
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(NUM) for b in NUM[i + 1:] if abs(corr.loc[a, b]) > 0.7]
save_table(pd.DataFrame(pairs, columns=["feature_1", "feature_2", "pearson_r"]).sort_values("pearson_r", ascending=False),
           "q3_high_corr", float_fmt="%.3f", caption="Predictor pairs with |r| > 0.7 (full data, descriptive only).")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(df[T], bins=60, color="#4C72B0"); ax[0].set_xlabel("median_house_value (USD)"); ax[0].set_ylabel("count")
ax[0].set_title(f"Target distribution ({facts['target_capped_500001']} rows at the 500,001 cap)")
im = ax[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax[1].set_xticks(range(len(corr))); ax[1].set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=7)
ax[1].set_yticks(range(len(corr))); ax[1].set_yticklabels(corr.columns, fontsize=7)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax[1].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
fig.colorbar(im, ax=ax[1], fraction=.046); ax[1].set_title("Pearson correlation")
savefig(fig, "q3_target_corr")

# ------------------------------------------------------------ split
X, y = df[NUM + CAT], df[T]
X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED)
OCEAN_LEVELS = sorted(X_tr.ocean_proximity.unique())  # fixed from training data
facts["split_sizes"] = {"train": len(y_tr), "validation": len(y_va), "test": len(y_te)}


def pre(scale=True):
    """scale=True: linear models -> standardise numerics and drop the first ocean_proximity level
    (reference '<1H OCEAN') to avoid the dummy-variable trap (5 indicators + intercept are collinear).
    scale=False: tree models -> unscaled numerics and the full indicator set (trees are unaffected)."""
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    enc = OneHotEncoder(categories=[OCEAN_LEVELS], drop="first" if scale else None,
                        handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", Pipeline(num), NUM), ("cat", enc, CAT)],
                             verbose_feature_names_out=False)


def metr(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** .5, "R2": r2_score(y, p)}


kf = KFold(5, shuffle=True, random_state=SEED)

# ---------------------------------------- (d) Ridge / Lasso alpha by 5-fold CV on train
r_alphas = np.logspace(-3, 4, 29)
l_alphas = np.logspace(-2, 5, 29)


def cv_curve(est, alphas):
    """5-fold CV RMSE on the training split for each alpha (preprocessing refit per fold)."""
    out = []
    for a in alphas:
        sc = -cross_val_score(Pipeline([("pre", pre()), ("m", est(alpha=a))]), X_tr, y_tr, cv=kf,
                              scoring="neg_root_mean_squared_error")
        out.append((a, sc.mean(), sc.std(ddof=1) / np.sqrt(len(sc))))
    c = pd.DataFrame(out, columns=["alpha", "cv_rmse", "se"])
    i = c.cv_rmse.idxmin()
    a_min = float(c.alpha[i])
    a_1se = float(c.alpha[c.cv_rmse <= c.cv_rmse[i] + c.se[i]].max())   # one-standard-error rule
    return c, a_min, a_1se


ridge_curve, a_r, a_r1 = cv_curve(Ridge, r_alphas)
lasso_curve, a_l, a_l1 = cv_curve(lambda alpha: Lasso(alpha=alpha, max_iter=50000), l_alphas)
facts.update(ridge_alpha_min=a_r, ridge_alpha_1se=a_r1, lasso_alpha_min=a_l, lasso_alpha_1se=a_l1)
save_table(pd.concat([ridge_curve.assign(model="Ridge"), lasso_curve.assign(model="Lasso")]), "q3_alpha_cv",
           float_fmt="%.4g", caption="5-fold CV RMSE (USD) on the training split for each regularisation strength.")

# tree depth chosen on validation
depth_rows = []
for d in range(1, 21):
    m = Pipeline([("pre", pre(False)), ("m", DecisionTreeRegressor(max_depth=d, random_state=SEED))]).fit(X_tr, y_tr)
    depth_rows.append({"max_depth": d, "train_RMSE": metr(y_tr, m.predict(X_tr))["RMSE"],
                       "val_RMSE": metr(y_va, m.predict(X_va))["RMSE"]})
depth = pd.DataFrame(depth_rows)
best_depth = int(depth.loc[depth.val_RMSE.idxmin(), "max_depth"])
rf_rows = []
for leaf in [1, 3, 5]:
    for mf in [0.33, 0.5, 1.0]:
        m = Pipeline([("pre", pre(False)), ("m", RandomForestRegressor(n_estimators=200, min_samples_leaf=leaf, max_features=mf,
                                                                      n_jobs=-1, random_state=SEED))]).fit(X_tr, y_tr)
        rf_rows.append({"min_samples_leaf": leaf, "max_features": mf, "val_RMSE": metr(y_va, m.predict(X_va))["RMSE"]})
rf_grid = pd.DataFrame(rf_rows)
save_table(rf_grid, "q3_rf_grid", float_fmt="%.1f", caption="Random-forest regressor validation grid (200 trees).")
rfb = rf_grid.loc[rf_grid.val_RMSE.idxmin()]
facts.update(best_tree_depth=best_depth, rf_best={"min_samples_leaf": int(rfb.min_samples_leaf), "max_features": float(rfb.max_features)})

# --------------------------------------------------------------- (b)(e) models
models = {
    "Dummy (mean)": Pipeline([("pre", pre()), ("m", DummyRegressor())]),
    "OLS": Pipeline([("pre", pre()), ("m", LinearRegression())]),
    f"Ridge (alpha={a_r:.3g})": Pipeline([("pre", pre()), ("m", Ridge(alpha=a_r))]),
    f"Lasso (alpha={a_l:.3g})": Pipeline([("pre", pre()), ("m", Lasso(alpha=a_l, max_iter=50000))]),
    f"Ridge 1-SE (alpha={a_r1:.3g})": Pipeline([("pre", pre()), ("m", Ridge(alpha=a_r1))]),
    f"Lasso 1-SE (alpha={a_l1:.3g})": Pipeline([("pre", pre()), ("m", Lasso(alpha=a_l1, max_iter=50000))]),
    f"Decision tree (depth={best_depth})": Pipeline([("pre", pre(False)), ("m", DecisionTreeRegressor(max_depth=best_depth, random_state=SEED))]),
    "Random forest": Pipeline([("pre", pre(False)), ("m", RandomForestRegressor(
        n_estimators=200, min_samples_leaf=int(rfb.min_samples_leaf), max_features=float(rfb.max_features),
        n_jobs=-1, random_state=SEED))]),
}
rows, preds = [], {}
for name, m in models.items():
    with Timer() as t:
        m.fit(X_tr, y_tr)
    preds[name] = m.predict(X_va)
    rows.append({"model": name, **{f"train_{k}": v for k, v in metr(y_tr, m.predict(X_tr)).items()},
                 **{f"val_{k}": v for k, v in metr(y_va, preds[name]).items()}, "fit_s": t.s})
res = pd.DataFrame(rows)
save_table(res, "q3_validation_metrics", float_fmt="%.3f",
           caption="Regression results; MAE and RMSE in USD (validation split).")

# ------------------------------------------------- (c) complexity / learning curves
poly_rows = []
for deg in [1, 2, 3, 4]:
    m = Pipeline([("pre", pre()), ("poly", PolynomialFeatures(deg, include_bias=False)), ("sc", StandardScaler()),
                  ("m", LinearRegression())]).fit(X_tr, y_tr)
    poly_rows.append({"degree": deg, "n_features": m["poly"].n_output_features_,
                      "train_RMSE": metr(y_tr, m.predict(X_tr))["RMSE"], "val_RMSE": metr(y_va, m.predict(X_va))["RMSE"]})
poly = pd.DataFrame(poly_rows)
save_table(poly, "q3_poly_complexity", float_fmt="%.1f", caption="OLS with polynomial features: train vs validation RMSE (USD).")
save_table(depth, "q3_tree_depth", float_fmt="%.1f", caption="Decision-tree depth: train vs validation RMSE (USD).")

sizes, tr_s, va_s = learning_curve(models["OLS"], X_tr, y_tr, cv=kf, train_sizes=np.linspace(.05, 1, 8),
                                   scoring="neg_root_mean_squared_error")
sizes2, tr_s2, va_s2 = learning_curve(models[f"Decision tree (depth={best_depth})"].set_params(m__max_depth=20), X_tr, y_tr,
                                      cv=kf, train_sizes=np.linspace(.05, 1, 8), scoring="neg_root_mean_squared_error")
models[f"Decision tree (depth={best_depth})"].set_params(m__max_depth=best_depth)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(poly.degree, poly.train_RMSE, "o-", label="train"); ax[0].plot(poly.degree, poly.val_RMSE, "o-", label="validation")
ax[0].set_yscale("log"); ax[0].set_xlabel("polynomial degree"); ax[0].set_ylabel("RMSE (USD, log)"); ax[0].set_title("OLS + polynomial features"); ax[0].legend()
ax[1].plot(depth.max_depth, depth.train_RMSE, "o-", label="train"); ax[1].plot(depth.max_depth, depth.val_RMSE, "o-", label="validation")
ax[1].axvline(best_depth, color="k", ls="--"); ax[1].set_xlabel("max_depth"); ax[1].set_ylabel("RMSE (USD)"); ax[1].set_title("Decision tree"); ax[1].legend()
for s, a, b, lab in [(sizes, tr_s, va_s, "OLS"), (sizes2, tr_s2, va_s2, "tree depth 20")]:
    ax[2].plot(s, -a.mean(1), "o-", label=f"{lab} train"); ax[2].plot(s, -b.mean(1), "s--", label=f"{lab} CV")
ax[2].set_xlabel("training examples"); ax[2].set_ylabel("RMSE (USD)"); ax[2].set_title("Learning curves (5-fold CV on train)"); ax[2].legend(fontsize=7)
savefig(fig, "q3_complexity_curves")

# --------------------------------------------------- (d) shrinkage / sparsity
feat = models["OLS"]["pre"].get_feature_names_out()
coef = pd.DataFrame({"feature": feat, "OLS": models["OLS"][-1].coef_,
                     "Ridge": models[f"Ridge (alpha={a_r:.3g})"][-1].coef_,
                     "Lasso": models[f"Lasso (alpha={a_l:.3g})"][-1].coef_,
                     "Ridge_1SE": models[f"Ridge 1-SE (alpha={a_r1:.3g})"][-1].coef_,
                     "Lasso_1SE": models[f"Lasso 1-SE (alpha={a_l1:.3g})"][-1].coef_})
# coefficient stability under bootstrap resampling of the training set
rng = np.random.default_rng(SEED)
boot = {k: [] for k in ["OLS", "Ridge", "Lasso", "Ridge_1SE", "Lasso_1SE"]}
for b in range(100):
    idx = rng.integers(0, len(y_tr), len(y_tr))
    Xb, yb = X_tr.iloc[idx], y_tr.iloc[idx]
    for k, est in [("OLS", LinearRegression()), ("Ridge", Ridge(alpha=a_r)), ("Lasso", Lasso(alpha=a_l, max_iter=50000)),
                  ("Ridge_1SE", Ridge(alpha=a_r1)), ("Lasso_1SE", Lasso(alpha=a_l1, max_iter=50000))]:
        boot[k].append(Pipeline([("pre", pre()), ("m", est)]).fit(Xb, yb)[-1].coef_)
for k in boot:
    coef[f"{k}_boot_sd"] = np.std(boot[k], axis=0)
save_table(coef, "q3_coefficients", float_fmt="%.0f",
           caption="Standardised coefficients (USD per 1 SD) and bootstrap SD over 100 resamples of the training set.")
facts["lasso_zero_coefs"] = coef.feature[coef.Lasso.abs() < 1e-8].tolist()
facts["lasso_1se_zero_coefs"] = coef.feature[coef.Lasso_1SE.abs() < 1e-8].tolist()

Xs = pre().fit(X_tr).transform(X_tr)
paths = {}
for k, est, al in [("Ridge", Ridge, np.logspace(-2, 5, 40)), ("Lasso", Lasso, np.logspace(0, 5, 40))]:
    paths[k] = (al, np.array([est(alpha=a, max_iter=50000).fit(Xs, y_tr).coef_ if k == "Lasso" else est(alpha=a).fit(Xs, y_tr).coef_ for a in al]))
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, (k, (al, C)) in enumerate(paths.items()):
    for j, f in enumerate(feat):
        ax[i].semilogx(al, C[:, j], label=f, lw=2 if f in ("total_rooms", "total_bedrooms", "households", "population") else 1)
    ax[i].axvline(a_r if k == "Ridge" else a_l, color="k", ls="--", label="CV min"); ax[i].axvline(a_r1 if k == "Ridge" else a_l1, color="r", ls=":", label="1-SE"); ax[i].set_xlabel("alpha"); ax[i].set_ylabel("coefficient (USD / SD)"); ax[i].set_title(f"{k} coefficient path")
ax[1].legend(fontsize=6, ncol=2)
for c, lab in [(lasso_curve, "Lasso"), (ridge_curve, "Ridge")]:
    ax[2].errorbar(c.alpha, c.cv_rmse, yerr=c.se, fmt="o-", ms=3, label=f"{lab} (bars: 1 SE)")
ax[2].set_xscale("log"); ax[2].set_xlabel("alpha")
ax[2].set_ylabel("5-fold CV RMSE (USD)"); ax[2].set_title("Regularisation strength (CV on train)"); ax[2].legend()
savefig(fig, "q3_regularisation")

# ------------------------------------------------------------- (e) residuals
best_name = res.loc[res.val_RMSE.idxmin(), "model"]
facts["best_validation_model"] = best_name
fig, ax = plt.subplots(2, 2, figsize=(10, 8))
for r, name in enumerate(["OLS", best_name]):
    p = preds[name]
    ax[r, 0].scatter(y_va, p, s=3, alpha=.3); ax[r, 0].plot([0, 5.2e5], [0, 5.2e5], "k--")
    ax[r, 0].set_xlabel("actual (USD)"); ax[r, 0].set_ylabel("predicted (USD)"); ax[r, 0].set_title(f"{name}: predicted vs actual")
    ax[r, 1].scatter(p, y_va - p, s=3, alpha=.3); ax[r, 1].axhline(0, color="k", ls="--")
    ax[r, 1].set_xlabel("predicted (USD)"); ax[r, 1].set_ylabel("residual = actual - predicted"); ax[r, 1].set_title(f"{name}: residuals")
savefig(fig, "q3_residuals")
va = X_va.copy(); va["actual"] = y_va; va["predicted"] = preds[best_name]; va["residual"] = va.actual - va.predicted
va["rooms_per_household"] = va.total_rooms / va.households; va["pop_per_household"] = va.population / va.households
top = va.reindex(va.residual.abs().sort_values(ascending=False).index).head(10)
save_table(top.reset_index().rename(columns={"index": "row_id"}), "q3_large_residuals", float_fmt="%.2f",
           caption=f"Ten largest absolute validation residuals ({best_name}).")
facts["residuals_at_cap"] = {"n_val_at_cap": int((y_va >= 500001).sum()),
                             "mean_residual_at_cap": float(va.residual[y_va >= 500001].mean()),
                             "mean_residual_below_cap": float(va.residual[y_va < 500001].mean())}

# one-off test evaluation of all frozen regression models (after every choice above)
test_rows = [{"model": n, **metr(y_te, m.predict(X_te))} for n, m in models.items()]
save_table(pd.DataFrame(test_rows), "q3_test_metrics", float_fmt="%.3f", caption="Regression: single final test-set evaluation (USD).")
save_json(facts, "q3_facts")
print(res.to_string()); print(poly.to_string()); print(coef.to_string()); print(pd.DataFrame(test_rows).to_string()); print(facts)

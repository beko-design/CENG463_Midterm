# CENG 463 – Take-Home Midterm: reproducible code

## Layout

```
data/        adult.csv (UCI Adult, 48,842 rows), housing.csv (California Housing, 20,640 rows)
src/         common.py        – data loading, fixed split, leakage-safe preprocessing, I/O helpers
             q1_data_leakage.py   – Q1: audit, stratified vs random split, leakage demonstration, protocol diagram
             q2_classifiers.py    – Q2: Dummy / Logistic Regression / Naive Bayes / k-NN, metrics, imbalance, errors
             q3_regression.py     – Q3: Dummy / OLS / Ridge / Lasso / tree / forest regression, curves, residuals
             q4_trees_ensembles.py – Q4: decision tree, random forest, AdaBoost, gradient boosting, importance
             q5_model_selection.py – Q5(a–d): CV comparison, robustness, paired bootstrap, multi-criteria choice;
                                     writes the frozen selection rule to results/q5_frozen_rule.json
             q5e_final_test.py    – Q5(e): the single final evaluation of the frozen candidates on the test split
             candidates.py        – the frozen Q5 candidate models (hyper-parameters read from Q2/Q4 output)
             nb_models.py         – Naive Bayes builders shared by Q2 and Q5
results/     tables/*.csv (full precision) and *.tex (LaTeX tabulars), figures/*.pdf|png, *.json, log_*.txt
report/      main.tex (LaTeX report) and the compiled PDF
run_all.py   runs Q1 → Q5 in the required order
```

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # Q1 → Q5(d); about 25–30 minutes on 2 CPU cores
cd src && python q5e_final_test.py   # Q5(e): run ONCE, after q5_frozen_rule.json exists
```

`requirements.txt` pins the exact versions used (scikit-learn 1.9.1 is required:
older versions lack `KBinsDiscretizer(quantile_method=...)`); `jinja2` is needed by
pandas for the LaTeX table export.

Environments used: Q1–Q4 on Linux, Python 3.13, 2 CPU cores (`results/environment.json`);
the final Q5 run and the test evaluation on Windows 11, Intel Core i5-12450H
(8 cores / 12 threads), 15.7 GB RAM, Python 3.13.5 with the pinned packages.

Every script can also be run on its own from `src/` (`python q3_regression.py`);
Q4 needs Q2's output and Q5 needs Q2 and Q4.
If `data/*.csv` are missing they are downloaded from the URLs in `src/common.py`.

## Protocol (fixed for all experiments)

* Random seed **42** everywhere (`common.SEED`).
* Adult: 52 exact duplicate rows removed → 48,790 rows; stratified split
  60/20/20 → train 29,274 / validation 9,758 / test 9,758.
* California Housing: random split 60/20/20 → 12,384 / 4,128 / 4,128.
* All imputation, scaling, encoding, binning and feature selection are fitted inside
  scikit-learn `Pipeline`s on training data only (on the training fold in CV).
* Hyper-parameters are chosen on the validation split (Macro-F1 for classification,
  RMSE for regression; Ridge/Lasso alpha by 5-fold CV on the training split).
* The classification test split is used once, by `q5e_final_test.py`, after the
  selection rule has been written to `results/q5_frozen_rule.json` by `q5_model_selection.py`.
  (The regression study of Q3 evaluates its own test split once at the end of `q3_regression.py`.)

## Build the report

```bash
cd report
python build_tables.py       # wraps results/tables/*.tex into captioned table floats
pdflatex main.tex && pdflatex main.tex   # or: tectonic main.tex
```

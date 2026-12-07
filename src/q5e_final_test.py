"""Question 5(e) - the single final evaluation on the untouched test split.

Run ONLY after q5_model_selection.py has written results/q5_frozen_rule.json.
All hyper-parameters and the selection rule are read from disk; nothing here
is tuned. Re-running it after changing any design choice in light of the test
numbers would turn the test split into a validation split.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score)

from candidates import build_candidates
from common import SEED, load_json, save_table, split_adult

X_tr, X_va, X_te, y_tr, y_va, y_te = split_adult()
X_dev, y_dev = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])
CANDIDATES, _, _ = build_candidates()
selected = load_json("q5_frozen_rule")["selected_model"]
mf1 = lambda y, p: f1_score(y, p, average="macro")

test_rows = []
for n, m in CANDIDATES.items():
    mm = clone(m).fit(X_dev, y_dev)
    prob = mm.predict_proba(X_te)[:, 1]; pred = (prob >= .5).astype(int)
    cm = confusion_matrix(y_te, pred)
    r = np.random.default_rng(SEED); bi = r.integers(0, len(y_te), size=(1000, len(y_te)))
    bf = [f1_score(y_te.values[i], pred[i], average="macro") for i in bi]
    test_rows.append({"model": n, "selected": n == selected, "accuracy": accuracy_score(y_te, pred),
                      "macro_f1": mf1(y_te, pred), "macro_f1_ci95": f"[{np.percentile(bf, 2.5):.4f}, {np.percentile(bf, 97.5):.4f}]",
                      "roc_auc": roc_auc_score(y_te, prob), "pr_auc": average_precision_score(y_te, prob),
                      "recall_<=50K": cm[0, 0] / cm[0].sum(), "recall_>50K": cm[1, 1] / cm[1].sum()})
test = pd.DataFrame(test_rows)
save_table(test, "q5_test", caption="Single final evaluation of all frozen candidates on the untouched test split "
                                    "(models refit on train+validation; 95% CI: 1,000 bootstrap resamples of test examples).")
print(test.to_string())

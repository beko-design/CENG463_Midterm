"""Reproduce every table and figure in results/ (about 25-30 min on 2 CPU cores).

Usage:  python run_all.py
Order matters: Q4 reads Q2's tuned parameters, Q5 reads Q2 and Q4.
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
RES = Path(__file__).resolve().parent / "results"
RES.mkdir(exist_ok=True)
for s in ["q1_data_leakage", "q2_classifiers", "q3_regression", "q4_trees_ensembles", "q5_model_selection",
          "q5e_final_test"]:
    print(f"=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, "-W", "ignore", f"{s}.py"], cwd=SRC, capture_output=True, text=True)
    (RES / f"log_{s}.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
    print(r.stdout[-2000:])
    if r.returncode != 0:
        print(r.stderr[-3000:]); sys.exit(r.returncode)
subprocess.run([sys.executable, "-c", "from common import environment, save_json; save_json(environment(), 'environment')"],
               cwd=SRC, check=True)
print("done")

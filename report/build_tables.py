"""Wrap every results/tables/*.tex tabular in a table float with its caption
and label, writing report/tables/<name>.tex (run after run_all.py)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)
caps = json.loads((TAB / "_captions.json").read_text())


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("<=", r"$\le$"), ("->", r"$\to$"), ("~", r"\~{}")]:
        s = s.replace(a, b)
    return s.replace(">", r"$>$").replace("$\\le$", "$\\le$")


for name, cap in caps.items():
    if name == "q4_decision_paths":
        df = pd.read_csv(TAB / f"{name}.csv")
        body = ["\\begin{tabular}{p{1.1cm}p{1.0cm}p{11.2cm}p{1.2cm}}", "\\toprule",
                "val row & true & decision path (depth-3 tree) & leaf share \\\\", "\\midrule"]
        for _, r in df.iterrows():
            body.append(f"{r.val_row} & {esc(r.true)} & \\scriptsize {esc(r.path)} & {r.leaf_share_of_val:.3f} \\\\")
        body += ["\\bottomrule", "\\end{tabular}"]
        inner = "\n".join(body)
    else:
        inner = f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n\\input{{../results/tables/{name}.tex}}\n\\end{{adjustbox}}"
    (OUT / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n\\scriptsize\n"
        f"\\caption{{{esc(cap)}}}\n\\label{{tab:{name}}}\n{inner}\n\\end{{table}}\n")
print(f"wrapped {len(caps)} tables")

"""Collect all results into results/tables/results_tables.xlsx and RESULTS.md."""
import re
from pathlib import Path
import pandas as pd

R, T = Path("results"), Path("results/tables")
M = ["v8", "v9", "v10", "v11", "v12", "v26"]
pc = {(m, s): pd.read_csv(R / f"per_class/{m}_{s}_per_class.csv").set_index("class") for m in M for s in ("full", "clean")}

def overall(path):
    d = pd.read_csv(path)
    cols = ["model", "mAP50_full", "mAP50_clean", "d_mAP50", "mAP50-95_full", "mAP50-95_clean", "d_mAP50-95",
            "P_full", "P_clean", "R_full", "R_clean"]
    return d[cols]

def per_class(metric, split):
    t = pd.DataFrame({"instances": pc[("v8", split)]["instances"]})
    for m in M:
        t[m] = pc[(m, split)][metric]
    t["mean"] = t[M].mean(axis=1)
    return t.sort_values("mean", ascending=False).reset_index()

# Top-k classes: ranked by mean accuracy over all six models on the full test set (does not favour one model)
rank = list(per_class("accuracy", "full")["class"])
rows = []
for name, classes in (("top15", rank[:15]), ("top20", rank[:20]), ("all31", rank)):
    for m in M:
        row = {"subset": name, "model": m}
        for metric in ("AP50", "AP50-95"):
            f, c = (pc[(m, s)].loc[classes, metric].fillna(0).mean() for s in ("full", "clean"))
            key = "m" + metric
            row.update({f"{key}_full": f, f"{key}_clean": c, f"d_{key}": c - f})
        rows.append(row)

sheets = {"test_overall": overall(R / "test/sensitivity.csv"), "val_overall": overall(R / "val/val_sensitivity.csv"),
          "top15_top20_all": pd.DataFrame(rows)}
for split in ("clean", "full"):
    for metric in ("accuracy", "AP50", "AP50-95"):
        sheets[f"class_{metric}_{split}"] = per_class(metric, split)

with pd.ExcelWriter(T / "results_tables.xlsx") as w:
    for name, d in sheets.items():
        d.round(3).to_excel(w, sheet_name=name, index=False)
        d.round(4).to_csv(T / f"{name}.csv", index=False)

def md(d):
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in d.itertuples(index=False, name=None)]
    return "\n".join(lines)

out = ["# Results", "", "Clean = images identical to a train (or, for test, train/val) frame removed.",
       "Accuracy = normalized confusion-matrix diagonal at confidence 0.25.", ""]
for title, key in (("Leakage, test split", "test/summary.txt"), ("Leakage, validation split", "val/summary_val.txt")):
    out += [f"## {title}", "```", (R / key).read_text().strip(), "```", ""]
for name, d in sheets.items():
    out += [f"## {name}", md(d), ""]
(T / "RESULTS.md").write_text("\n".join(out))
print("tables written to", T)

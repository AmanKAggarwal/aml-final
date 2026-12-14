"""Stopping-reason error analysis: Midterm vs. Midterm + molecule features (saved predictions from run_admet.py).

Failed trials (label 0) with a stopping reason; error = predicted success (p >= 0.5).
official: val trials, reasons from stopping_reason_val.csv (as in Part 1 Q3).
forward : 2011-2013 train+val trials, reasons from stopping_reason_train/val.csv (labels used only to score).
"""
import numpy as np
import pandas as pd

D = "../cs-5785-final-2026-part-1"
REASONS = ["Safety", "Funding", "Efficacy", "Recruitment", "Other"]
MODELS = {"Midterm": "Midterm", "+ fingerprints": "+ fingerprints (SVD 16)", "+ all molecule": "+ all molecule features (NaN)"}

preds = pd.read_csv("results/admet_preds.csv")
reasons = pd.concat([pd.read_csv(f"{D}/stopping_reason_train.csv"), pd.read_csv(f"{D}/stopping_reason_val.csv")])
assert reasons.ID.is_unique
smiles = pd.concat([pd.read_csv(f"{D}/outcome_{s}.csv", usecols=["ID", "phase", "drug_smiles"]) for s in ["train", "val"]])
df = preds.merge(reasons, on="ID", how="left").merge(smiles, on="ID", how="left")
df["annotated"] = df[REASONS].notna().all(axis=1)

rows = []
for scheme, g in df.groupby("scheme", sort=False):
    fail = g[g.label == 0]
    groups = {r: fail[fail[r] == 1] for r in REASONS}
    groups["Any reason"] = fail[fail.annotated]
    groups["Failed, no reason"] = fail[~fail.annotated]
    groups["All failed"] = fail
    groups["All succeeded (missed)"] = g[g.label == 1]
    for name, s in groups.items():
        has = s.drug_smiles.notna()
        row = {"scheme": scheme, "group": name, "n": len(s), "with molecule": int(has.sum())}
        for short, col in MODELS.items():
            wrong = (s[col] < 0.5) if name.startswith("All succeeded") else (s[col] >= 0.5)
            row[short] = int(wrong.sum())
            row[short + " (with mol)"] = int(wrong[has].sum())
            row[short + " mean p"] = s[col].mean()
        rows.append(row)
out = pd.DataFrame(rows)
out.to_csv("results/reason_errors.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))

# trials whose call changed (failed trials with a reason)
for scheme, g in df.groupby("scheme", sort=False):
    a = g[g.annotated & (g.label == 0)]
    fixed = a[(a["Midterm"] >= .5) & (a["+ fingerprints (SVD 16)"] < .5)]
    broke = a[(a["Midterm"] < .5) & (a["+ fingerprints (SVD 16)"] >= .5)]
    print(scheme, "annotated failures: fixed", len(fixed), "broken", len(broke),
          "| fixed reasons", fixed[REASONS].sum().to_dict(), "| broken reasons", broke[REASONS].sum().to_dict())

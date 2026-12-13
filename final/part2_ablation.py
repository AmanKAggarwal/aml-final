"""Ablation: Midterm model + ICD-prefix and drug-knowledge blocks.

Two evaluations for every configuration:
  * official: fit on outcome_train, score on outcome_val (both 1993-2013, same year mix)
  * forward : fit on training trials that started <= 2010, score on train+val trials from 2011-2013.
              The Kaggle test set is entirely 2014-2021, so this checks the gain survives a time shift.

Run from final/:  ../.venv/bin/python part2_ablation.py   -> results/ablation_blocks.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

import part2_features as pf

DRUG = {"targets": 1.0, "actions": 1.0, "pathways": 1.0, "drug_names": 1.0}
CONFIGS = {
    "Midterm (text)": {"text": 1.0},
    "+ ICD prefixes": {"text": 1.0, "icd_prefix": 1.0},
    "+ drug knowledge": {"text": 1.0, **DRUG},
    "+ both": {"text": 1.0, "icd_prefix": 1.0, **DRUG},
    "+ both, new blocks x0.5": {"text": 1.0, "icd_prefix": 0.5, **{k: 0.5 for k in DRUG}},
}


def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any())


def main(n_seeds=1, out="results/ablation_blocks.csv"):
    frame = pf.load_frame("../data/part1")
    y, split, year = frame["label"].values, frame["split"].values, frame["start_year"].values
    schemes = {
        "official": (np.flatnonzero(split == "train"), np.flatnonzero(split == "val")),
        "forward": (np.flatnonzero((split == "train") & (year <= 2010)),
                    np.flatnonzero(np.isin(split, ["train", "val"]) & (year >= 2011))),
    }
    rows = []
    for scheme, (fit_rows, eval_rows) in schemes.items():
        print(f"{scheme}: fit {len(fit_rows)}, eval {len(eval_rows)}", flush=True)
        for name, blocks in CONFIGS.items():
            t = time.time()
            preds = pf.predict(frame, blocks, n_seeds=n_seeds, fit_rows=fit_rows, eval_rows=eval_rows)
            yt = y[eval_rows]
            for model, p in preds.items():
                rows.append({"scheme": scheme, "config": name, "model": model, "log_loss": log_loss(yt, p),
                             "roc_auc": roc_auc_score(yt, p), "ece": ece(yt, p)})
            b = rows[-3]
            print(f"  {name:28s} blend logloss {b['log_loss']:.4f}  auc {b['roc_auc']:.4f}  ece {b['ece']:.3f}"
                  f"  ({time.time() - t:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main(n_seeds=int(sys.argv[1]) if len(sys.argv) > 1 else 1)

"""Follow-up to part2_ablation.py: the new blocks hurt at weight 1.0 and 0.5, so
  step 1: sweep small block weights (and C) in the logistic regression only, and
  step 2: blend that regression with the *unchanged* Midterm boosting (text-only SVD), so the
          new blocks no longer take SVD components away from the criteria text.
Same two evaluations as the ablation (official train->val, forward <=2010 -> 2011-2013).

Run from final/:  ../.venv/bin/python part2_sweep.py   -> results/sweep_lr.csv, results/sweep_blend.csv
"""
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

import midterm_model as mm
import part2_features as pf
from part2_ablation import ece

BLOCKS = ["text", "icd_prefix", "targets", "actions", "pathways", "drug_names"]
DRUG = ["targets", "actions", "pathways", "drug_names"]
N_JOBS = 4  # ~3 GB RAM on this machine


def schemes(frame):
    split, year = frame["split"].values, frame["start_year"].values
    return {"official": (np.flatnonzero(split == "train"), np.flatnonzero(split == "val")),
            "forward": (np.flatnonzero((split == "train") & (year <= 2010)),
                        np.flatnonzero(np.isin(split, ["train", "val"]) & (year >= 2011)))}


def fit_lr(mats, extra_fit, extra_eval, y_fit, weights, C):
    names = [n for n in BLOCKS if weights.get(n, 0) > 0]
    X_fit = hstack([mats[n][0] * weights[n] for n in names] + [csr_matrix(extra_fit)]).tocsr()
    X_eval = hstack([mats[n][1] * weights[n] for n in names] + [csr_matrix(extra_eval)]).tocsr()
    return LogisticRegression(C=C, max_iter=5000).fit(X_fit, y_fit).predict_proba(X_eval)[:, 1]


def configs():
    out = [("Midterm (text)", {"text": 1.0}, C) for C in (1.0, 2.0, 4.0)]
    for w in (0.1, 0.2, 0.3):
        out.append((f"+ ICD prefixes x{w}", {"text": 1.0, "icd_prefix": w}, 2.0))
        out.append((f"+ drug knowledge x{w}", {"text": 1.0, **{k: w for k in DRUG}}, 2.0))
        out.append((f"+ both x{w}", {"text": 1.0, "icd_prefix": w, **{k: w for k in DRUG}}, 2.0))
    for w in (0.1, 0.2):
        for C in (1.0, 4.0):
            out.append((f"+ both x{w}", {"text": 1.0, "icd_prefix": w, **{k: w for k in DRUG}}, C))
    return out


def score(y, p):
    return {"log_loss": log_loss(y, p), "roc_auc": roc_auc_score(y, p), "ece": ece(y, p)}


def main():
    frame = pf.load_frame("../data/part1")
    y = frame["label"].values
    onehot, has_drug = frame.attrs["category_onehot"], frame.attrs["has_drug"]
    lr_rows, blend_rows = [], []
    for scheme, (fit_rows, eval_rows) in schemes(frame).items():
        t = time.time()
        mats = {n: pf.block_matrices(frame, {n: 1.0}, fit_rows, eval_rows) for n in BLOCKS}
        cfgs = configs()

        def extras(weights):  # the exact Midterm regression has no has-drug flag
            e = onehot if set(weights) == {"text"} else np.hstack([onehot, has_drug])
            return e[fit_rows], e[eval_rows]

        preds = Parallel(n_jobs=N_JOBS)(delayed(fit_lr)(mats, *extras(w), y[fit_rows], w, C) for _, w, C in cfgs)
        yt = y[eval_rows]
        for (name, w, C), p in zip(cfgs, preds):
            lr_rows.append({"scheme": scheme, "config": name, "C": C, **score(yt, p)})
        print(f"{scheme}: {len(cfgs)} regressions in {time.time() - t:.0f}s", flush=True)

        # Step 2: Midterm boosting (text-only SVD, 5 seeds) is fixed; only the regression changes.
        t = time.time()
        boost = np.mean([pf.boosting(frame, {"text": 1.0}, fit_rows, eval_rows, seed=s) for s in range(5)], axis=0)
        print(f"{scheme}: boosting in {time.time() - t:.0f}s", flush=True)
        table = pd.DataFrame(lr_rows)
        table = table[table.scheme == scheme]
        best = table[table.config != "Midterm (text)"].nsmallest(3, "log_loss")
        picks = [("Midterm (text)", 2.0)] + list(zip(best.config, best.C))
        for name, C in picks:
            i = next(k for k, (n, _, c) in enumerate(cfgs) if n == name and c == C)
            blend = mm.logit_average(preds[i], boost, 0.7)
            blend_rows.append({"scheme": scheme, "config": name, "C": C, **score(yt, blend)})

    os.makedirs("results", exist_ok=True)
    lr, blend = pd.DataFrame(lr_rows), pd.DataFrame(blend_rows)
    lr.to_csv("results/sweep_lr.csv", index=False)
    blend.to_csv("results/sweep_blend.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nStep 1, regression only:\n", lr.round(4).to_string(index=False))
    print("\nStep 2, blend with unchanged Midterm boosting:\n", blend.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Historical success-rate features (target encoding) for the boosted trees.

For each key a trial has (ICD letter / 3-character stem / full code, drug target, pathway, action, drug name)
we compute the smoothed success rate of the *other* training trials that share it:
    rate = (successes + M * prior) / (n + M)
and summarize each key type per trial as mean / max / min rate plus log(1 + largest count).
Disease stems also get a phase-specific rate. Trials without a key type get NaN (the trees handle it).

Leakage control: on the fit rows the rates are out-of-fold (5 folds grouped by trial_id, because the same
trial can appear once per phase); eval rows use rates from all fit rows.
This is the bag-of-words analogue of HINT's disease-risk module.

Run from final/:  ../.venv/bin/python part2_rates.py   -> results/rates_ablation.csv
"""
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

import midterm_model as mm
import part2_features as pf
from part2_ablation import ece
from part2_sweep import schemes

M = 10.0          # smoothing strength: pseudo-trials at the prior rate
N_FOLDS = 5
N_SEEDS = 3

DISEASE_KEYS = ["icd_letter", "icd_stem", "icd_code"]
DRUG_KEYS = ["targets", "pathways", "actions", "drug_names"]
PHASE_KEYS = ["icd_stem"]  # also encoded within phase


def trial_keys(frame):
    """Per key type, a list (one entry per trial) of the trial's distinct key values."""
    keys = {k: [] for k in DISEASE_KEYS + DRUG_KEYS}
    for tokens in frame["block_icd_prefix"]:
        codes = [t[5:] for t in tokens.split()]
        keys["icd_letter"].append(sorted({c for c in codes if len(c) == 1}))
        keys["icd_stem"].append(sorted({c for c in codes if len(c) > 1 and "." not in c}))
        keys["icd_code"].append(sorted({c for c in codes if "." in c}))
    for k in DRUG_KEYS:
        keys[k] = [t.split() for t in frame[f"block_{k}"]]
    return keys


def _counts(key_lists, y, rows):
    n, s = defaultdict(float), defaultdict(float)
    for r in rows:
        for v in key_lists[r]:
            n[v] += 1
            s[v] += y[r]
    return n, s


def _summaries(key_lists, rows, n, s, prior):
    out = np.full((len(rows), 4), np.nan)
    for i, r in enumerate(rows):
        vals = key_lists[r]
        if not vals:
            continue
        counts = np.array([n.get(v, 0.0) for v in vals])
        rates = (np.array([s.get(v, 0.0) for v in vals]) + M * prior) / (counts + M)
        out[i] = [rates.mean(), rates.max(), rates.min(), np.log1p(counts.max())]
    return out


def encode(key_lists, y, fit_rows, eval_rows, groups):
    """(fit features out-of-fold, eval features from all fit rows), 4 columns each."""
    prior = y[fit_rows].mean()
    fit_out = np.full((len(fit_rows), 4), np.nan)
    for tr, va in GroupKFold(N_FOLDS).split(fit_rows, groups=groups[fit_rows]):
        n, s = _counts(key_lists, y, fit_rows[tr])
        fit_out[va] = _summaries(key_lists, fit_rows[va], n, s, y[fit_rows[tr]].mean())
    n, s = _counts(key_lists, y, fit_rows)
    return fit_out, _summaries(key_lists, eval_rows, n, s, prior)


def rate_features(frame, keys, fit_rows, eval_rows, families):
    """Stack the encodings of the requested key types (and phase-specific disease stems)."""
    y, groups, phase = frame["label"].values, frame["trial_id"].values, frame["phase"].values
    fit_parts, eval_parts = [], []
    for k in families:
        f, e = encode(keys[k], y, fit_rows, eval_rows, groups)
        fit_parts.append(f)
        eval_parts.append(e)
        if k in PHASE_KEYS:  # same key, but counted only among trials of the same phase
            phased = [[f"{phase[i]}|{v}" for v in vals] for i, vals in enumerate(keys[k])]
            f, e = encode(phased, y, fit_rows, eval_rows, groups)
            fit_parts.append(f)
            eval_parts.append(e)
    return np.hstack(fit_parts), np.hstack(eval_parts)


def _hgb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=40,
                                          max_features=0.5, random_state=seed)


def score(y, p):
    return {"log_loss": log_loss(y, p), "roc_auc": roc_auc_score(y, p), "ece": ece(y, p)}


VARIANTS = {"Midterm trees": [], "+ disease rates": DISEASE_KEYS, "+ drug rates": DRUG_KEYS,
            "+ all rates": DISEASE_KEYS + DRUG_KEYS}


def main():
    frame = pf.load_frame("../data/part1")
    y, keys = frame["label"].values, trial_keys(frame)
    feats_all = frame.attrs["boost_features"][:, :-1]  # Midterm boosting features (no has-drug flag)
    rows = []
    for scheme, (fit_rows, eval_rows) in schemes(frame).items():
        t = time.time()
        yt = y[eval_rows]
        X_fit, X_eval = pf.block_matrices(frame, {"text": 1.0}, fit_rows, eval_rows)
        onehot = frame.attrs["category_onehot"]
        lr = LogisticRegression(C=2.0, max_iter=5000).fit(
            hstack([X_fit, csr_matrix(onehot[fit_rows])]).tocsr(), y[fit_rows]).predict_proba(
            hstack([X_eval, csr_matrix(onehot[eval_rows])]).tocsr())[:, 1]
        rates = {name: rate_features(frame, keys, fit_rows, eval_rows, fam) if fam else
                 (np.empty((len(fit_rows), 0)), np.empty((len(eval_rows), 0))) for name, fam in VARIANTS.items()}
        preds = defaultdict(list)
        for seed in range(N_SEEDS):
            svd = TruncatedSVD(100, random_state=seed)
            Z_fit, Z_eval = svd.fit_transform(X_fit), svd.transform(X_eval)
            for name, (r_fit, r_eval) in rates.items():
                A = np.hstack([Z_fit, feats_all[fit_rows], r_fit])
                B = np.hstack([Z_eval, feats_all[eval_rows], r_eval])
                preds[name].append(_hgb(seed).fit(A, y[fit_rows]).predict_proba(B)[:, 1])
        for name, ps in preds.items():
            hgb = np.mean(ps, axis=0)
            rows.append({"scheme": scheme, "variant": name, "model": "trees", **score(yt, hgb)})
            rows.append({"scheme": scheme, "variant": name, "model": "blend", **score(yt, mm.logit_average(lr, hgb, 0.7))})
        print(f"{scheme}: done in {time.time() - t:.0f}s", flush=True)
    os.makedirs("results", exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv("results/rates_ablation.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

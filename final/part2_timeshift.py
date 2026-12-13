"""Time-shift analysis: success rates rise ~10-17%/yr in odds, and the Kaggle test set is 2014-2021.

Backtests: for each cutoff c, fit on train+val trials that started <= c, score trials from c+1..c+3.
Corrections compared (all on top of the Midterm blend: 0.7 TF-IDF regression + 0.3 boosting, 3 seeds):
  none        -- Midterm as is
  trend       -- label-shift correction: per phase, fit logit(success) ~ year on the fit rows (years >= 2000),
                 extrapolate to each trial's own start year, and add logit(trend(year)) - logit(fit rate) to the
                 model's logit
  trend x0.5  -- the same shift at half strength (hedge against the trend flattening)
  year feat   -- start year as a feature in the regression (the regression learns the trend; trees unchanged)
  recency     -- sample weights exp((year - c) / 4) in both models
  oracle      -- per-phase shift to the true eval success rate (upper bound; not usable on test)

Run from final/:  ../.venv/bin/python part2_timeshift.py   -> results/timeshift_backtest.csv
"""
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression

import midterm_model as mm
import part2_features as pf
from part2_rates import _hgb, score

CUTOFFS = [2007, 2009, 2010]
HORIZON = 3
N_SEEDS = 3
TAU = 4.0
PHASES = ["I", "II", "III"]


def trend_shift(phase, year, y, fit_rows, eval_rows, strength=1.0):
    """Per-row logit shift: logit(phase trend at the row's year) - logit(phase rate on the fit rows)."""
    shift = np.zeros(len(eval_rows))
    for ph in PHASES:
        f = fit_rows[(phase[fit_rows] == ph) & (year[fit_rows] >= 2000)]
        e = phase[eval_rows] == ph
        trend = LogisticRegression(C=1e6).fit(year[f, None] - 2010, y[f])
        rate_fit = y[fit_rows[phase[fit_rows] == ph]].mean()
        shift[e] = logit(trend.predict_proba(year[eval_rows][e, None] - 2010)[:, 1]) - logit(rate_fit)
    return strength * shift


def oracle_shift(phase, y, fit_rows, eval_rows, p):
    """Per-phase constant shift that makes the mean prediction match the true eval rate (upper bound)."""
    shift = np.zeros(len(eval_rows))
    for ph in PHASES:
        e = phase[eval_rows] == ph
        target, lo, hi = y[eval_rows][e].mean(), -3.0, 3.0
        for _ in range(50):  # bisection on the shift
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if expit(logit(p[e]) + mid).mean() < target else (lo, mid)
        shift[e] = (lo + hi) / 2
    return shift


def fit_lr(X_fit, X_eval, y_fit, weights=None, C=2.0):
    return LogisticRegression(C=C, max_iter=5000).fit(X_fit, y_fit, sample_weight=weights).predict_proba(X_eval)[:, 1]


def main():
    frame = pf.load_frame("../data/part1")
    y, phase = frame["label"].values, frame["phase"].values
    year, split = frame["start_year"].values.astype(float), frame["split"].values
    onehot, feats = frame.attrs["category_onehot"], frame.attrs["boost_features"][:, :-1]
    labeled = np.isin(split, ["train", "val"])
    rows, calib = [], []
    for c in CUTOFFS:
        t = time.time()
        fit_rows = np.flatnonzero(labeled & (year <= c))
        eval_rows = np.flatnonzero(labeled & (year > c) & (year <= c + HORIZON))
        X_fit, X_eval = pf.block_matrices(frame, {"text": 1.0}, fit_rows, eval_rows)
        base_fit = hstack([X_fit, csr_matrix(onehot[fit_rows])]).tocsr()
        base_eval = hstack([X_eval, csr_matrix(onehot[eval_rows])]).tocsr()
        yr = lambda r: csr_matrix(((year[r] - 2005) / 5)[:, None])
        w = np.exp((year[fit_rows] - c) / TAU)
        lr_base, lr_year, lr_recent = Parallel(n_jobs=3)([
            delayed(fit_lr)(base_fit, base_eval, y[fit_rows]),
            delayed(fit_lr)(hstack([base_fit, yr(fit_rows)]).tocsr(), hstack([base_eval, yr(eval_rows)]).tocsr(), y[fit_rows]),
            delayed(fit_lr)(base_fit, base_eval, y[fit_rows], w)])
        hgb_base, hgb_recent = [], []
        for seed in range(N_SEEDS):
            svd = TruncatedSVD(100, random_state=seed)
            A = np.hstack([svd.fit_transform(X_fit), feats[fit_rows]])
            B = np.hstack([svd.transform(X_eval), feats[eval_rows]])
            hgb_base.append(_hgb(seed).fit(A, y[fit_rows]).predict_proba(B)[:, 1])
            hgb_recent.append(_hgb(seed).fit(A, y[fit_rows], sample_weight=w).predict_proba(B)[:, 1])
        hgb_base, hgb_recent = np.mean(hgb_base, 0), np.mean(hgb_recent, 0)

        base = mm.logit_average(lr_base, hgb_base, 0.7)
        shift = trend_shift(phase, year, y, fit_rows, eval_rows)
        preds = {
            "none": base,
            "trend": expit(logit(base) + shift),
            "trend x0.5": expit(logit(base) + 0.5 * shift),
            "year feat": mm.logit_average(lr_year, hgb_base, 0.7),
            "recency": mm.logit_average(lr_recent, hgb_recent, 0.7),
            "oracle": expit(logit(base) + oracle_shift(phase, y, fit_rows, eval_rows, base)),
        }
        yt = y[eval_rows]
        for name, p in preds.items():
            rows.append({"cutoff": c, "correction": name, "n_eval": len(eval_rows), **score(yt, p)})
            for ph in PHASES:
                e = phase[eval_rows] == ph
                calib.append({"cutoff": c, "correction": name, "phase": ph, "mean_pred": p[e].mean(),
                              "actual": yt[e].mean(), "n": int(e.sum())})
        print(f"cutoff {c}: fit {len(fit_rows)}, eval {len(eval_rows)}, {time.time() - t:.0f}s", flush=True)

    os.makedirs("results", exist_ok=True)
    res, cal = pd.DataFrame(rows), pd.DataFrame(calib)
    res.to_csv("results/timeshift_backtest.csv", index=False)
    cal.to_csv("results/timeshift_calibration.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.pivot_table(index="correction", columns="cutoff", values="log_loss", sort=False)
          .assign(mean=lambda d: d.mean(axis=1)).round(4))
    print(res.pivot_table(index="correction", columns="cutoff", values="roc_auc", sort=False).round(4))
    print(cal[cal.correction.isin(["none", "trend"])].pivot_table(
        index=["correction", "phase"], columns="cutoff", values=["mean_pred", "actual"], sort=False).round(3))


if __name__ == "__main__":
    main()

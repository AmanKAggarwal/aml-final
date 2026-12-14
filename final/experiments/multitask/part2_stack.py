"""Learned blend weights for B's components (lr, trees+, mlp) instead of hand-picked 0.7/0.3 then 0.2.
Weights are fit on one split's predictions and scored on the other split (cross-split check),
so no split scores itself. Logistic regression on component logits (with intercept).
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import midterm_model as mm, part2_features as pf
from part2_embed_eval import load_embeddings
from part2_final import components
from part2_sweep import schemes

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
frame = pf.load_frame("../data/part1"); E = load_embeddings(frame); y = frame["label"].values
comp = {}
for s, (f, e) in schemes(frame).items():
    c = components(frame, E, f, e)
    comp[s] = (np.column_stack([lg(c["lr"]), lg(c["trees+"]), lg(c["mlp"])]), y[e])
for fit_s, ev_s in [("forward", "official"), ("official", "forward")]:
    X, yy = comp[fit_s]; Xe, ye = comp[ev_s]
    for C, name in [(1e6, "free (with intercept)"), (1e6, "no intercept")]:
        m = LogisticRegression(C=C, fit_intercept=name.startswith("free")).fit(X, yy)
        b = Xe @ np.array([0.7 * 0.8, 0.3 * 0.8, 0.2])
        print(f"weights fit on {fit_s:8s} {name:22s} coef={np.round(m.coef_[0], 3)} int={np.round(m.intercept_, 3)} "
              f"-> {ev_s}: learned {log_loss(ye, m.predict_proba(Xe)[:, 1]):.4f} vs B {log_loss(ye, 1 / (1 + np.exp(-b))):.4f}")

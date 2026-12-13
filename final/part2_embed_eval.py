"""Evaluate PubMedBERT trial embeddings (from part2_embed.py) against and alongside the Midterm model.

Models, each on both evaluations (official train->val; forward <=2010 -> 2011-2013):
  Midterm blend              0.7 TF-IDF regression + 0.3 boosting (3 seeds)
  emb LR                     logistic regression on standardized [inclusion, exclusion, diseases, drugs] + phase
  emb MLP                    PyTorch MLP on the same inputs (GPU), 5 seeds, early stopping on a grouped 10% split
  TF-IDF + emb LR            the Midterm regression with the embeddings appended as a dense block (x weight)
  trees + emb PCA            Midterm boosting with 32 PCA components of the embeddings appended
  Midterm + emb MLP (w)      logit average of the Midterm blend and emb MLP, emb weight w in {0.2, 0.3, 0.4}

Run from final/:  ../.venv/bin/python part2_embed_eval.py   -> results/embed_eval.csv
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import midterm_model as mm
import part2_features as pf
from part2_rates import _hgb, score
from part2_sweep import schemes

EMB = "../data/embeddings"
PARTS = ["inclusion", "exclusion", "diseases", "drugs"]
N_SEEDS = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_embeddings(frame):
    ids = np.load(f"{EMB}/ids.npy")
    assert (ids == frame["ID"].values.astype(str)).all(), "embedding rows out of order"
    return np.hstack([np.load(f"{EMB}/{p}.npy") for p in PARTS]).astype(np.float32)


def mlp_predict(X_fit, y_fit, X_eval, groups, seed, hidden=256, dropout=0.3, wd=1e-3, lr=1e-3, epochs=60):
    torch.manual_seed(seed)
    tr, va = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(X_fit, groups=groups))
    to = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    Xt, yt, Xv, yv, Xe = to(X_fit[tr]), to(y_fit[tr]), to(X_fit[va]), to(y_fit[va]), to(X_eval)
    net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(X_fit.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 1)).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, best_state, patience = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xt), device=DEVICE).split(128):
            opt.zero_grad()
            loss_fn(net(Xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(Xv).squeeze(1), yv).item()
        if v < best - 1e-4:
            best, best_state, patience = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 6:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xe).squeeze(1)).cpu().numpy()


def main():
    frame = pf.load_frame("../data/part1")
    y, groups = frame["label"].values, frame["trial_id"].values
    onehot, feats = frame.attrs["category_onehot"], frame.attrs["boost_features"][:, :-1]
    phase_flags = onehot / 10.0
    E = load_embeddings(frame)
    rows = []
    for scheme, (fit_rows, eval_rows) in schemes(frame).items():
        t = time.time()
        yt = y[eval_rows]
        scaler = StandardScaler().fit(E[fit_rows])
        Ef = np.hstack([scaler.transform(E[fit_rows]), phase_flags[fit_rows]]).astype(np.float32)
        Ee = np.hstack([scaler.transform(E[eval_rows]), phase_flags[eval_rows]]).astype(np.float32)
        preds = {}

        # Midterm regression and TF-IDF + embedding regressions
        X_fit, X_eval = pf.block_matrices(frame, {"text": 1.0}, fit_rows, eval_rows)
        base_fit = hstack([X_fit, csr_matrix(onehot[fit_rows])]).tocsr()
        base_eval = hstack([X_eval, csr_matrix(onehot[eval_rows])]).tocsr()
        lr_mid = LogisticRegression(C=2.0, max_iter=5000).fit(base_fit, y[fit_rows]).predict_proba(base_eval)[:, 1]
        for w in (0.02, 0.05):
            A = hstack([base_fit, csr_matrix(Ef[:, :-3] * w)]).tocsr()
            B = hstack([base_eval, csr_matrix(Ee[:, :-3] * w)]).tocsr()
            preds[f"TF-IDF + emb LR (x{w})"] = LogisticRegression(C=2.0, max_iter=5000).fit(A, y[fit_rows]).predict_proba(B)[:, 1]
        print(f"  {scheme}: regressions {time.time() - t:.0f}s", flush=True)

        # Midterm trees, and trees + 32 PCA components of the embeddings
        pca = PCA(32, random_state=0).fit(Ef[:, :-3])
        Pf, Pe = pca.transform(Ef[:, :-3]), pca.transform(Ee[:, :-3])
        hgb_mid, hgb_emb = [], []
        for seed in range(N_SEEDS):
            svd = TruncatedSVD(100, random_state=seed)
            A = np.hstack([svd.fit_transform(X_fit), feats[fit_rows]])
            B = np.hstack([svd.transform(X_eval), feats[eval_rows]])
            hgb_mid.append(_hgb(seed).fit(A, y[fit_rows]).predict_proba(B)[:, 1])
            hgb_emb.append(_hgb(seed).fit(np.hstack([A, Pf]), y[fit_rows]).predict_proba(np.hstack([B, Pe]))[:, 1])
        hgb_mid, hgb_emb = np.mean(hgb_mid, 0), np.mean(hgb_emb, 0)
        midterm = mm.logit_average(lr_mid, hgb_mid, 0.7)
        preds = {"Midterm blend": midterm, "Midterm regression": lr_mid, "Midterm trees": hgb_mid,
                 "trees + emb PCA": hgb_emb, "Midterm LR + (trees + emb PCA)": mm.logit_average(lr_mid, hgb_emb, 0.7),
                 **preds}
        print(f"  {scheme}: trees {time.time() - t:.0f}s", flush=True)

        # Embedding-only models
        for C in (0.01, 0.05):
            preds[f"emb LR (C={C})"] = LogisticRegression(C=C, max_iter=5000).fit(Ef, y[fit_rows]).predict_proba(Ee)[:, 1]
        mlp = np.mean([mlp_predict(Ef, y[fit_rows].astype(np.float32), Ee, groups[fit_rows], s) for s in range(5)], 0)
        preds["emb MLP"] = mlp
        for w in (0.2, 0.3, 0.4):
            preds[f"Midterm + emb MLP (w={w})"] = mm.logit_average(midterm, mlp, 1 - w)
        print(f"  {scheme}: all done {time.time() - t:.0f}s", flush=True)

        for name, p in preds.items():
            rows.append({"scheme": scheme, "model": name, **score(yt, p)})

    os.makedirs("results", exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv("results/embed_eval.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.pivot_table(index="model", columns="scheme", values=["log_loss", "roc_auc"], sort=False).round(4))


if __name__ == "__main__":
    main()

"""Improved PyTorch MLPs on the PubMedBERT embeddings, compared in place of B's MLP.

Inputs (standardized on the fit rows):
  inclusion, exclusion, diseases, drugs   4 x 768 PubMedBERT embeddings (part2_embed.py)
  tfidf                                   100 TF-IDF SVD components + Midterm count features
  phase                                   one-hot phase (I, II, III)
Architectures:
  flat            one MLP on the concatenated inputs (the MLP in candidate B when inputs = embeddings only)
  parts           a small encoder per input part (Linear -> GELU -> dropout), concatenated with the phase
                  one-hot, then a shared head. Loosely mirrors HINT's per-component encoders.
  parts+heads     the same, with a separate output unit per phase
Each config: 5 seeds, AdamW, early stopping on a grouped (trial_id) 10% split of the fit rows.
Each MLP is scored alone and inside the blend 0.8 x A + 0.2 x MLP (A = Midterm LR + embedding trees, read
from results/final_preds_*.csv / final_test_preds.csv written by part2_final.py). Bootstrap is against B.

Run from final/ (after part2_final.py):  ../.venv/bin/python part2_mlp.py
  -> results/mlp_scores.csv, results/mlp_bootstrap.csv, results/mlp_test_preds.csv
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import midterm_model as mm
import part2_features as pf
from part2_embed_eval import EMB, PARTS
from part2_final import bootstrap
from part2_rates import score
from part2_sweep import schemes

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SEEDS = 5
A_COL, B_COL = "Midterm LR + emb trees", "Midterm LR + emb trees + MLP 0.2"

CONFIGS = {
    "flat, emb (~ B's MLP)": dict(arch="flat", inputs=PARTS, hidden=256, dropout=0.3),
    "flat, emb + tfidf": dict(arch="flat", inputs=PARTS + ["tfidf"], hidden=256, dropout=0.3),
    "parts, emb": dict(arch="parts", inputs=PARTS, enc=64, dropout=0.3),
    "parts, emb + tfidf": dict(arch="parts", inputs=PARTS + ["tfidf"], enc=64, dropout=0.3),
    "parts, emb + tfidf, drop 0.5": dict(arch="parts", inputs=PARTS + ["tfidf"], enc=64, dropout=0.5),
    "parts, emb + tfidf, enc 32": dict(arch="parts", inputs=PARTS + ["tfidf"], enc=32, dropout=0.3),
    "parts, emb + tfidf, enc 128": dict(arch="parts", inputs=PARTS + ["tfidf"], enc=128, dropout=0.3),
    "parts+heads, emb + tfidf": dict(arch="parts", inputs=PARTS + ["tfidf"], enc=64, dropout=0.3, phase_heads=True),
}


class Net(nn.Module):
    def __init__(self, dims, arch, hidden=256, enc=64, dropout=0.3, phase_heads=False):
        super().__init__()
        self.arch, self.phase_heads = arch, phase_heads
        out = 3 if phase_heads else 1
        if arch == "flat":
            self.body = nn.Sequential(nn.Dropout(0.1), nn.Linear(sum(dims.values()) + 3, hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, out))
        else:
            self.enc = nn.ModuleDict({k: nn.Sequential(nn.Dropout(0.1), nn.Linear(d, enc), nn.GELU(), nn.Dropout(dropout))
                                      for k, d in dims.items()})
            self.head = nn.Sequential(nn.Linear(enc * len(dims) + 3, 128), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(128, out))

    def forward(self, xs, phase):
        if self.arch == "flat":
            z = self.body(torch.cat([xs[k] for k in sorted(xs)] + [phase], 1))
        else:
            z = self.head(torch.cat([self.enc[k](xs[k]) for k in sorted(xs)] + [phase], 1))
        return (z * phase).sum(1) if self.phase_heads else z.squeeze(1)


def train_predict(X_fit, P_fit, y_fit, X_eval, P_eval, groups, cfg, seed, epochs=100, patience=8):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(P_fit, groups=groups))
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    Xt, Xv = {k: t(v[tr]) for k, v in X_fit.items()}, {k: t(v[va]) for k, v in X_fit.items()}
    Xe = {k: t(v) for k, v in X_eval.items()}
    Pt, Pv, Pe, yt, yv = t(P_fit[tr]), t(P_fit[va]), t(P_eval), t(y_fit[tr]), t(y_fit[va])
    net = Net({k: v.shape[1] for k, v in X_fit.items()}, cfg["arch"], cfg.get("hidden", 256), cfg.get("enc", 64),
              cfg["dropout"], cfg.get("phase_heads", False)).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(yt), device=DEVICE).split(128):
            opt.zero_grad()
            loss_fn(net({k: v[idx] for k, v in Xt.items()}, Pt[idx]), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(Xv, Pv), yv).item()
        if v < best - 1e-4:
            best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xe, Pe)).cpu().numpy()


def inputs(frame, emb, fit_rows, eval_rows):
    """Standardized per-part inputs; the TF-IDF part is 100 SVD components + Midterm count features."""
    X_fit, X_eval = {}, {}
    for k in PARTS:
        s = StandardScaler().fit(emb[k][fit_rows])
        X_fit[k], X_eval[k] = s.transform(emb[k][fit_rows]), s.transform(emb[k][eval_rows])
    T_fit, T_eval = pf.block_matrices(frame, {"text": 1.0}, fit_rows, eval_rows)
    svd = TruncatedSVD(100, random_state=0)
    counts = frame.attrs["boost_features"][:, :6]
    A = np.hstack([svd.fit_transform(T_fit), counts[fit_rows]])
    B = np.hstack([svd.transform(T_eval), counts[eval_rows]])
    s = StandardScaler().fit(A)
    X_fit["tfidf"], X_eval["tfidf"] = s.transform(A), s.transform(B)
    return X_fit, X_eval


def main():
    frame = pf.load_frame("../data/part1")
    ids = np.load(f"{EMB}/ids.npy")
    assert (ids == frame["ID"].values.astype(str)).all()
    emb = {k: np.load(f"{EMB}/{k}.npy") for k in PARTS}
    y, split, tid = frame["label"].values.astype(np.float32), frame["split"].values, frame["trial_id"].values
    phase = np.stack([(frame["phase"].values == p) for p in ["I", "II", "III"]], 1).astype(np.float32)
    runs = dict(schemes(frame))
    runs["test"] = (np.flatnonzero(np.isin(split, ["train", "val"])), np.flatnonzero(split == "test"))
    scores, boots, test_out = [], [], None
    for name, (fit_rows, eval_rows) in runs.items():
        t0 = time.time()
        saved = pd.read_csv("results/final_test_preds.csv" if name == "test" else f"results/final_preds_{name}.csv")
        assert (saved["ID"].values == frame["ID"].values[eval_rows]).all(), "saved predictions out of order"
        X_fit, X_eval = inputs(frame, emb, fit_rows, eval_rows)
        preds = {"B (current)": saved[B_COL].values}
        for cname, cfg in CONFIGS.items():
            sub = lambda X: {k: X[k] for k in cfg["inputs"]}
            mlp = np.mean([train_predict(sub(X_fit), phase[fit_rows], y[fit_rows], sub(X_eval), phase[eval_rows],
                                         tid[fit_rows], cfg, s) for s in range(N_SEEDS)], axis=0)
            preds[f"MLP alone: {cname}"] = mlp
            for w in (0.2, 0.3):
                preds[f"A + {w} x {cname}"] = mm.logit_average(saved[A_COL].values, mlp, 1 - w)
        if name == "test":
            test_out = pd.DataFrame({"ID": saved["ID"], **preds})
        else:
            yt = y[eval_rows]
            scores += [{"scheme": name, "model": k, **score(yt, p)} for k, p in preds.items()]
            boots.append(bootstrap(yt, {k: v for k, v in preds.items() if not k.startswith("MLP alone")},
                                   tid[eval_rows], base="B (current)").assign(scheme=name))
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)

    os.makedirs("results", exist_ok=True)
    scores, boots = pd.DataFrame(scores), pd.concat(boots)
    scores.to_csv("results/mlp_scores.csv", index=False)
    boots.to_csv("results/mlp_bootstrap.csv", index=False)
    test_out.to_csv("results/mlp_test_preds.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print(scores.pivot_table(index="model", columns="scheme", values=["log_loss", "roc_auc"], sort=False).round(4).to_string())
    print(boots[["scheme", "candidate", "d_logloss", "d_logloss_lo", "d_logloss_hi", "d_auc"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

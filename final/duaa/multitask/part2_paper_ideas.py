"""Part 2: three cheap ideas from recent papers, tested against model B on both splits.

  topic (SPOT, Wang et al. 2023): K-means topics on the trial embeddings (fit on fitting rows); each trial
        gets its topic's smoothed success rate (out-of-fold for fitting rows, 5 folds grouped by trial).
  sims  (MEXA-CTP, 2025): cosine similarities between the 4 embedding parts (6 numbers per trial).
  mlpx  (LIFTED, Zheng et al. 2024): MLP with one encoder per part, an auxiliary outcome head per part,
        and multiplicative-noise augmentation with a consistency loss.
Each idea replaces one of B's components; B = 0.8 x logit-avg(0.7 LR, 0.3 emb trees) + 0.2 x MLP.
No validation labels are used in fitting (asserted).
Run from final/: python3 part2_paper_ideas.py -> results/paper_ideas_{scores,bootstrap}.csv
"""
import time
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import midterm_model as mm
import part2_features as pf
from part2_embed_eval import load_embeddings
from part2_final import bootstrap, components
from part2_rates import _hgb, score
from part2_sweep import schemes

N_SEEDS, K, SMOOTH = 5, 50, 20
torch.set_num_threads(6)


def topic_rates(Z, y, groups, fit_rows, eval_rows, seed=0):
    out = np.full(len(Z), np.nan)
    prior = y[fit_rows].mean()

    def rate(train_idx, target_idx):
        km = KMeans(K, n_init=4, random_state=seed).fit(Z[train_idx])
        lab_tr, lab_t = km.labels_, km.predict(Z[target_idx])
        s = pd.Series(y[train_idx]).groupby(lab_tr).agg(["sum", "count"])
        r = (s["sum"] + SMOOTH * prior) / (s["count"] + SMOOTH)
        return pd.Series(lab_t).map(r).fillna(prior).values

    for tr, te in GroupKFold(5).split(fit_rows, groups=groups[fit_rows]):
        out[fit_rows[te]] = rate(fit_rows[tr], fit_rows[te])
    out[eval_rows] = rate(fit_rows, eval_rows)
    return out


def part_sims(E):
    P = [E[:, i * 768:(i + 1) * 768] for i in range(4)]
    P = [p / np.linalg.norm(p, axis=1, keepdims=True).clip(1e-8) for p in P]
    return np.stack([(P[i] * P[j]).sum(1) for i in range(4) for j in range(i + 1, 4)], 1)


def mlpx_predict(X_fit, y_fit, X_eval, groups, seed, d=64, aux_w=0.3, cons_w=1.0, lam=0.3, p_keep=0.7, epochs=60):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    tr, va = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(X_fit, groups=groups))
    to = lambda a: torch.tensor(a, dtype=torch.float32)
    Xt, yt, Xv, yv, Xe = to(X_fit[tr]), to(y_fit[tr]), to(X_fit[va]), to(y_fit[va]), to(X_eval)
    extra = X_fit.shape[1] - 4 * 768
    enc = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(768, d), torch.nn.GELU())
                               for _ in range(4)])
    aux = torch.nn.ModuleList([torch.nn.Linear(d, 1) for _ in range(4)])
    head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(4 * d + extra, 1))
    mods = torch.nn.ModuleList([enc, aux, head])
    opt = torch.optim.AdamW(mods.parameters(), lr=1e-3, weight_decay=1e-3)
    bce = torch.nn.BCEWithLogitsLoss()

    def forward(X, noisy=False):
        parts = [X[:, i * 768:(i + 1) * 768] for i in range(4)]
        if noisy:
            parts = [p * torch.where(torch.rand(p.shape, generator=rng) < p_keep, torch.ones_like(p),
                                     torch.exp((torch.rand(p.shape, generator=rng) * 2 - 1) * lam)) for p in parts]
        h = [enc[i](parts[i]) for i in range(4)]
        z = torch.cat(h + [X[:, 4 * 768:]], 1)
        return head(z).squeeze(1), [aux[i](h[i]).squeeze(1) for i in range(4)], torch.cat(h, 1)

    best, state, patience = np.inf, None, 0
    for _ in range(epochs):
        mods.train()
        for idx in torch.randperm(len(Xt)).split(128):
            out, auxs, h = forward(Xt[idx])
            _, _, hn = forward(Xt[idx], noisy=True)
            loss = bce(out, yt[idx]) + aux_w * sum(bce(a, yt[idx]) for a in auxs) / 4 + cons_w * ((h - hn) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        mods.eval()
        with torch.no_grad():
            v = bce(forward(Xv)[0], yv).item()
        if v < best - 1e-4:
            best, patience, state = v, 0, {k: t.clone() for k, t in mods.state_dict().items()}
        else:
            patience += 1
            if patience >= 6:
                break
    mods.load_state_dict(state); mods.eval()
    with torch.no_grad():
        return torch.sigmoid(forward(Xe)[0]).numpy()


def main():
    t0 = time.time()
    frame = pf.load_frame("../data/part1")
    E = load_embeddings(frame)
    y, tid, split = frame["label"].values, frame["trial_id"].values, frame["split"].values
    onehot, feats = frame.attrs["category_onehot"], frame.attrs["boost_features"][:, :-1]
    S = part_sims(E)
    scores, boots = [], []
    for scheme, (fit_rows, eval_rows) in schemes(frame).items():
        assert (split[fit_rows] == "train").all() and not np.isnan(y[fit_rows]).any()
        c = components(frame, E, fit_rows, eval_rows)
        sc = StandardScaler().fit(E[fit_rows])
        Ef, Ee = sc.transform(E[fit_rows]), sc.transform(E[eval_rows])
        pca = PCA(32, random_state=0).fit(Ef)
        Z = np.zeros((len(E), 32)); Z[fit_rows], Z[eval_rows] = pca.transform(Ef), pca.transform(Ee)
        T = topic_rates(Z, y, tid, fit_rows, eval_rows)[:, None]
        print(f"{scheme}: components + topics done ({time.time() - t0:.0f}s)", flush=True)

        X_fit, X_eval = pf.block_matrices(frame, {"text": 1.0}, fit_rows, eval_rows)
        tp = {"topic": [], "sims": [], "topic+sims": []}
        for seed in range(N_SEEDS):
            svd = TruncatedSVD(100, random_state=seed)
            A = np.hstack([svd.fit_transform(X_fit), feats[fit_rows], Z[fit_rows]])
            B = np.hstack([svd.transform(X_eval), feats[eval_rows], Z[eval_rows]])
            for name, M in {"topic": T, "sims": S, "topic+sims": np.hstack([T, S])}.items():
                tp[name].append(_hgb(seed).fit(np.hstack([A, M[fit_rows]]), y[fit_rows])
                                .predict_proba(np.hstack([B, M[eval_rows]]))[:, 1])
        print(f"{scheme}: tree variants done ({time.time() - t0:.0f}s)", flush=True)

        Mf = np.hstack([Ef, onehot[fit_rows] / 10.0]).astype(np.float32)
        Me = np.hstack([Ee, onehot[eval_rows] / 10.0]).astype(np.float32)
        mlpx = np.mean([mlpx_predict(Mf, y[fit_rows].astype(np.float32), Me, tid[fit_rows], s) for s in range(N_SEEDS)], 0)
        print(f"{scheme}: LIFTED-style MLP done ({time.time() - t0:.0f}s)", flush=True)

        emb_trees = mm.logit_average(c["lr"], c["trees+"], 0.7)
        cands = {"B": mm.logit_average(emb_trees, c["mlp"], 0.8),
                 "MLP alone": c["mlp"], "LIFTED-style MLP alone": mlpx}
        for name, ps in tp.items():
            cands[f"B with trees + {name}"] = mm.logit_average(mm.logit_average(c["lr"], np.mean(ps, 0), 0.7), c["mlp"], 0.8)
        cands["B with LIFTED-style MLP"] = mm.logit_average(emb_trees, mlpx, 0.8)
        cands["B + topic+sims + LIFTED MLP"] = mm.logit_average(
            mm.logit_average(c["lr"], np.mean(tp["topic+sims"], 0), 0.7), mlpx, 0.8)
        yt = y[eval_rows]
        scores += [{"scheme": scheme, "candidate": k, **score(yt, p)} for k, p in cands.items()]
        boots.append(bootstrap(yt, cands, tid[eval_rows], base="B").assign(scheme=scheme))

    scores, boots = pd.DataFrame(scores), pd.concat(boots)
    scores.to_csv("results/paper_ideas_scores.csv", index=False)
    boots.to_csv("results/paper_ideas_bootstrap.csv", index=False)
    pd.set_option("display.width", 220)
    print(scores.pivot_table(index="candidate", columns="scheme", values=["log_loss", "roc_auc"], sort=False).round(4))
    print(boots[["scheme", "candidate", "d_logloss", "d_logloss_lo", "d_logloss_hi", "p_better"]].round(4).to_string(index=False))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

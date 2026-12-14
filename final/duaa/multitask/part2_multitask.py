"""Part 2: multi-task MLP (outcome + stopping reason) and fingerprints on top of Jacob's model B.

New components, next to Jacob's (lr, trees, trees+, mlp from part2_final.components):
  mlp_mt     same MLP inputs and settings, but a second head also predicts the 5 stopping reasons
             (Safety, Funding, Efficacy, Recruitment, Other). The reason loss is only applied to fitting
             rows that have a stopping-reason annotation (all are failed trials); early stopping uses the
             outcome loss only. Only the outcome head is used for predictions.
  trees+fp   Jacob's trees+ plus 16 SVD components of Morgan fingerprints (SVD fit on fitting rows).
Stopping reasons are read only for fitting rows: official/forward fit rows are train rows, so only
stopping_reason_train.csv is used there; no validation label or reason enters any model.

Run from final/: python3 part2_multitask.py -> results/multitask_{scores,bootstrap,preds}.csv
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupShuffleSplit

import midterm_model as mm
import part2_features as pf
from molecule_features import trial_features
from part2_embed_eval import load_embeddings
from part2_final import bootstrap, components
from part2_rates import _hgb, score
from part2_sweep import schemes

REASONS = ["Safety", "Funding", "Efficacy", "Recruitment", "Other"]
N_SEEDS = 5
AUX_WEIGHTS = (0.3, 1.0)
DEVICE = "cpu"
torch.set_num_threads(6)


def mt_mlp_predict(X_fit, y_fit, R_fit, mask_fit, X_eval, groups, seed, aux_w,
                   hidden=256, dropout=0.3, wd=1e-3, lr=1e-3, epochs=60):
    """Jacob's mlp_predict with an extra 5-way stopping-reason head on the same hidden layer."""
    torch.manual_seed(seed)
    tr, va = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(X_fit, groups=groups))
    to = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    Xt, yt, Rt, Mt = to(X_fit[tr]), to(y_fit[tr]), to(R_fit[tr]), to(mask_fit[tr])
    Xv, yv, Xe = to(X_fit[va]), to(y_fit[va]), to(X_eval)
    body = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(X_fit.shape[1], hidden), torch.nn.GELU(),
                               torch.nn.Dropout(dropout))
    head, aux = torch.nn.Linear(hidden, 1), torch.nn.Linear(hidden, len(REASONS))
    params = list(body.parameters()) + list(head.parameters()) + list(aux.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    bce = torch.nn.BCEWithLogitsLoss()
    bce_raw = torch.nn.BCEWithLogitsLoss(reduction="none")
    modules = (body, head, aux)
    best, best_state, patience = np.inf, None, 0
    for _ in range(epochs):
        for m in modules:
            m.train()
        for idx in torch.randperm(len(Xt)).split(128):
            opt.zero_grad()
            h = body(Xt[idx])
            loss = bce(head(h).squeeze(1), yt[idx])
            m = Mt[idx]
            if m.sum() > 0:
                r = bce_raw(aux(h), Rt[idx]).mean(1)
                loss = loss + aux_w * (r * m).sum() / m.sum()
            loss.backward()
            opt.step()
        for m in modules:
            m.eval()
        with torch.no_grad():
            v = bce(head(body(Xv)).squeeze(1), yv).item()
        if v < best - 1e-4:
            best, patience = v, 0
            best_state = [{k: t.clone() for k, t in m.state_dict().items()} for m in modules]
        else:
            patience += 1
            if patience >= 6:
                break
    for m, s in zip(modules, best_state):
        m.load_state_dict(s)
        m.eval()
    with torch.no_grad():
        return torch.sigmoid(head(body(Xe)).squeeze(1)).numpy()


def main():
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    frame = pf.load_frame("../data/part1")
    E = load_embeddings(frame)
    y, tid, groups = frame["label"].values, frame["trial_id"].values, frame["trial_id"].values
    reasons = pd.read_csv("../data/part1/stopping_reason_train.csv").set_index("ID")[REASONS]
    R = reasons.reindex(frame["ID"]).values
    annotated = ~np.isnan(R).any(1)
    R = np.nan_to_num(R).astype(np.float32)
    mol, fps = trial_features(frame["drug_smiles"])
    has_mol = mol["has_molecule"].values == 1
    onehot, feats = frame.attrs["category_onehot"], frame.attrs["boost_features"][:, :-1]

    scores, boots, preds = [], [], []
    for scheme, (fit_rows, eval_rows) in schemes(frame).items():
        assert not np.isnan(y[fit_rows]).any() and (frame["split"].values[fit_rows] == "train").all()
        c = components(frame, E, fit_rows, eval_rows)
        print(f"{scheme}: Jacob's components done ({time.time() - t0:.0f}s)", flush=True)

        # same standardized inputs as Jacob's MLP
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(E[fit_rows])
        Mf = np.hstack([sc.transform(E[fit_rows]), onehot[fit_rows] / 10.0]).astype(np.float32)
        Me = np.hstack([sc.transform(E[eval_rows]), onehot[eval_rows] / 10.0]).astype(np.float32)
        for w in AUX_WEIGHTS:
            c[f"mlp_mt{w}"] = np.mean([mt_mlp_predict(Mf, y[fit_rows].astype(np.float32), R[fit_rows],
                                                      annotated[fit_rows].astype(np.float32), Me, groups[fit_rows], s, w)
                                       for s in range(N_SEEDS)], 0)
        print(f"{scheme}: multi-task MLPs done ({time.time() - t0:.0f}s)", flush=True)

        # trees+ with fingerprints: rebuild Jacob's trees+ inputs and append fingerprint SVD
        from sklearn.decomposition import PCA
        X_fit, X_eval = pf.block_matrices(frame, {"text": 1.0}, fit_rows, eval_rows)
        pca = PCA(32, random_state=0).fit(sc.transform(E[fit_rows]))
        Pf, Pe = pca.transform(sc.transform(E[fit_rows])), pca.transform(sc.transform(E[eval_rows]))
        fsvd = TruncatedSVD(16, random_state=0).fit(fps[fit_rows][has_mol[fit_rows]].astype(float))
        F = fsvd.transform(fps.astype(float))
        F[~has_mol] = np.nan
        tp = []
        for seed in range(N_SEEDS):
            svd = TruncatedSVD(100, random_state=seed)
            A = np.hstack([svd.fit_transform(X_fit), feats[fit_rows], Pf, F[fit_rows]])
            B = np.hstack([svd.transform(X_eval), feats[eval_rows], Pe, F[eval_rows]])
            tp.append(_hgb(seed).fit(A, y[fit_rows]).predict_proba(B)[:, 1])
        c["trees+fp"] = np.mean(tp, 0)
        print(f"{scheme}: fingerprint trees done ({time.time() - t0:.0f}s)", flush=True)

        midterm = mm.logit_average(c["lr"], c["trees"], 0.7)
        emb_trees = mm.logit_average(c["lr"], c["trees+"], 0.7)
        emb_fp_trees = mm.logit_average(c["lr"], c["trees+fp"], 0.7)
        cands = {"Midterm": midterm,
                 "B: emb trees + MLP 0.2": mm.logit_average(emb_trees, c["mlp"], 0.8),
                 "MLP alone": c["mlp"]}
        for w in AUX_WEIGHTS:
            cands[f"multi-task MLP (aux {w}) alone"] = c[f"mlp_mt{w}"]
            cands[f"B with multi-task MLP (aux {w})"] = mm.logit_average(emb_trees, c[f"mlp_mt{w}"], 0.8)
        cands["B + fingerprints in trees"] = mm.logit_average(emb_fp_trees, c["mlp"], 0.8)
        cands["B + fingerprints + multi-task (aux 0.3)"] = mm.logit_average(emb_fp_trees, c["mlp_mt0.3"], 0.8)

        yt = y[eval_rows]
        scores += [{"scheme": scheme, "candidate": k, **score(yt, p)} for k, p in cands.items()]
        b = bootstrap(yt, cands, tid[eval_rows], base="B: emb trees + MLP 0.2").assign(scheme=scheme, base="B")
        b2 = bootstrap(yt, {k: cands[k] for k in ["Midterm", "MLP alone"] +
                            [f"multi-task MLP (aux {w}) alone" for w in AUX_WEIGHTS]},
                       tid[eval_rows], base="MLP alone").assign(scheme=scheme, base="MLP alone")
        boots += [b, b2]
        preds.append(pd.DataFrame({"scheme": scheme, "ID": frame["ID"].values[eval_rows], "label": yt, **cands}))

    scores, boots = pd.DataFrame(scores), pd.concat(boots)
    scores.to_csv("results/multitask_scores.csv", index=False)
    boots.to_csv("results/multitask_bootstrap.csv", index=False)
    pd.concat(preds).to_csv("results/multitask_preds.csv", index=False)
    pd.set_option("display.width", 250)
    print(scores.pivot_table(index="candidate", columns="scheme", values=["log_loss", "roc_auc"], sort=False).round(4))
    print(boots[["base", "scheme", "candidate", "d_logloss", "d_logloss_lo", "d_logloss_hi", "p_better", "d_auc"]]
          .round(4).to_string(index=False))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

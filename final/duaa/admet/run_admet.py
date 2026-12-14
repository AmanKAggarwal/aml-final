"""Part 2 experiment: do HINT-style drug-chemistry (ADMET) features help the Midterm blend?

Same protocol as Jacob's Part 2 experiments:
  official : fit outcome_train            -> score outcome_val
  forward  : fit train trials <= 2010     -> score train+val trials 2011-2013 (closer to the 2014+ test set)
Blend = logit average of 0.7 x Midterm TF-IDF regression (unchanged) + 0.3 x trees (5 seeds);
the variants only change what the trees see. Molecule features are label-free and per-row; the fingerprint
SVD and the imputation medians are fit on the fitting rows only. Bootstrap: 2,000 paired resamples of
evaluation trials (clustered by trial_id) against the Midterm blend.
Run from this folder: python3 run_admet.py  -> results/*.csv
"""
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

import midterm_model as mm
from molecule_features import trial_features, column_groups

DATA = "../cs-5785-final-2026-part-1"
SEEDS = range(5)
N_BOOT = 2000


def hgb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                          min_samples_leaf=40, max_features=0.5, random_state=seed)


def schemes(frame):
    split, year = frame["split"].values, frame["start_year"].values
    return {"official": (np.flatnonzero(split == "train"), np.flatnonzero(split == "val")),
            "forward": (np.flatnonzero((split == "train") & (year <= 2010)),
                        np.flatnonzero(np.isin(split, ["train", "val"]) & (year >= 2011)))}


def mol_blocks(mol, fps, fit_rows, eval_rows):
    g = column_groups()
    has = mol["has_molecule"].values == 1
    svd = TruncatedSVD(16, random_state=0).fit(fps[fit_rows][has[fit_rows]].astype(float))
    fp = svd.transform(fps.astype(float))
    fp[~has] = np.nan
    fp = pd.DataFrame(fp, columns=[f"fp_svd{i}" for i in range(16)])
    blocks = {"physchem": mol[g["physchem"]], "admet": mol[g["admet"]], "count": mol[g["count"]], "fp": fp}
    allcols = pd.concat([blocks[k] for k in ("physchem", "admet", "count", "fp")], axis=1)
    imputed = allcols.copy()
    med = imputed.iloc[fit_rows].median()
    imputed = imputed.fillna(med)  # has_molecule flag stays in, so the model still knows what was imputed
    variants = {
        "Midterm": None,
        "+ molecule count/flag only": blocks["count"],
        "+ physchem": pd.concat([blocks["physchem"], blocks["count"]], axis=1),
        "+ ADMET rules": pd.concat([blocks["admet"], blocks["count"]], axis=1),
        "+ physchem + ADMET": pd.concat([blocks["physchem"], blocks["admet"], blocks["count"]], axis=1),
        "+ fingerprints (SVD 16)": pd.concat([blocks["fp"], blocks["count"]], axis=1),
        "+ all molecule features (NaN)": allcols,
        "+ all molecule features (median imputed)": imputed,
    }
    return {k: (None if v is None else v.values.astype(float)) for k, v in variants.items()}


def bootstrap(y, preds, clusters, base="Midterm", seed=0):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    eps = 1e-6
    ll = {k: -(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))) for k, p in preds.items()}
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]
    rows = []
    for k in preds:
        if k == base:
            continue
        d = np.array([ll[k][i].mean() - ll[base][i].mean() for i in draws])
        rows.append({"variant": k, "d_logloss": d.mean(), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                     "p_better": (d < 0).mean()})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    frame = mm.load_frame(DATA)
    mol, fps = trial_features(frame["drug_smiles"])
    y, tid = frame["label"].values, frame["trial_id"].values
    text, feats = frame["trial_text"].values, frame.attrs["boost_features"]
    scores, boots, preds_out = [], [], []
    for scheme, (fit_rows, eval_rows) in schemes(frame).items():
        assert not np.isnan(y[fit_rows]).any()
        lr = mm.tfidf_regression(frame, fit_rows, eval_rows)
        variants = mol_blocks(mol, fps, fit_rows, eval_rows)
        vec = mm._tfidf()
        T_fit, T_eval = vec.fit_transform(text[fit_rows]), vec.transform(text[eval_rows])
        trees = {k: [] for k in variants}
        for seed in SEEDS:
            svd = TruncatedSVD(100, random_state=seed)
            A = np.hstack([svd.fit_transform(T_fit), feats[fit_rows]])
            B = np.hstack([svd.transform(T_eval), feats[eval_rows]])
            for k, M in variants.items():
                Af, Be = (A, B) if M is None else (np.hstack([A, M[fit_rows]]), np.hstack([B, M[eval_rows]]))
                trees[k].append(hgb(seed).fit(Af, y[fit_rows]).predict_proba(Be)[:, 1])
            print(f"{scheme} seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
        yt = y[eval_rows]
        has = mol["has_molecule"].values[eval_rows] == 1
        blends = {}
        for k, ps in trees.items():
            tr = np.mean(ps, 0)
            bl = mm.logit_average(lr, tr, 0.7)
            blends[k] = bl
            scores.append({"scheme": scheme, "variant": k,
                           "blend_logloss": log_loss(yt, bl), "blend_auc": roc_auc_score(yt, bl),
                           "trees_logloss": log_loss(yt, tr), "trees_auc": roc_auc_score(yt, tr),
                           "blend_logloss_with_molecule": log_loss(yt[has], bl[has]),
                           "blend_logloss_without_molecule": log_loss(yt[~has], bl[~has]),
                           "n_eval": len(yt), "share_with_molecule": has.mean()})
        boots.append(bootstrap(yt, blends, tid[eval_rows]).assign(scheme=scheme))
        preds_out.append(pd.DataFrame({"scheme": scheme, "ID": frame["ID"].values[eval_rows], "label": yt, **blends}))

        # standalone signal: molecule features only, on trials that have a molecule
        M = variants["+ all molecule features (NaN)"]
        fh, eh = fit_rows[mol["has_molecule"].values[fit_rows] == 1], eval_rows[has]
        p = np.mean([hgb(s).fit(M[fh], y[fh]).predict_proba(M[eh])[:, 1] for s in SEEDS], 0)
        base_rate = y[fh].mean()
        scores.append({"scheme": scheme, "variant": "molecule features ALONE (trials with a molecule)",
                       "trees_logloss": log_loss(y[eh], p), "trees_auc": roc_auc_score(y[eh], p),
                       "blend_logloss_with_molecule": log_loss(y[eh], np.full(len(eh), base_rate)),
                       "n_eval": len(eh), "share_with_molecule": 1.0})

    scores, boots = pd.DataFrame(scores), pd.concat(boots)
    scores.to_csv("results/admet_scores.csv", index=False)
    boots.to_csv("results/admet_bootstrap.csv", index=False)
    pd.concat(preds_out).to_csv("results/admet_preds.csv", index=False)
    pd.set_option("display.width", 250)
    print(scores.round(4).to_string(index=False))
    print(boots.round(4).to_string(index=False))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

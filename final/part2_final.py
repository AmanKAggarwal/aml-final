"""Part 2 final candidates: evaluation with bootstrap confidence intervals, and Kaggle test predictions.

Components (all with the Midterm settings: TF-IDF regression C=2, boosting 5 seeds):
  lr      Midterm TF-IDF regression
  trees   Midterm boosting (100 SVD components of TF-IDF + count features)
  trees+  the same boosting plus 32 PCA components of the PubMedBERT embeddings
  mlp     PyTorch MLP on the PubMedBERT embeddings (5 seeds)
Candidates are logit averages of these. Each is run three ways:
  official  fit train            -> score val
  forward   fit train <= 2010    -> score train+val 2011-2013
  test      fit train + val      -> predict the 1,500 Kaggle test trials
Bootstrap: 2,000 resamples of eval *trials* (clustered by trial_id; a trial can appear once per phase),
paired against the Midterm blend.

Run from the repository root: python final/part2_final.py
  -> results/final_scores.csv, results/final_bootstrap.csv, results/final_preds_{official,forward}.csv,
     results/final_test_preds.csv and results/part2_emb_trees_mlp02.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import midterm_model as mm
import part2_features as pf
from part2_embed_eval import PARTS, mlp_predict
from part2_rates import _hgb, score
from part2_sweep import schemes

N_TREE_SEEDS = 5
N_MLP_SEEDS = 5
N_BOOT = 2000
FINAL_DIR = Path(__file__).resolve().parent
SELECTED_MODEL = "Midterm LR + emb trees + MLP 0.2"


def data_directory():
    data_root = FINAL_DIR.parent / "data"
    required = [f"outcome_{split}.csv" for split in ("train", "val", "test")]
    required.append("sample_submission.csv")
    for path in (data_root / "part2", data_root / "part1", data_root):
        if all((path / filename).is_file() for filename in required):
            return path
    raise FileNotFoundError(f"Expected outcome train, val, test and sample submission CSVs under {data_root}")


def aligned_embeddings(frame):
    directory = FINAL_DIR.parent / "data" / "embeddings"
    embedding_ids = pd.Index(np.load(directory / "ids.npy").astype(str))
    ids = pd.Index(frame["ID"])
    if not embedding_ids.is_unique or not ids.is_unique or set(embedding_ids) != set(ids):
        raise ValueError("The cached embeddings and outcome files must have the same unique IDs")
    order = embedding_ids.get_indexer(ids)
    return np.hstack([np.load(directory / f"{part}.npy")[order] for part in PARTS]).astype(np.float32)


def kaggle_submission(predictions, template, candidate=SELECTED_MODEL):
    expected = pd.Index(template["ID"])
    indexed = predictions.set_index("ID")
    if (len(expected) != 1500 or not expected.is_unique or not indexed.index.is_unique
            or set(expected) != set(indexed.index)):
        raise ValueError("Predictions and template must have the same 1,500 unique IDs")
    probabilities = indexed.loc[expected, candidate].to_numpy()
    if not (np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Submission must contain finite probabilities in [0, 1]")
    return template.assign(label=probabilities)


def components(frame, E, fit_rows, eval_rows):
    y, groups = frame["label"].values, frame["trial_id"].values
    onehot, feats = frame.attrs["category_onehot"], frame.attrs["boost_features"][:, :-1]
    X_fit, X_eval = pf.block_matrices(frame, {"text": 1.0}, fit_rows, eval_rows)
    lr = LogisticRegression(C=2.0, max_iter=5000).fit(
        hstack([X_fit, csr_matrix(onehot[fit_rows])]).tocsr(), y[fit_rows]).predict_proba(
        hstack([X_eval, csr_matrix(onehot[eval_rows])]).tocsr())[:, 1]

    scaler = StandardScaler().fit(E[fit_rows])
    Ef, Ee = scaler.transform(E[fit_rows]), scaler.transform(E[eval_rows])
    pca = PCA(32, random_state=0).fit(Ef)
    Pf, Pe = pca.transform(Ef), pca.transform(Ee)
    trees, trees_plus = [], []
    for seed in range(N_TREE_SEEDS):
        svd = TruncatedSVD(100, random_state=seed)
        A = np.hstack([svd.fit_transform(X_fit), feats[fit_rows]])
        B = np.hstack([svd.transform(X_eval), feats[eval_rows]])
        trees.append(_hgb(seed).fit(A, y[fit_rows]).predict_proba(B)[:, 1])
        trees_plus.append(_hgb(seed).fit(np.hstack([A, Pf]), y[fit_rows]).predict_proba(np.hstack([B, Pe]))[:, 1])

    flags = onehot / 10.0
    Mf = np.hstack([Ef, flags[fit_rows]]).astype(np.float32)
    Me = np.hstack([Ee, flags[eval_rows]]).astype(np.float32)
    mlp = np.mean([mlp_predict(Mf, y[fit_rows].astype(np.float32), Me, groups[fit_rows], s)
                   for s in range(N_MLP_SEEDS)], axis=0)
    return {"lr": lr, "trees": np.mean(trees, 0), "trees+": np.mean(trees_plus, 0), "mlp": mlp}


def candidates(c):
    midterm = mm.logit_average(c["lr"], c["trees"], 0.7)
    emb_trees = mm.logit_average(c["lr"], c["trees+"], 0.7)
    out = {"Midterm": midterm, "Midterm LR + emb trees": emb_trees}
    for w in (0.2, 0.3, 0.4):
        out[f"Midterm + MLP {w}"] = mm.logit_average(midterm, c["mlp"], 1 - w)
        out[f"Midterm LR + emb trees + MLP {w}"] = mm.logit_average(emb_trees, c["mlp"], 1 - w)
    out["MLP alone"] = c["mlp"]
    return out


def bootstrap(y, preds, clusters, base="Midterm", n=N_BOOT, seed=0):
    """Paired cluster bootstrap of log-loss and AUC differences vs the base candidate."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    eps = 1e-6
    ll = {k: -(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))) for k, p in preds.items()}
    diffs = {k: ([], []) for k in preds if k != base}
    for _ in range(n):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))])
        auc_base = roc_auc_score(y[idx], preds[base][idx])
        for k in diffs:
            diffs[k][0].append(ll[k][idx].mean() - ll[base][idx].mean())
            diffs[k][1].append(roc_auc_score(y[idx], preds[k][idx]) - auc_base)
    rows = []
    for k, (dl, da) in diffs.items():
        dl, da = np.array(dl), np.array(da)
        rows.append({"candidate": k, "d_logloss": dl.mean(), "d_logloss_lo": np.percentile(dl, 2.5),
                     "d_logloss_hi": np.percentile(dl, 97.5), "p_better": (dl < 0).mean(),
                     "d_auc": da.mean(), "d_auc_lo": np.percentile(da, 2.5), "d_auc_hi": np.percentile(da, 97.5)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=FINAL_DIR / "results")
    args = parser.parse_args()
    data_dir = args.data_dir or data_directory()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pf.load_frame(data_dir)
    E = aligned_embeddings(frame)
    y, split, tid = frame["label"].values, frame["split"].values, frame["trial_id"].values
    runs = dict(schemes(frame))
    runs["test"] = (np.flatnonzero(np.isin(split, ["train", "val"])), np.flatnonzero(split == "test"))
    scores, boots = [], []
    for name, (fit_rows, eval_rows) in runs.items():
        t = time.time()
        cands = candidates(components(frame, E, fit_rows, eval_rows))
        out = pd.DataFrame({"ID": frame["ID"].values[eval_rows], **cands})
        if name == "test":
            out.to_csv(output_dir / "final_test_preds.csv", index=False)
            template = pd.read_csv(data_dir / "sample_submission.csv")
            kaggle_submission(out, template).to_csv(output_dir / "part2_emb_trees_mlp02.csv", index=False)
        else:
            yt = y[eval_rows]
            out.insert(1, "label", yt)
            out.to_csv(output_dir / f"final_preds_{name}.csv", index=False)
            scores += [{"scheme": name, "candidate": k, **score(yt, p)} for k, p in cands.items()]
            boots.append(bootstrap(yt, cands, tid[eval_rows]).assign(scheme=name))
        print(f"{name}: fit {len(fit_rows)}, predict {len(eval_rows)}, {time.time() - t:.0f}s", flush=True)

    scores, boots = pd.DataFrame(scores), pd.concat(boots)
    scores.to_csv(output_dir / "final_scores.csv", index=False)
    boots.to_csv(output_dir / "final_bootstrap.csv", index=False)
    pd.set_option("display.width", 220)
    print(scores.pivot_table(index="candidate", columns="scheme", values=["log_loss", "roc_auc", "ece"], sort=False).round(4))
    print(boots.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

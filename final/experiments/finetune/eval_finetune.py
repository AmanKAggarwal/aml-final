"""Rebuild the Part 2 Kaggle blend and optionally score the validation sweep."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1]
VALIDATION_B = "B: emb trees + MLP 0.2"
WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def seed_predictions(directory, split):
    seeds = [
        pd.read_csv(directory / f"{split}_seed{seed}.csv").set_index("ID")["prob"]
        for seed in range(3)
    ]
    ids = seeds[0].index
    if any(not s.index.is_unique or set(s.index) != set(ids) for s in seeds):
        raise ValueError(f"The three {split} seeds must have the same unique IDs")
    per_seed = pd.concat(seeds, axis=1)
    return sigmoid(logit(per_seed).mean(axis=1)), per_seed


def blend(base, finetuned, weight):
    return sigmoid((1 - weight) * logit(base) + weight * logit(finetuned))


def export_submission(base_path, prediction_dir, output_dir):
    base = pd.read_csv(base_path).set_index("ID")["label"]
    finetuned, _ = seed_predictions(prediction_dir, "test")
    if len(base) != 1500 or not base.index.is_unique or set(base.index) != set(finetuned.index):
        raise ValueError("Model B and BiomedBERT must have the same 1,500 unique test IDs")
    probabilities = blend(base, finetuned.reindex(base.index), 0.2)
    if not probabilities.between(0, 1).all():
        raise ValueError("The blend must produce 1,500 finite probabilities in [0, 1]")
    destination = output_dir / "part2_final_submission.csv"
    probabilities.rename("label").to_csv(destination)
    print(destination)


def boot(y, preds, clusters, base, n=2000):
    rng = np.random.default_rng(0)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    ll = {k: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))) for k, p in preds.items()}
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]
    rows = []
    for k in preds:
        if k == base:
            continue
        d = np.array([ll[k][idx].mean() - ll[base][idx].mean() for idx in draws])
        rows.append({"candidate": k, "d_logloss": d.mean(), "lo": np.percentile(d, 2.5),
                     "hi": np.percentile(d, 97.5), "p_better": (d < 0).mean()})
    return pd.DataFrame(rows)


def score_validation(validation_path, prediction_dir, output_dir):
    previous = pd.read_csv(validation_path)
    scores, intervals = [], []
    for scheme in ("forward", "official"):
        matched = previous[previous.scheme == scheme].set_index("ID")
        finetuned, per_seed = seed_predictions(prediction_dir, scheme)
        if not matched.index.is_unique or set(finetuned.index) != set(matched.index):
            raise ValueError(f"The {scheme} seed IDs must match the validation IDs")
        finetuned = finetuned.reindex(matched.index)
        y = matched["label"].to_numpy()
        candidates = {"Midterm": matched["Midterm"], "B": matched[VALIDATION_B],
                      "fine-tuned (3 seeds)": finetuned}
        for weight in WEIGHTS:
            candidates[f"B + fine-tuned {weight}"] = blend(candidates["B"], finetuned, weight)
            candidates[f"Midterm + fine-tuned {weight}"] = blend(candidates["Midterm"], finetuned, weight)
        seed_results = {f"fine-tuned seed {i}": per_seed.iloc[:, i].reindex(matched.index)
                        for i in range(per_seed.shape[1])}
        for name, p in {**seed_results, **candidates}.items():
            scores.append({"scheme": scheme, "candidate": name, "log_loss": log_loss(y, p),
                           "auc": roc_auc_score(y, p)})
        clusters = [trial_id.rsplit("_", 1)[0] for trial_id in matched.index]
        intervals.append(boot(y, {k: p.to_numpy() for k, p in candidates.items()}, clusters, "B").assign(scheme=scheme))
    pd.DataFrame(scores).to_csv(output_dir / "finetune_scores.csv", index=False)
    pd.concat(intervals, ignore_index=True).to_csv(output_dir / "finetune_bootstrap.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-submission", type=Path, default=FINAL / "submissions/candidates/part2_emb_trees_mlp02.csv")
    parser.add_argument("--prediction-dir", type=Path, default=HERE / "predictions")
    parser.add_argument("--validation-preds", type=Path, help="Optional matched multitask_preds.csv for validation scoring")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_submission(args.base_submission, args.prediction_dir, args.output_dir)
    if args.validation_preds:
        score_validation(args.validation_preds, args.prediction_dir, args.output_dir)


if __name__ == "__main__":
    main()

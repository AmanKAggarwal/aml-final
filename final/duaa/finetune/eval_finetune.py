"""Score the Colab fine-tuned BiomedBERT runs and blend them into model B.

Inputs: finetune_out/{forward,official,test}_seed{0,1,2}.csv (from part2_finetune_colab.py),
        ../part2_multitask/final/results/multitask_preds.csv (Midterm and B on forward/official, same splits),
        finetune_out/jacob_final_test_preds.csv (Jacob's B test predictions, refit on train+val).
Seeds are averaged in logit space (temperature-scaled). Blend = logit average, fine-tuned weight w.
Bootstrap: 2,000 paired resamples of trials (clustered by trial_id) vs B.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-z))
B = "B: emb trees + MLP 0.2"
WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5]


def ft(run):
    runs = [pd.read_csv(f"finetune_out/{run}_seed{s}.csv").set_index("ID")["prob"] for s in range(3)]
    df = pd.concat(runs, axis=1)
    return df.apply(logit).mean(1).pipe(sig), df


def boot(y, preds, clusters, base, n=2000):
    rng = np.random.default_rng(0)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    ll = {k: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))) for k, p in preds.items()}
    draws = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]
    out = []
    for k in preds:
        if k == base:
            continue
        d = np.array([ll[k][i].mean() - ll[base][i].mean() for i in draws])
        out.append({"candidate": k, "d_logloss": d.mean(), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                    "p_better": (d < 0).mean()})
    return pd.DataFrame(out)


prev = pd.read_csv("../part2_multitask/final/results/multitask_preds.csv")
rows, boots = [], []
for scheme in ["forward", "official"]:
    p = prev[prev.scheme == scheme].set_index("ID")
    f, per_seed = ft(scheme)
    assert set(f.index) == set(p.index), "fine-tuned rows differ from evaluation rows"
    f = f.reindex(p.index)
    y = p["label"].values
    cands = {"Midterm": p["Midterm"].values, "B": p[B].values, "fine-tuned (3 seeds)": f.values}
    for s in range(3):
        rows.append({"scheme": scheme, "candidate": f"fine-tuned seed {s}",
                     "log_loss": log_loss(y, per_seed.iloc[:, s].reindex(p.index)),
                     "auc": roc_auc_score(y, per_seed.iloc[:, s].reindex(p.index))})
    for w in WEIGHTS:
        cands[f"B + fine-tuned {w}"] = sig((1 - w) * logit(p[B].values) + w * logit(f.values))
        cands[f"Midterm + fine-tuned {w}"] = sig((1 - w) * logit(p["Midterm"].values) + w * logit(f.values))
    for k, v in cands.items():
        rows.append({"scheme": scheme, "candidate": k, "log_loss": log_loss(y, v), "auc": roc_auc_score(y, v)})
    tid = np.array([i.rsplit("_", 1)[0] for i in p.index])
    boots.append(boot(y, cands, tid, "B").assign(scheme=scheme))
    print(scheme, "corr(fine-tuned, B) on logits:", np.corrcoef(logit(f.values), logit(p[B].values))[0, 1].round(3))

scores = pd.DataFrame(rows)
piv = scores.pivot_table(index="candidate", columns="scheme", values=["log_loss", "auc"], sort=False).round(4)
pd.set_option("display.width", 200)
print(piv)
b = pd.concat(boots)
print(b[b.candidate.str.startswith("B +") | (b.candidate == "fine-tuned (3 seeds)")].round(4).to_string(index=False))
scores.to_csv("finetune_scores.csv", index=False)
b.to_csv("finetune_bootstrap.csv", index=False)

# test-set predictions for Kaggle (B from Jacob's refit on train+val; fine-tuned refit on train+val in Colab)
t = pd.read_csv("finetune_out/jacob_final_test_preds.csv").set_index("ID")
ftest, _ = ft("test")
assert set(ftest.index) == set(t.index) and len(t) == 1500
ftest = ftest.reindex(t.index)
sample = pd.read_csv("../cs-5785-final-2026-part-1/sample_submission.csv")
for w in WEIGHTS:
    pred = sig((1 - w) * logit(t["Midterm LR + emb trees + MLP 0.2"].values) + w * logit(ftest.values))
    sub = pd.DataFrame({"ID": t.index, "pred": pred}).set_index("ID").reindex(sample["ID"])
    sub.reset_index().rename(columns={"pred": sample.columns[1]}).to_csv(f"submission_B_plus_finetuned_{w}.csv", index=False)
print("test corr(fine-tuned, B):", np.corrcoef(logit(ftest.values), logit(t["Midterm LR + emb trees + MLP 0.2"].values))[0, 1].round(3))
print("sample columns:", list(sample.columns))

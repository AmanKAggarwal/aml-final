"""Builds final/3_part2_final_model.ipynb. Run from final/: python3 experiments/build_part2_notebook.py, then execute it."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md("""# Final Project, Part 2: Improving clinical trial outcome prediction

This notebook reproduces every Part 2 number, table and figure in the report. Part 1 (HINT, stopping-reason
errors, alternative metrics) is in `2_part1_analysis.ipynb`.

| Section | Content |
|---|---|
| 0 | Setup and data |
| 1 | Temporal shift in the data (Figure: success rate by start year) |
| 2 | Evaluation protocol: official and forward (time-shifted) splits; no validation labels in fitting |
| 3 | Midterm, model A, model B: scores and paired bootstrap |
| 4 | Where B gains: per phase |
| 5 | Ablations (Jacob's and Duaa's experiments), with a forest plot |
| 6 | Stopping-reason errors: Midterm vs + molecular fingerprints |
| 7 | Fine-tuned BiomedBERT: seeds, blend-weight sweep (figure), bootstrap |
| 8 | Final model, Kaggle submission, comparison with Midterm and HINT |

**Runtime:** about 10 minutes on a laptop CPU. Expensive steps are cached in results files and are not rerun here:
PubMedBERT embeddings (`part2_embed.py`, GPU, ~55 min; output in `../data/embeddings/`), BiomedBERT fine-tuning
(`5_part2_finetune_colab.ipynb`, Colab T4, ~1.5 h; predictions in `experiments/finetune/predictions/`),
and the ablation scripts (each 4-25 min; outputs in `results/` and `experiments/*/results/`). Set `RERUN_ABLATIONS = True`
to rerun Duaa's ablation scripts.

**Data:** put the Kaggle files in `../data/part1/` (Jacob's scripts) and `../data/` (Part 1 notebook)."""))

C.append(md("""## Summary of results

- **Final model:** B + 20% fine-tuned BiomedBERT (logit average). B = Midterm logistic regression + trees with
  PubMedBERT embedding PCA + an MLP on the embeddings.
- **Kaggle (public log loss):** final **0.58211**, B 0.58671, Midterm 0.594, pretrained HINT 0.61076.
- **Main validated gain:** on the forward split (later trials, like the test set), B lowers log loss vs the Midterm
  by 0.0088 (95% CI [-0.0130, -0.0049]) and raises AUC from 0.778 to 0.793; fine-tuning adds a further -0.0010.
- **Full written answers** to the required questions (final model choice, Midterm limitations, gains, why we beat
  HINT) are in **Section 9**."""))
C.append(code("""import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import log_loss, roc_auc_score

import midterm_model as mm
import part2_features as pf
from part2_embed_eval import load_embeddings
from part2_final import components, candidates, bootstrap
from part2_rates import score
from part2_sweep import schemes

RERUN_ABLATIONS = False
DATA = "../data/part1"
PHASES = ["I", "II", "III"]
os.makedirs("figures", exist_ok=True); os.makedirs("cache", exist_ok=True)
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sigmoid = lambda z: 1 / (1 + np.exp(-z))
t0 = time.time()"""))

C.append(md("## 0. Data"))
C.append(code("""frame = pf.load_frame(DATA)          # train + val + test, with a `split` column
E = load_embeddings(frame)             # 10,550 x 3,072 frozen PubMedBERT embeddings (checks row order)
y, split, tid = frame["label"].values, frame["split"].values, frame["trial_id"].values
print("rows:", frame["split"].value_counts().to_dict(), "| embeddings:", E.shape)
summary = (frame[frame.split != "test"].groupby(["split", "phase"])
           .agg(rows=("label", "size"), success_rate=("label", "mean"),
                first_year=("start_year", "min"), last_year=("start_year", "max")).round(3))
display(summary)
print("test start years:", frame.loc[split == "test", "start_year"].value_counts().sort_index().to_dict())"""))

C.append(md("""## 1. Temporal shift

Labeled trials start in 1993-2013, test trials in 2014-2021. Success rates rise steeply for recent starts. Part of this
is a selection effect: the benchmark only includes trials **completed** before 2014, so a trial that started in
2012-2013 is in the data only if it finished quickly, and quick finishers are mostly successes. Test trials (2014+)
are not filtered this way. This is why we select models on a forward (time-shifted) split, not only on the official
validation split."""))
C.append(code("""lab = frame[split != "test"].copy()
bins = [1990, 2003, 2005, 2007, 2009, 2010, 2011, 2012, 2013]
names = ["<=2003", "2004-05", "2006-07", "2008-09", "2010", "2011", "2012", "2013"]
lab["period"] = pd.cut(lab["start_year"], bins, labels=names)
rates = lab.groupby(["period", "phase"], observed=True)["label"].agg(["mean", "size"]).unstack()
display(rates["mean"].round(3).assign(n=rates["size"].sum(1)))

fig, ax = plt.subplots(figsize=(6, 3.4))
for ph, c in zip(PHASES, ["#4C72B0", "#DD8452", "#55A868"]):
    ax.plot(names, rates["mean"][ph].values, "o-", color=c, label=f"Phase {ph}")
ax.axvspan(4.5, 7.5, color="0.9", zorder=0)
ax.text(6, 0.33, "forward\\nevaluation", ha="center", fontsize=8, color="0.3")
ax.set_ylabel("share successful"); ax.set_xlabel("trial start year (labeled data)")
ax.set_ylim(0.25, 1.0); ax.legend(frameon=False, fontsize=8); ax.tick_params(axis="x", labelsize=8)
ax.set_title("Success rate by start year (test trials start 2014-2021)", fontsize=9)
fig.tight_layout(); fig.savefig("figures/part2_success_by_year.png", dpi=200); plt.show()"""))

C.append(md("""## 2. Evaluation protocol

* **official**: fit on `outcome_train` (8,037 rows), score `outcome_val` (1,013 rows).
* **forward**: fit on train rows starting <= 2010 (6,885), score all labeled rows starting 2011-2013 (1,285).
* Validation labels are never used for fitting in either split (asserted below); the Kaggle fit uses train + val.
* Paired bootstrap: 2,000 resamples of evaluation **trials** (clustered by `trial_id`), differences vs a reference.
* HINT cannot be scored on validation: its checkpoints were trained on the same benchmark trials."""))
C.append(code("""SPLITS = dict(schemes(frame))
for name, (fit_rows, eval_rows) in SPLITS.items():
    assert (split[fit_rows] == "train").all() and not np.isnan(y[fit_rows]).any()
    shared = len(set(tid[fit_rows]) & set(tid[eval_rows]))
    print(f"{name:8s}: fit {len(fit_rows):5d} rows, evaluate {len(eval_rows):5d} rows, "
          f"eval success rate {y[eval_rows].mean():.3f}, trial ids shared with fit rows: {shared}")"""))

C.append(md("""## 3. Midterm, model A and model B

Components (all fit on the fitting rows only): `lr` = Midterm TF-IDF logistic regression; `trees` = Midterm boosting on
100 TF-IDF SVD components + count features (5 seeds); `trees+` = the same plus 32 PCA components of the standardized
embeddings; `mlp` = PyTorch MLP on the embeddings (5 seeds, early stopping on a grouped 10% split of fitting rows).

* **Midterm** = logit average 0.7 `lr` + 0.3 `trees`
* **A** = 0.7 `lr` + 0.3 `trees+`
* **B** = 0.8 A + 0.2 `mlp`  (i.e. 0.56 lr + 0.24 trees+ + 0.20 mlp)"""))
C.append(code("""COMP, PREDS = {}, {}
for name, (fit_rows, eval_rows) in SPLITS.items():
    COMP[name] = components(frame, E, fit_rows, eval_rows)
    c = candidates(COMP[name])
    PREDS[name] = {"Midterm": c["Midterm"], "A": c["Midterm LR + emb trees"],
                   "B": c["Midterm LR + emb trees + MLP 0.2"], "MLP alone": c["MLP alone"]}
    print(f"{name} done ({time.time() - t0:.0f}s)")

rows, boots = [], []
for name, (fit_rows, eval_rows) in SPLITS.items():
    yt = y[eval_rows]
    rows += [{"split": name, "model": k, **score(yt, p)} for k, p in PREDS[name].items()]
    boots.append(bootstrap(yt, PREDS[name], tid[eval_rows], base="Midterm").assign(split=name))
main = pd.DataFrame(rows).pivot_table(index="model", columns="split", values=["log_loss", "roc_auc"], sort=False)
display(main.round(4))
b = pd.concat(boots)
display(b[["split", "candidate", "d_logloss", "d_logloss_lo", "d_logloss_hi", "p_better", "d_auc"]].round(4))"""))

C.append(md("""**Observations.** On the official split A and B are within noise of the Midterm (B: +0.0015, 95% CI
[-0.0041, +0.0071]). On the forward split, which looks like the test set (later trials), B is clearly better: -0.0088
log loss (CI [-0.0130, -0.0049], better in 100% of resamples) and +0.015 AUC. The MLP alone is much worse than the
Midterm on the official split, yet it improves the blend: it makes different mistakes from the word-based model,
and averaging models with different errors reduces variance. Because the two splits disagree on size of the gain, we
use the forward split to choose among models (test trials start in 2014-2021) and the official split as a check that
the official score does not get clearly worse."""))
C.append(md("## 4. Where B gains: per phase (forward split)"))
C.append(code("""fit_rows, eval_rows = SPLITS["forward"]
ph, yt = frame["phase"].values[eval_rows], y[eval_rows]
per = []
for p in PHASES:
    m = ph == p
    per.append({"phase": p, "rows": m.sum(), "success_rate": yt[m].mean(),
                **{f"{k} log loss": log_loss(yt[m], v[m]) for k, v in PREDS["forward"].items() if k != "MLP alone"}})
per = pd.DataFrame(per); per["B - Midterm"] = per["B log loss"] - per["Midterm log loss"]
display(per.round(4))"""))

C.append(md("""**Observations.** B is better in every phase. The gain is largest in Phase I (-0.016), the phase with the
fewest training rows (1,012), where a representation that carries over between related wording helps most."""))
C.append(md("""## 5. Ablations

Every row is a controlled comparison against a matched reference (Midterm or B) on both splits.
Jacob's scripts: `part2_ablation.py`, `part2_sweep.py`, `part2_rates.py`, `part2_timeshift.py`, `part2_embed_eval.py`,
`part2_mlp.py`. Duaa's scripts (in `experiments/`): `experiments/admet/run_admet.py`, `experiments/multitask/part2_multitask.py`,
`experiments/multitask/part2_paper_ideas.py`, `experiments/multitask/part2_stack.py`, `experiments/finetune/eval_finetune.py`."""))
C.append(code("""if RERUN_ABLATIONS:   # optional, ~15 min; rewrites the CSVs read below
    sys.path.insert(0, "experiments/admet")
    for script in ["experiments/multitask/part2_multitask.py", "experiments/multitask/part2_paper_ideas.py"]:
        %run {script}

# Jacob: feature-block ablations and the blend sweep (official / forward log loss of the blend)
abl = pd.read_csv("results/ablation_blocks.csv").query("model == 'blend'")
display(abl.pivot_table(index="config", columns="scheme", values="log_loss", sort=False).round(4).head(12))
rates_ = pd.read_csv("results/rates_ablation.csv").query("model == 'blend'")
display(rates_.pivot_table(index="variant", columns="scheme", values="log_loss", sort=False).round(4))
display(pd.read_csv("results/timeshift_backtest.csv").groupby("correction")[["log_loss", "roc_auc"]].mean().round(4))"""))
C.append(code("""# Duaa: chemistry (vs Midterm), multi-task / fingerprints on B, paper ideas (vs B); forest plot of forward changes
adm = pd.read_csv("experiments/admet/results/admet_bootstrap.csv").assign(reference="Midterm")
mt = pd.read_csv("experiments/multitask/results/multitask_bootstrap.csv").query("base == 'B'").assign(reference="B")
pi = pd.read_csv("experiments/multitask/results/paper_ideas_bootstrap.csv").assign(reference="B")
adm = adm.rename(columns={"variant": "candidate", "lo": "d_logloss_lo", "hi": "d_logloss_hi"})
keep_mt = ["B + fingerprints in trees", "B with multi-task MLP (aux 0.3)", "B with multi-task MLP (aux 1.0)"]
keep_pi = ["B with trees + topic", "B with trees + sims", "B with LIFTED-style MLP", "B + topic+sims + LIFTED MLP"]
abl_all = pd.concat([adm, mt[mt.candidate.isin(keep_mt)], pi[pi.candidate.isin(keep_pi)]])
abl_all = abl_all[["reference", "scheme", "candidate", "d_logloss", "d_logloss_lo", "d_logloss_hi", "p_better"]]
display(abl_all.pivot_table(index=["reference", "candidate"], columns="scheme", values="d_logloss", sort=False).round(4))

f = abl_all[abl_all.scheme == "forward"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
yy = np.arange(len(f))[::-1]
for yi, r in zip(yy, f.itertuples()):
    col = "#2a7a2a" if r.d_logloss_hi < 0 else "#555555"   # green = interval excludes zero
    ax.errorbar(r.d_logloss, yi, xerr=[[r.d_logloss - r.d_logloss_lo], [r.d_logloss_hi - r.d_logloss]],
                fmt="o", color=col, ms=4, capsize=2)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels([f"{c}  [vs {r}]" for c, r in zip(f.candidate, f.reference)], fontsize=7)
ax.set_xlabel("change in forward log loss (95% CI); negative = better", fontsize=8)
fig.tight_layout(); fig.savefig("figures/part2_ablation_forest.png", dpi=200); plt.show()"""))

C.append(md("""**Observations.** Only molecular fingerprints on the Midterm improved the forward split with an interval that
excludes zero (-0.0020). Every addition to B (fingerprints, multi-task stopping-reason head, SPOT-style topics,
MEXA-CTP-style similarities, LIFTED-style training) was neutral or worse: once B has the embeddings, these ideas add
little that is new. Jacob's ablations show the same for ICD prefixes, drug knowledge, history rates and year
corrections. We kept B's simpler design."""))
C.append(md("## 6. Stopping-reason errors: Midterm vs + molecular fingerprints"))
C.append(code("""re_ = pd.read_csv("experiments/admet/results/reason_errors.csv")
display(re_[["scheme", "group", "n", "with molecule", "Midterm", "+ fingerprints"]])"""))

C.append(md("""## 7. Fine-tuned BiomedBERT

End-to-end fine-tuning (Colab T4) of `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` on one 512-token
input per trial (phase detail, diseases, drugs, then inclusion and exclusion criteria), 3 epochs, lr 2e-5, best
checkpoint and temperature from a grouped 10% split of the fitting rows, 3 seeds per run. Seeds are averaged in logit
space. The blend weight was chosen on the forward split before any Kaggle submission."""))
C.append(code("""FT = "experiments/finetune/predictions"
def finetuned(run):
    s = pd.concat([pd.read_csv(f"{FT}/{run}_seed{k}.csv").set_index("ID")["prob"] for k in range(3)], axis=1)
    return s, pd.Series(sigmoid(s.apply(logit).mean(axis=1)), index=s.index)

W = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
sweep, seed_rows, ft_boot = [], [], []
for name, (fit_rows, eval_rows) in SPLITS.items():
    ids, yt = frame["ID"].values[eval_rows], y[eval_rows]
    seeds, ft = finetuned(name); seeds, ft = seeds.reindex(ids), ft.reindex(ids).values
    assert not np.isnan(ft).any()
    seed_rows += [{"split": name, "seed": k, "log_loss": log_loss(yt, seeds.iloc[:, k])} for k in range(3)]
    sweep += [{"split": name, "weight": w, "log_loss": log_loss(yt, sigmoid((1 - w) * logit(PREDS[name]["B"]) + w * logit(ft)))}
              for w in W]
    cands = {"B": PREDS[name]["B"], "fine-tuned alone": ft,
             "B + fine-tuned 0.2": sigmoid(0.8 * logit(PREDS[name]["B"]) + 0.2 * logit(ft))}
    ft_boot.append(bootstrap(yt, cands, tid[eval_rows], base="B").assign(split=name))
    print(name, "corr(B, fine-tuned) on logits:", np.corrcoef(logit(PREDS[name]["B"]), logit(ft))[0, 1].round(3))
display(pd.DataFrame(seed_rows).pivot(index="seed", columns="split", values="log_loss").round(4))
sweep = pd.DataFrame(sweep); display(sweep.pivot(index="weight", columns="split", values="log_loss").round(4))
display(pd.concat(ft_boot)[["split", "candidate", "d_logloss", "d_logloss_lo", "d_logloss_hi", "p_better"]].round(4))

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
for ax, name in zip(axes, ["forward", "official"]):
    s = sweep[sweep.split == name]
    ax.plot(s.weight, s.log_loss, "o-", color="#4C72B0"); ax.axvline(0.2, ls="--", color="0.6", lw=0.8)
    ax.set_title(name, fontsize=9); ax.set_xlabel("fine-tuned weight in blend", fontsize=8)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("log loss", fontsize=8)
fig.tight_layout(); fig.savefig("figures/part2_finetune_weight.png", dpi=200); plt.show()"""))

C.append(md("""**Observations.** Fine-tuned BiomedBERT alone is worse than B on both splits and unstable across seeds (forward
0.525-0.543): 8,000 trials is little data to fine-tune 110M parameters, and 34% of trials had their criteria cut at
512 tokens. But its predictions correlate only 0.81-0.88 with B's, so a small share adds new information: at 20% the
forward split improves slightly (-0.0010, CI crosses zero) while the official split worsens (+0.0022). On Kaggle the
blend scored 0.58211 vs 0.58671 for B. The 20% weight was chosen on the forward split before submitting."""))
C.append(md("""## 8. Final model and Kaggle

Final model: **B + 20% fine-tuned BiomedBERT** (logit space). B is refit on train + val (Jacob's `part2_final.py`
test run, reproduced here), the fine-tuned model was refit on train + val in Colab. We also check that the file
matches the one submitted to Kaggle."""))
C.append(code("""fit_rows, test_rows = np.flatnonzero(np.isin(split, ["train", "val"])), np.flatnonzero(split == "test")
ct = candidates(components(frame, E, fit_rows, test_rows))
B_test = pd.Series(ct["Midterm LR + emb trees + MLP 0.2"], index=frame["ID"].values[test_rows])
saved = pd.read_csv("results/final_test_preds.csv").set_index("ID")["Midterm LR + emb trees + MLP 0.2"]
print("B test: max |refit - saved| =", np.abs(B_test - saved.reindex(B_test.index)).max().round(4),
      "(small differences come from MLP nondeterminism)")

_, ft_test = finetuned("test")
sample = pd.read_csv(f"{DATA}/sample_submission.csv")
b, f = saved.reindex(sample.ID).values, ft_test.reindex(sample.ID).values   # the saved B is what was submitted
final = pd.DataFrame({"ID": sample.ID, "label": sigmoid(0.8 * logit(b) + 0.2 * logit(f))})
assert final.label.notna().all() and len(final) == 1500
final.to_csv("cache/part2_final_rebuilt.csv", index=False)
sub = pd.read_csv("submissions/part2_final_submission.csv")
print("matches the submitted file:", np.allclose(final.label, sub.label))

kaggle = pd.DataFrame([
    ("Pretrained HINT (Part 1 competition)", 0.61076),
    ("Midterm", 0.594),
    ("A: emb PCA in trees", 0.59208),
    ("B: A + embedding MLP 0.2", 0.58671),
    ("Final: B + fine-tuned BiomedBERT 0.2", 0.58211)], columns=["model", "public Kaggle log loss"])
display(kaggle)"""))
C.append(code("""# HINT vs our final predictions on the same 1,500 test trials (no labels: distributions only)
hint = pd.read_csv("submissions/hint_part1_submission.csv").set_index("ID").iloc[:, 0]
cmp_ = frame.loc[split == "test", ["ID", "phase"]].set_index("ID")
cmp_["HINT"], cmp_["final"] = hint.reindex(cmp_.index), final.set_index("ID").label.reindex(cmp_.index)
base = frame[split != "test"].groupby("phase")["label"].mean().rename("labeled success rate")
dist = cmp_.groupby("phase")[["HINT", "final"]].agg(["mean", "std"])
dist.columns = [f"{m} {s}" for m, s in dist.columns]
display(dist.join(base).round(3))
print("Spearman by phase:", {p: round(cmp_[cmp_.phase == p][["HINT", "final"]].corr("spearman").iloc[0, 1], 3) for p in PHASES})
print(f"total runtime {time.time() - t0:.0f}s")"""))

C.append(md("""## 9. Answers to the Part 2 questions

**Final model and why we chose it.** Our final model is **B + 20% fine-tuned BiomedBERT** (logit average; B = 0.56
Midterm logistic regression + 0.24 trees with embedding PCA + 0.20 embedding MLP). We chose it on the forward split,
which matches the test setting (later trials), before submitting to Kaggle. It has the best forward log loss in the
sweep (0.5105) and the best public Kaggle score (0.58211). B alone is our fallback: its forward gain over the
Midterm is clearly significant, while the extra gain from fine-tuning is small and its interval crosses zero.

**1. Limitations of the Midterm model that motivated the change.**
- *Exact-word features.* TF-IDF only matches words seen in training. Test trials start in 2014-2021, with new
  drugs and new wording, so exact-word matches carry over poorly (Section 1).
- *Shared vocabulary.* Both components use the same TF-IDF features. Their validation residuals were highly correlated (0.97, Notebook 2), partly because both residuals use the same outcomes.
- *Limited semantic information.* Different terms for the same condition may share no words. The Midterm also missed 65% of efficacy failures. The stopping-reason analysis cannot establish why it missed them.
- *Temporal evaluation.* The Midterm used grouped cross-validation and forward splits. We retained a chronological check because the official split alone does not test transfer to later years.

**2. Gains of the final model.**
- *Predictive:* forward log loss 0.5204 -> 0.5116 for B (-0.0088, CI [-0.0130, -0.0049]) and 0.5105 with
  fine-tuning; forward AUC 0.778 -> 0.793; better in every phase, most in Phase I. Kaggle: Midterm 0.594 -> B
  0.58671 -> final 0.58211.
- *Structural:* the final model adds two representations that do not depend on exact words: frozen PubMedBERT
  embeddings of each part of the trial, and an end-to-end fine-tuned BiomedBERT. They make different errors from the
  word model (correlation 0.81-0.88), and averaging different errors reduces variance.

**3. Why the final model may outperform HINT** (public log loss 0.58211 vs 0.61076 across the same 1,500 test rows).
- *Calibration.* We ran HINT without recalibration. Its Phase I mean was 0.494 versus 0.583 for our model and 0.567 observed on labeled Phase I rows. The Phase III means were both about 0.71 (Spearman 0.71). These comparisons alone cannot identify the phase responsible for the loss difference.
- *Molecular inputs.* Notebook 2 found a single SMILES string in 571 rows, all listing placebo. It was the only distinct string for 235 rows (15.7%), including rows naming different active drugs. HINT may therefore lack information about the intervention even where a structure is present.
- *Selection and averaging.* We used forward log loss to choose the final blend, matching the ordering of training and test years. Combining lexical and neural predictions can reduce the impact of individual errors when the models disagree.
- *Limit.* Without test outcomes we cannot quantify how much each factor contributed.

**Leakage checks.** Validation labels are never used to fit any model in the official split; the forward split fits
only on train rows starting by 2010; no trial id appears in both fitting and scoring rows (Section 2). We did not use
published statistics of the benchmark's test set."""))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "3_part2_final_model.ipynb")
print("written", len(C), "cells")

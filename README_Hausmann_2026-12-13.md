# Part 2 progress notes: Hausmann, 2026-12-13

Work so far on **Part 2 (improving clinical trial outcome prediction)**, on branch `hausmann-part2-features`. This is still in progress; the next steps are at the end.

**Main finding so far:** adding HINT-style knowledge (the ICD hierarchy, drug targets and pathways, historical success rates, time-trend corrections) to our Midterm TF-IDF model **does not help**. Our text features already carry that information. **Pretrained PubMedBERT embeddings do help**, mainly on *future* trials, which is what the Kaggle test set contains (every test trial starts 2014–2021).

**Kaggle scores (log loss on the same 1,500 test trials; lower is better):**

| Model | Competition | Kaggle log loss |
|---|---|---|
| HINT, pretrained, no retraining (`final/submissions/hint_part1_submission.csv`) | Part 1 | 0.61076 |
| Midterm Part 2 model (original Midterm submission) | Midterm | 0.594 |
| A: Midterm + embedding trees (`final/submissions/part2_emb_trees.csv`) | Part 2 | 0.59208 |
| **B: A + embedding MLP, weight 0.2** (`final/submissions/part2_emb_trees_mlp02.csv`) | Part 2 | **0.58671** ← current pick for the final Part 2 submission |

**Ranking: HINT (0.611) > Midterm (0.594) > A (0.592) > B (0.587).** The final model beats both the Midterm and HINT.

- The Part 2 ranking (B < A < Midterm) matches our **time-shifted** evaluation; the official train→val split had rated A, B and the Midterm about equal. Details are in Section 3, "Final candidates".
- **HINT scores worst.** Its checkpoints were trained on trials before 2014, and it predicts lower than our models on the 2014–2021 test trials (Phase I mean 0.49 vs 0.59), while success rates kept rising (Experiment 3). Our models learn the rising trend from newer drugs and wording in the text.
- Caveat: the Midterm's 0.594 comes from the Midterm competition. It has the same test IDs, but if either leaderboard scores only part of the test set, the numbers aren't perfectly comparable.

---

## 1. Setup (to reproduce)

### Data
Download both Kaggle zips into `data/` (git ignores this folder):
```
data/part1/   outcome_{train,val,test}.csv, hint_smiles.csv, stopping_reason_{train,val}.csv, sample_submission.csv
data/part2/   outcome_{train,val,test}.csv, sample_submission.csv
```
The Part 1 and Part 2 `outcome_*.csv` and `sample_submission.csv` files are **byte-for-byte identical**, so everything below uses `data/part1/`. Rows: 8,037 train, 1,013 val, 1,500 test.

### Python environment
```bash
python3 -m venv .venv
# GPU (NVIDIA driver with CUDA 12.x): install PyTorch from the CUDA 12.6 index FIRST.
# A plain `pip install torch` gets a CUDA 13 build that fails on 12.x drivers.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install sentence-transformers          # only needed for the embedding experiments
.venv/bin/python -m ipykernel install --user --name aml-final --display-name "Python (aml-final)"
```
Run every script from inside `final/`, e.g. `cd final && ../.venv/bin/python part2_ablation.py`.

---

## 2. Evaluation protocol

Every experiment is scored with **log loss** (the Kaggle metric), **ROC-AUC** and **ECE** (expected calibration error), in two ways:

| Name | Fit on | Score on | Why |
|---|---|---|---|
| **Official** | `outcome_train` (8,037) | `outcome_val` (1,013) | What the handout asks for. Train and val cover the same years (1993–2013). |
| **Time-shifted** ("forward") | train trials that started ≤ 2010 (6,885) | train + val trials from 2011–2013 (1,285) | The Kaggle test set is **entirely 2014–2021**, so this checks whether a gain carries over to future trials. |

All models build on the Midterm blend: **0.7 × TF-IDF logistic regression (C=2) + 0.3 × HistGradientBoosting on 100 SVD components**, averaged in logit space. `final/part2_features.py` reproduces it exactly (official val log loss **0.5516**, AUC **0.788**, matching Part 1 Q3).

Why the time-shifted check matters: success rates rise steadily over time (train + val):

| Start years | Phase I | Phase II | Phase III |
|---|---|---|---|
| ≤ 2000 | 0.19 | 0.17 | 0.31 |
| 2004–05 | 0.44 | 0.41 | 0.61 |
| 2008–09 | 0.56 | 0.48 | 0.68 |
| 2012–13 | 0.66 | 0.63 | 0.90 |

Test trials by start year: 2014: 484, 2015: 457, 2016: 296, 2017: 200, 2018: 54, 2019–2021: 9.

---

## 3. Experiments and results

### Experiment 1: ICD hierarchy and drug-knowledge blocks as extra TF-IDF features
*Code: `part2_features.py`, `part2_ablation.py` → `results/ablation_blocks.csv`*

HINT-inspired blocks, each its own TF-IDF matrix with its own weight:
- **ICD prefixes:** each code expanded into its ancestors (`E11.65` → `E`, `E11`, `E11.6`, `E11.65`). A bag-of-words stand-in for HINT's GRAM.
- **Drug knowledge:** `drug_targets`, `drug_actions`, `drug_pathways`, `matched_drugs`, plus a has-drug-info flag (only 46% of trials have these). A stand-in for HINT's drug-knowledge modules.

Blend log loss (1 tree seed):

| Configuration | Official | Time-shifted |
|---|---|---|
| **Midterm** | **0.5519** | **0.5191** |
| + ICD prefixes | 0.5712 | 0.5300 |
| + drug knowledge | 0.5657 | 0.5361 |
| + both | 0.5725 | 0.5437 |
| + both, new blocks × 0.5 | 0.5600 | 0.5277 |

**Every block made things worse.** The likely causes: the Midterm text already contains the exact ICD codes and drug names, so the new blocks add thousands of correlated columns that the C=2 regularization doesn't account for, and in the trees they take SVD components away from the criteria text.

### Experiment 1b: smaller block weights, tuned C, and trees kept unchanged
*Code: `part2_sweep.py` → `results/sweep_lr.csv`, `results/sweep_blend.csv`*

Regression only (log loss):

| Configuration | Official | Time-shifted |
|---|---|---|
| Midterm regression, C = 2 | 0.5540 | 0.5243 |
| Midterm regression, **C = 4** (no new blocks) | 0.5509 | 0.5234 |
| Best with blocks (both × 0.1, C = 4 / ICD × 0.2, C = 2) | 0.5496 | 0.5233 |

Blended with the unchanged Midterm trees: official **0.5524 → 0.5477**, time-shifted **0.5191 → 0.5184**.

**Takeaway:** with weights of 0.1–0.2 the blocks stop hurting, but most of the gain comes from changing C, not from the new information (about +0.001 beyond that). C = 4 also lowers time-shifted AUC (0.770 → 0.765), so it isn't clearly better either.

### Experiment 2: historical success rates (target encoding) for the trees
*Code: `part2_rates.py` → `results/rates_ablation.csv`*

For each key (ICD letter, stem and full code; target; pathway; action; drug name), the smoothed success rate of the *other* training trials with that key: `(successes + 10 × prior) / (n + 10)`. Summarized per trial as mean, max, min and log(count); disease stems also get a phase-specific rate. This is the analogue of HINT's disease-risk module. Rates are computed **out-of-fold** (5 folds grouped by `trial_id`, since 502 trials appear once per phase) to avoid leakage. Check: each feature's out-of-fold training AUC matches its validation AUC.

Alone, each feature is fairly strong (e.g. the phase-specific disease rate has AUC 0.715 and the drug-name rate 0.715), but:

| Tree variant | Official, trees | Official, blend | Time-shifted, trees | Time-shifted, blend |
|---|---|---|---|---|
| **Midterm trees** | **0.5714** | **0.5516** | **0.5287** | **0.5198** |
| + disease rates | 0.5790 | 0.5531 | 0.5330 | 0.5202 |
| + drug rates | 0.5751 | 0.5520 | 0.5362 | 0.5216 |
| + all rates | 0.5810 | 0.5529 | 0.5384 | 0.5212 |

**No gain.** The rates repeat what the text components already encode, with extra noise. One side effect: on the time-shifted set they improved calibration (trees ECE 0.043 → 0.019) while making ranking worse.

### Experiment 3: time-shift corrections
*Code: `part2_timeshift.py` → `results/timeshift_backtest.csv`, `results/timeshift_calibration.csv`*

Backtests: fit on train + val trials up to a cutoff year, score the next 3 years.

| Correction | 2007 | 2009 | 2010 | Mean |
|---|---|---|---|---|
| **None (Midterm)** | 0.5867 | 0.5489 | 0.5159 | **0.5505** |
| Trend shift (per-phase logistic trend extrapolated to each trial's start year) | 0.6326 | 0.5763 | 0.5350 | 0.5813 |
| Trend shift × 0.5 | 0.5980 | 0.5536 | 0.5177 | 0.5564 |
| Start year as a regression feature | 0.5932 | 0.5504 | 0.5157 | 0.5531 |
| Recency weighting, exp((year − cutoff) / 4) | 0.5858 | 0.5498 | 0.5127 | 0.5494 |
| *Oracle: shift to the true future rate (upper bound)* | *0.5864* | *0.5474* | *0.5093* | *0.5477* |

**The Midterm is already well calibrated for future years.** Its average prediction follows the rising success rate, because newer trials use newer drugs and different wording. The explicit trend shift counts the trend twice and overshoots by about 0.1. Even a perfect calibration fix (the oracle) gains only about 0.003. The one visible gap is Phase III at the 2010 cutoff (predicted 0.76 vs actual 0.83).

This also helps explain why we should beat HINT: HINT's checkpoints were trained on trials before 2014, and on the test set it predicts *lower* than our Midterm (Part 1 Q2).

### Experiment 4: pretrained PubMedBERT embeddings ✅
*Code: `part2_embed.py` (computes and caches embeddings) and `part2_embed_eval.py` → `results/embed_eval.csv`*

Following HINT, the criteria are split into **Inclusion** and **Exclusion** sections and then into bullet items. Each distinct item is embedded with **`NeuML/pubmedbert-base-embeddings`** (a sentence-transformers model, 768 dimensions) and averaged per section. The disease list and drug list get one embedding each. The result is 4 × 768 features per trial, cached in `data/embeddings/*.npy`. **These files are committed on this branch**, so after pulling there's no need to rerun the embedding step. On a GTX 1650 it took about 55 minutes (roughly 400k criterion items).

| Model | Official log loss | Time-shifted log loss | Official AUC | Time-shifted AUC |
|---|---|---|---|---|
| Midterm blend | 0.5516 | 0.5198 | 0.788 | 0.779 |
| Midterm regression | 0.5529 | 0.5244 | 0.787 | 0.770 |
| Midterm trees | 0.5714 | 0.5287 | 0.764 | 0.763 |
| Embeddings, logistic regression (C = 0.01) | 0.6706 | 0.5784 | 0.712 | 0.737 |
| **Embeddings, PyTorch MLP** (1 hidden layer of 256, dropout, early stopping, 5 seeds) | 0.5980 | 0.5202 | 0.740 | 0.778 |
| TF-IDF + embeddings in one regression (× 0.02) | 0.5713 | 0.5104 | 0.769 | 0.784 |
| TF-IDF + embeddings in one regression (× 0.05) | 0.6129 | 0.5374 | 0.747 | 0.766 |
| Trees + 32 PCA components of the embeddings | 0.5708 | 0.5177 | 0.768 | 0.776 |
| **Midterm regression + (trees + embedding PCA)** | **0.5504** | 0.5154 | **0.789** | 0.784 |
| Midterm + MLP (weight 0.2) | 0.5543 | 0.5140 | 0.785 | 0.789 |
| Midterm + MLP (weight 0.3) | 0.5569 | 0.5122 | 0.782 | 0.793 |
| **Midterm + MLP (weight 0.4)** | 0.5603 | **0.5112** | 0.778 | **0.795** |

**Takeaways:**
- **The embedding MLP alone matches the full Midterm blend on future trials** (0.5202 vs 0.5198) but is much worse on the official split. TF-IDF memorizes exact words and drug names, which work when val looks like train but go stale over time; embeddings capture meaning, which carries across years.
- **Blending the MLP with the Midterm** gives the best time-shifted result: log loss −0.009, AUC +0.016. It costs a little on the official split.
- **Adding embedding PCA components to the trees** improves *both* evaluations. It's the safest gain.
- Putting embeddings directly into the TF-IDF regression is unstable (fine at × 0.02, bad at × 0.05). We'll drop it.
- The time-shifted set has 1,285 trials, so gains under ~0.005–0.01 may be noise. See the bootstrap intervals below.

### Final candidates: bootstrap confidence intervals and Kaggle submissions
*Code: `part2_final.py` → `results/final_scores.csv`, `results/final_bootstrap.csv`, `results/final_preds_{official,forward}.csv`, `results/final_test_preds.csv`*

Components use the Midterm settings: TF-IDF regression with C = 2, boosting averaged over 5 seeds, MLP over 5 seeds. **A** = 0.7 × Midterm regression + 0.3 × (trees + 32 embedding PCA components). **B** = 0.8 × A + 0.2 × embedding MLP. All averages are in logit space. Confidence intervals come from a **paired bootstrap against the Midterm** (2,000 resamples, clustered by `trial_id`). For the test submissions, every model is refit on train + val (9,050 trials).

| Candidate | Official log loss | Change vs Midterm (95% CI) | Time-shifted log loss | Change vs Midterm (95% CI) | Kaggle |
|---|---|---|---|---|---|
| Midterm | 0.5516 | — | 0.5191 | — | 0.594 |
| **A** | 0.5510 | −0.001 (−0.004, +0.003) | 0.5152 | **−0.004 (−0.007, −0.001)** | 0.59208 |
| **B** (MLP weight 0.2) | 0.5543 | +0.003 (−0.003, +0.008) | 0.5109 | **−0.008 (−0.012, −0.004)** | **0.58671** |
| A + MLP, weight 0.3 | 0.5571 | +0.006 (−0.002, +0.013) | 0.5097 | −0.009 (−0.015, −0.004) | not submitted |
| A + MLP, weight 0.4 | 0.5607 | +0.009 (+0.000, +0.018) | 0.5093 | −0.010 (−0.017, −0.003) | not submitted |

Time-shifted AUC change for B: +0.014 (+0.007, +0.021).

- On future trials, every embedding candidate beats the Midterm, and the intervals exclude zero. On the official split, A and B are statistically tied with the Midterm; only weight 0.4 is clearly worse.
- **The Kaggle results follow the time-shifted ranking.** B's Kaggle gain (−0.007) is close to its time-shifted estimate (−0.008). This supports selecting models on the time-shifted evaluation, since the test set is 2014–2021.
- Pipeline check: our Midterm refit's test predictions correlate 0.998, ID by ID, with the original Midterm submission.
- On test, A and B have about the same average prediction per phase as the Midterm. The gain comes from better ranking, not from a shifted base rate.

### Experiment 5: improved PyTorch MLP architectures (no gain over B)
*Code: `part2_mlp.py` → `results/mlp_scores.csv`, `results/mlp_bootstrap.csv`, `results/mlp_test_preds.csv`*

We replaced B's MLP with richer designs, keeping A fixed (its saved predictions), and compared each inside the blend (0.8 or 0.7 × A + 0.2 or 0.3 × MLP) against B. The designs:
- **flat:** one MLP on the concatenated inputs
- **parts:** a small encoder (Linear → GELU → dropout) per input part (inclusion, exclusion, diseases, drugs, and optionally a TF-IDF part = 100 SVD components + count features), concatenated with the phase one-hot and passed to a shared head. Loosely mirrors HINT's per-component encoders.
- **parts+heads:** the same, with a separate output unit per phase

All use 5 seeds, AdamW, and early stopping on a grouped 10% split.

| MLP design | Alone: official | Alone: time-shifted | In blend (w = 0.2) vs B: official | In blend (w = 0.2) vs B: time-shifted |
|---|---|---|---|---|
| flat, embeddings (≈ B's MLP) | 0.5975 | **0.5200** | +0.0001 (−0.001, +0.001) | −0.0001 (−0.001, +0.001) |
| flat, embeddings + TF-IDF | 0.5977 | 0.5190 | +0.0003 | +0.0001 |
| parts, embeddings | 0.5964 | 0.5234 | 0.0000 | +0.0013 (+0.000, +0.003) |
| parts, embeddings + TF-IDF (encoder 32 / 64 / 128; dropout 0.3 / 0.5) | 0.5906–0.5949 | 0.5203–0.5237 | −0.0008 to +0.0002 | +0.0008 to **+0.0020 (+0.001, +0.003)** |
| **parts+heads, embeddings + TF-IDF** | **0.5840** | 0.5226 | −0.0015 (−0.004, +0.001) | +0.0016 (−0.000, +0.003) |

(Alone = log loss of the MLP by itself. Blend columns = change in log loss vs B, with 95% bootstrap intervals; negative is better.)

- **Reproducibility check:** the flat embeddings-only design reproduces B to within 0.0001.
- **The HINT-like design (parts+heads) is the best MLP on its own on the official split** (0.584 vs 0.598). Separate encoders per part plus phase-specific outputs fit the data better.
- **But it generalizes worse to future trials** (0.523 vs 0.520), and **no design improves the blend.** Several per-part variants are measurably worse than B on the time-shifted evaluation.
- **Why: diversity beats individual strength.** The blend gains from the MLP being *different* from the TF-IDF models. Adding TF-IDF inputs or capacity makes the MLP more like the Midterm: better alone, less complementary. The simple embeddings-only MLP stays the most different view.
- **Decision: keep B** as the final Part 2 submission.

---

## 4. Files (all in `final/` unless noted)

| File | What it does |
|---|---|
| `midterm_model.py` | Midterm Part 2 model (already in the repo) |
| `part2_features.py` | The Midterm blend with switchable feature blocks (ICD prefixes, targets, actions, pathways, drug names) and per-block weights |
| `part2_ablation.py` | Experiment 1: block ablation |
| `part2_sweep.py` | Experiment 1b: block weight / C sweep; blend with unchanged trees |
| `part2_rates.py` | Experiment 2: out-of-fold historical success-rate features |
| `part2_timeshift.py` | Experiment 3: time-shift backtests and corrections |
| `part2_embed.py` | Computes PubMedBERT embeddings into `data/embeddings/` (already done; the output is committed, see below) |
| `../data/embeddings/*.npy` | The PubMedBERT embeddings: `inclusion`, `exclusion`, `diseases`, `drugs` (10,550 × 768 each) and `ids` (trial IDs in row order); 125 MB, force-added |
| `part2_embed_eval.py` | Experiment 4: embedding models and blends (includes the PyTorch MLP) |
| `part2_final.py` | Final candidates: both evaluations with bootstrap CIs, plus the train+val refit and test predictions |
| `part2_mlp.py` | Experiment 5: improved MLP architectures inside the blend (run after `part2_final.py`; it reads its saved predictions) |
| `submissions/part2_emb_trees.csv` | Kaggle submission A (0.59208) |
| `submissions/part2_emb_trees_mlp02.csv` | Kaggle submission B (0.58671) |
| `results/*.csv` | Result tables for every experiment (see the note below) |
| `../requirements.txt` | Package list; the first line explains the GPU PyTorch install |

Approximate runtimes on a laptop (12 cores, ~4 GB RAM available to WSL, GTX 1650): ablation ~15 min, sweep ~25 min, rates ~4 min, time-shift ~13 min, embedding ~55 min (GPU), embedding eval ~15 min, final candidates ~10 min, MLP architectures ~8 min.

**Note:** the repo's `.gitignore` excludes `*.csv` outside `final/submissions/`. The `final/results/*.csv` tables were force-added (`git add -f`), so they're on this branch, about 1.3 MB; `.gitignore` itself is unchanged. If you rerun a script, add its updated CSVs with `git add -f` too. The `.log` files are not committed. The embeddings (`data/embeddings/*.npy`, 125 MB) are also force-added on this branch, so a pull gives you everything needed to run `part2_embed_eval.py`, `part2_final.py` and `part2_mlp.py`. Please **don't regenerate and recommit them**: every recommit adds another 125 MB to the repo history permanently. The rest of `data/` (the Kaggle CSVs) is still ignored; download those from Kaggle.

---

## 5. Part 1: HINT's Kaggle score for Q2 (suggested edit, *not* on this branch)

HINT scored **0.61076** on Part 1 Kaggle. The Q2 TODOs in the Part 1 answers still need it. **These edits are deliberately left out of this branch** to avoid conflicts with the Part 1 files on `main`. Whoever owns Part 1 can apply them to all three copies (`final/part1_answers.md`, `final/part1_answers.tex`, `final/part1_complete.ipynb`):

1. **Score table:** replace "TODO: fill in after submitting" for Pretrained HINT with **0.611**.
2. **Last observation bullet** (replace "TODO after Kaggle…") with this suggested text: *Our Midterm model wins on Kaggle: 0.594 against 0.611 for HINT. This fits the points above. HINT's checkpoints were trained on trials before 2014, and success rates kept rising afterwards, so HINT's lower predictions (most clearly in Phase I, mean 0.49 against our 0.59) sit further below the actual rates of the 2014–2021 test trials. Our model learns the rising trend from newer drugs and wording in its features (see the Part 2 time-shift backtests). The test labels are hidden, so we cannot split the gap by phase.*

These were the last TODOs in the Part 1 answers.

---

## 6. Branch status

Pushed as branch **`hausmann-part2-features`** (created from `main`), for the group meeting on 2026-12-14. `main` is unchanged.

- **Added on this branch:**
  - `README_Hausmann_2026-12-13.md` (this file)
  - `requirements.txt`
  - `final/part2_features.py`
  - `final/part2_ablation.py`
  - `final/part2_sweep.py`
  - `final/part2_rates.py`
  - `final/part2_timeshift.py`
  - `final/part2_embed.py`
  - `final/part2_embed_eval.py`
  - `final/part2_final.py`
  - `final/part2_mlp.py`
  - `final/submissions/part2_emb_trees.csv`
  - `final/submissions/part2_emb_trees_mlp02.csv`
  - `final/results/*.csv` (all result tables and saved predictions, force-added)
  - `data/embeddings/*.npy` (the PubMedBERT embeddings, 125 MB, force-added in a second commit)
- **Not changed:** no existing file is modified. The Part 1 Q2 edits are not included (see Section 5).
- **Not in git:**
  - `data/part1/`, `data/part2/` (the Kaggle CSVs)
  - `final/results/*.log`
  - `.venv/`

---

## 7. Next steps (still in progress)

Done:
- combined the embedding wins and added bootstrap confidence intervals
- submitted A and B to Part 2 Kaggle (B is the best, at 0.58671); Kaggle supports selecting models on the time-shifted evaluation
- tried richer PyTorch MLP architectures (Experiment 5): no gain over B

1. **Part 2 report figures** (each must be produced by code in `final/`): success rate by year and phase with the test period marked; official vs time-shifted results per experiment; bootstrap intervals for the final candidates with their Kaggle scores.
2. **Learned blend weights (stacking)** on out-of-fold predictions, replacing the hand-picked 0.7 / 0.3 / 0.2. Expected gain is small (~0.001). Stacking with teammates' Part 2 models may be the better use of it.
3. Possible extras: a second embedding model (e.g. SapBERT, which is quick on Colab), or attention over criterion items (needs re-embedding; Colab).
4. **Part 1 leftovers:** add HINT's score to Q2 (suggested text in Section 5); commit the completed data-conversion code in `part1_hint_inference.ipynb` (`to_hint_inputs` still raises `NotImplementedError` in the repo, although the predictions exist).
5. **Final Kaggle submission** on Part 2: B, unless a teammate's model or stacking beats it.
6. **Report** (CVPR template, ≤ 6 pages, due **Tue Dec 15, 11:59 PM ET**): Experiments 1–3 are ablation and insight material (why HINT-style knowledge doesn't help a bag-of-words model; why time-shift corrections aren't needed); Experiment 4 and the final candidates are the main gain, with the time-shifted vs official selection argument backed by Kaggle.

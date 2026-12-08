# Final Project: Part 1 answers (Q1 and Q2)

## Q1. HINT: architecture, input features, and how it differs from our Midterm model

**HINT** (Hierarchical Interaction Network; Fu et al., *Patterns* 2022) predicts whether a trial
meets its primary endpoint, with a separate model for each phase (I, II, III).

### Input features
| Trial component | Raw input | Encoder |
|---|---|---|
| Drug molecules | SMILES strings (`smiless`) | MPNN over each molecular graph, averaged over the trial's drugs |
| Target diseases | ICD-10 codes (`icdcodes`) | GRAM, which embeds codes using the ICD hierarchy, averaged over diseases |
| Eligibility criteria | Inclusion / exclusion text (`criteria`) | Clinical BERT sentence embeddings (the notebook uses a cached BioBERT version), aggregated |

### Architecture
1. **Input embeddings:** one embedding each for the molecules, the diseases and the criteria.
2. **Knowledge modules, pretrained on outside data:**
   - five ADMET modules (absorption, distribution, metabolism, excretion, toxicity) trained on wet-lab drug-property datasets, fed by the molecule embedding
   - a disease-risk module trained on historical trial success rates, fed by the disease embedding
3. **Aggregation nodes:**
   - a pharmacokinetics node combines the five ADMET embeddings
   - an interaction node combines the molecule, disease and criteria embeddings
   - an augmented-interaction node combines the interaction node with the disease-risk embedding
   - a prediction node combines the pharmacokinetics and augmented-interaction nodes
4. **Interaction graph:** the 13 nodes form a hierarchical graph. A graph convolutional network
   with a learned attention weight on each edge passes messages between them.
5. **Output:** sigmoid on the final prediction node, trained with binary cross-entropy end to end.
   An imputation module fills in the molecule embedding when a trial has no SMILES.

### How it differs from our Midterm Part 2 model
Our Midterm model averages two models in logit space:
- a TF-IDF logistic regression (weight 0.7) on criteria, diseases, drugs and ICD codes, with
  word 1- and 2-grams and one-hot (phase, phase detail) categories
- HistGradientBoosting (weight 0.3) on 100 SVD components of the TF-IDF matrix plus 6 count features

| | HINT | Our Midterm model |
|---|---|---|
| Model type | Deep graph neural network | Linear model plus gradient-boosted trees, blended |
| Drug information | Molecular structure (SMILES through an MPNN) | Drug names as words; SMILES unused |
| Criteria text | Pretrained BERT sentence embeddings | TF-IDF words and word pairs, trained from scratch |
| Disease information | ICD hierarchy (GRAM) plus learned disease risk | ICD codes and disease names as words |
| Outside knowledge | Pretrained ADMET and disease-risk modules | None; only the provided training data |
| Phases | Separate model and checkpoint per phase | One pooled model, words shared across phases, plus phase-tagged copies |
| Interactions | Modeled explicitly through graph nodes | Only implicitly, through the trees |
| Missing drugs | Imputation module | Text features are simply empty |
| Time shift | Single time split; random 9:1 validation split | Time-forward splits and grouped CV used for model selection |
| Training objective / metric | Binary cross-entropy; reported F1, ROC-AUC and PR-AUC | Log loss, used both for model selection and on Kaggle |
| Training here | Pretrained checkpoints, no retraining | Refit on train plus validation |

In short, HINT brings in biomedical prior knowledge (molecule structure, drug properties, the
disease hierarchy, pretrained language models) and models how trial components interact. Our
model is a simpler bag-of-words approach that learns only from this dataset, and we chose it by
validating on later years.

---

## Q2. Pretrained HINT on the test set vs. our Midterm Part 2 submission

**Setup.** We ran the three pretrained checkpoints in Colab without retraining
(`part1_hint_inference.ipynb`). For the format conversion we:
- merged `hint_smiles.csv` on `ID`
- split the rows by `phase`
- renamed `ID` → `nctid`, `phase_detail` → `phase` and `diseases_cleaned` → `diseases`
- passed each phase's 500 rows to that phase's checkpoint

Output: `submissions/hint_part1_submission.csv` (1,500 probabilities, in the Midterm test ID order).

### Kaggle log loss
| Model | Kaggle log loss |
|---|---|
| Pretrained HINT | **TODO: fill in after submitting** |
| Our Midterm Part 2 model | 0.594 |

### Comparing the two sets of test predictions
The test labels are hidden, so this section compares the two models' predictions with each other.
Which model is more accurate shows only in the Kaggle scores above.

| | Phase I | Phase II | Phase III | All |
|---|---|---|---|---|
| Mean prediction, HINT / Midterm | 0.49 / 0.59 | 0.55 / 0.55 | 0.71 / 0.71 | 0.58 / 0.62 |
| Standard deviation, HINT / Midterm | 0.13 / 0.18 | 0.15 / 0.18 | 0.19 / 0.17 | 0.18 / 0.19 |
| Range, HINT | 0.15–0.70 | 0.34–0.89 | 0.21–0.99 | 0.15–0.99 |
| Range, Midterm | 0.13–0.94 | 0.11–0.94 | 0.22–0.96 | 0.11–0.96 |
| Predicted ≥ 0.5, HINT / Midterm | 55% / 68% | 58% / 60% | 81% / 87% | 65% / 72% |
| Spearman correlation between models | 0.44 | 0.61 | 0.68 | 0.64 |
| Same side of 0.5 | 63% | 72% | 85% | 73% |
| Mean absolute difference | 0.16 | 0.12 | 0.11 | 0.13 |

### Observations
- **The models agree more at later phases.** Phase III predictions are similar in level and rank
  (Spearman 0.68, 85% agreement at 0.5). Phase I predictions are close to unrelated
  (Spearman 0.44, 63% agreement).
- **HINT is more cautious on Phase I.** Its mean is 0.49 against our 0.59, and it never exceeds
  0.70 while ours reaches 0.94. Its Phase II predictions stay above 0.34.
  - *Cost:* predictions that stay near the middle limit how well a model separates trials.
  - *Benefit:* they also avoid large log-loss penalties on confident mistakes.
- **HINT may be miscalibrated for later trials.** Its checkpoints were trained on trials before
  2014, and later trials succeed more often (as we found in the Midterm). Its lower Phase I level
  could therefore hurt log loss. Its paper also reports weak Phase I separation (ROC-AUC 0.58).
- **The models use different signals.** HINT draws on molecules, the ICD hierarchy and BERT text;
  ours on TF-IDF word statistics. Their moderate correlation (0.64 overall) suggests they make
  different errors, so a blend of the two is a natural candidate for Part 2.
- **TODO after Kaggle:** state which model wins on log loss and whether the gap fits the points
  above (Phase I calibration and the time shift).

<details><summary>Code that reproduces the comparison table</summary>

```python
import pandas as pd
from scipy.stats import spearmanr
h = pd.read_csv("submissions/hint_part1_submission.csv")
m = pd.read_csv("../../midterm/outputs/part2_submission_final.csv")
d = h.merge(m, on="ID", suffixes=("_hint", "_mid"))
d["phase"] = d.ID.str.split("_").str[1]
for ph, g in [("All", d)] + list(d.groupby("phase")):
    a, b = g.label_hint, g.label_mid
    print(ph, a.mean(), b.mean(), a.std(), b.std(), (a >= .5).mean(), (b >= .5).mean(),
          spearmanr(a, b)[0], ((a >= .5) == (b >= .5)).mean(), (a - b).abs().mean())
```
</details>

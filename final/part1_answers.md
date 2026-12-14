# Final Project: Part 1 answers (Q1 to Q4)

## Q1. HINT: architecture, input features, and how it differs from our Midterm model

HINT (Hierarchical Interaction Network; Fu et al., *Patterns* 2022) predicts whether a trial meets its primary endpoint. It has a separate model for each phase (I, II, III).

### Input features
| Trial component | Raw input | Encoder |
|---|---|---|
| Drug molecules | SMILES strings (`smiless`) | MPNN over each molecular graph, averaged over the trial's drugs |
| Target diseases | ICD-10 codes (`icdcodes`) | GRAM, which embeds codes using the ICD hierarchy, averaged over diseases |
| Eligibility criteria | Inclusion and exclusion text (`criteria`) | Clinical BERT sentence embeddings (the notebook uses a cached BioBERT version), aggregated |

### Architecture
1. Each trial component gets its own embedding: molecules, diseases and criteria.
2. Pretrained knowledge modules add outside information. Five ADMET modules (absorption, distribution, metabolism, excretion, toxicity), trained on wet-lab drug-property data, take the molecule embedding. A disease-risk module, trained on historical trial success rates, takes the disease embedding.
3. Aggregation nodes combine these. A pharmacokinetics node merges the five ADMET embeddings. An interaction node merges the molecule, disease and criteria embeddings, and an augmented-interaction node adds disease risk to it. A prediction node merges the pharmacokinetics and augmented-interaction nodes.
4. The 13 nodes form a hierarchical graph. A graph convolutional network with a learned attention weight on each edge passes messages between them.
5. A sigmoid on the prediction node gives the output, trained end to end with binary cross-entropy. When a trial has no SMILES, an imputation module fills in the molecule embedding.

### How it differs from our Midterm Part 2 model
Our Midterm model averages two models in logit space: a TF-IDF logistic regression (weight 0.7) on criteria, diseases, drugs and ICD codes, using word 1- and 2-grams and one-hot (phase, phase detail) categories; and HistGradientBoosting (weight 0.3) on 100 SVD components of the TF-IDF matrix plus 6 count features.

| | HINT | Our Midterm model |
|---|---|---|
| Model type | Deep graph neural network | Linear model and gradient-boosted trees, blended |
| Drug information | Molecular structure (SMILES through an MPNN) | Drug names as words; SMILES unused |
| Criteria text | Pretrained BERT sentence embeddings | TF-IDF words and word pairs, trained from scratch |
| Disease information | ICD hierarchy (GRAM) plus learned disease risk | ICD codes and disease names as words |
| Outside knowledge | Pretrained ADMET and disease-risk modules | None; only the provided training data |
| Phases | Separate model and checkpoint per phase | One pooled model, words shared across phases, plus phase-tagged copies |
| Interactions | Modeled explicitly through graph nodes | Only implicitly, through the trees |
| Missing drugs | Imputation module | Text features are left empty |
| Time shift | Single time split; random 9:1 validation split | Time-forward splits and grouped CV for model selection |
| Training objective and metric | Binary cross-entropy; reports F1, ROC-AUC and PR-AUC | Log loss, for model selection and on Kaggle |
| Training here | Pretrained checkpoints, no retraining | Refit on train plus validation |

HINT brings in biomedical prior knowledge (molecule structure, drug properties, the disease hierarchy, pretrained language models) and models how trial components interact. Our model is a simpler bag-of-words approach that learns only from this dataset, chosen by validating on later years.

## Q2. Pretrained HINT on the test set vs. our Midterm Part 2 submission

We ran the three pretrained checkpoints in Colab without retraining (`1_part1_hint_inference_colab.ipynb`). To convert the data we merged `hint_smiles.csv` on `ID`, split the rows by `phase`, renamed `ID` to `nctid`, `phase_detail` to `phase` and `diseases_cleaned` to `diseases`, and passed each phase's 500 rows to that phase's checkpoint. The output is `submissions/hint_part1_submission.csv` (1,500 probabilities in the Midterm test ID order).

### Kaggle log loss
| Model | Kaggle log loss |
|---|---|
| Pretrained HINT | 0.61076 |
| Our Midterm Part 2 model | 0.594 |

### Comparing the two sets of test predictions
The test labels are hidden, so this table compares the two models with each other. Only the Kaggle scores show which is more accurate.

| | Phase I | Phase II | Phase III | All |
|---|---|---|---|---|
| Mean prediction, HINT / Midterm | 0.49 / 0.59 | 0.55 / 0.55 | 0.71 / 0.71 | 0.58 / 0.62 |
| Standard deviation, HINT / Midterm | 0.13 / 0.18 | 0.15 / 0.18 | 0.19 / 0.17 | 0.18 / 0.19 |
| Range, HINT | 0.15 to 0.70 | 0.34 to 0.89 | 0.21 to 0.99 | 0.15 to 0.99 |
| Range, Midterm | 0.13 to 0.94 | 0.11 to 0.94 | 0.22 to 0.96 | 0.11 to 0.96 |
| Predicted ≥ 0.5, HINT / Midterm | 55% / 68% | 58% / 60% | 81% / 87% | 65% / 72% |
| Spearman correlation between models | 0.44 | 0.61 | 0.68 | 0.64 |
| Same side of 0.5 | 63% | 72% | 85% | 73% |
| Mean absolute difference | 0.16 | 0.12 | 0.11 | 0.13 |

### Observations
- The models agree more at later phases. In Phase III they are similar in level and rank (Spearman 0.68, 85% agreement at 0.5). In Phase I they are close to unrelated (Spearman 0.44, 63% agreement).
- HINT is more cautious on Phase I. Its mean is 0.49 against our 0.59, and it never goes above 0.70 while ours reaches 0.94. Its Phase II predictions stay above 0.34. Predictions near the middle separate trials less well, but they also avoid large log-loss penalties on confident mistakes.
- HINT may be miscalibrated for later trials. Its checkpoints were trained on trials before 2014, and later trials succeed more often, as we found in the Midterm. Its lower Phase I level could hurt log loss. The HINT paper also reports weak Phase I separation (ROC-AUC 0.58).
- The models use different signals: molecules, the ICD hierarchy and BERT text for HINT, TF-IDF word statistics for ours. A moderate correlation (0.64 overall) suggests they make different errors, so blending them is worth trying in Part 2.
- The Midterm had lower public Kaggle log loss (0.594 versus 0.61076). HINT's lower mean in Phase I is consistent with a calibration difference under temporal shift. The hidden labels prevent attributing the score gap to a particular phase.

<details><summary>Code that reproduces the comparison table</summary>

```python
import pandas as pd
from scipy.stats import spearmanr
h = pd.read_csv("submissions/hint_part1_submission.csv")
m = pd.read_csv("results/midterm_kaggle_predictions.csv")
d = h.merge(m, on="ID", suffixes=("_hint", "_mid"))
d["phase"] = d.ID.str.split("_").str[1]
for ph, g in [("All", d)] + list(d.groupby("phase")):
    a, b = g.label_hint, g.label_mid
    print(ph, a.mean(), b.mean(), a.std(), b.std(), (a >= .5).mean(), (b >= .5).mean(),
          spearmanr(a, b)[0], ((a >= .5) == (b >= .5)).mean(), (a - b).abs().mean())
```
</details>

## Q3. Midterm model errors on the annotated validation samples

We refit our Midterm Part 2 model (`midterm_model.py`, the blend described in Q1) on `outcome_train.csv` only and predicted `outcome_val.csv`. The validation labels were removed before predicting, and no validation trial appears in the training file under any phase. A trial counts as predicted successful when its probability is at least 0.5. Predictions were matched to `stopping_reason_val.csv` by `ID`. Code: the Q3 section of `2_part1_analysis.ipynb`.

### Overall validation results
| Phase | n | Right | Wrong | Accuracy | Failed, predicted success | Succeeded, predicted failure | Log loss | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| I | 149 | 102 | 47 | 68.5% | 22 | 25 | 0.573 | 0.758 |
| II | 501 | 341 | 160 | 68.1% | 76 | 84 | 0.583 | 0.754 |
| III | 363 | 278 | 85 | 76.6% | 71 | 14 | 0.502 | 0.814 |
| All | 1013 | 721 | 292 | 71.2% | 169 | 123 | 0.552 | 0.787 |

Phase III has the best accuracy and ROC-AUC, but the model expects Phase III trials to succeed. It called 58% of Phase III failures (71 of 123) successful, against 34% in Phase I and 29% in Phase II.

### Failed trials wrongly predicted successful, by stopping reason
All 198 annotated validation trials failed, so each one predicted successful is an error. Nineteen trials have more than one reason, so the counts sum to more than 198. The "expected" column gives each trial its phase's miss rate on all failures, which shows how much of a category's rate comes from its phase mix.

| Stopping reason | n | Wrongly predicted successful | Fraction | Expected from phase mix | Share Phase III |
|---|---|---|---|---|---|
| Safety | 21 | 5 | 23.8% | 36.4% | 19% |
| Funding | 9 | 2 | 22.2% | 34.4% | 11% |
| Efficacy | 20 | 13 | 65.0% | 40.6% | 40% |
| Recruitment | 135 | 35 | 25.9% | 34.2% | 16% |
| Other | 34 | 17 | 50.0% | 37.9% | 29% |
| Any reason | 198 | 63 | 31.8% | | |
| Failed, no recorded reason | 254 | 106 | 41.7% | 38.7% | 32% |

![Midterm model on the annotated validation trials](figures/q3_reason_timeline.png)

*One column per annotated trial, sorted by start year. Blue is a correctly predicted failure; red-orange was predicted successful. There are no false negatives because every annotated trial failed.*

- Efficacy failures are the hardest. The model calls 65% of them successful, well above the 41% their phase mix predicts. A drug that turns out not to work looks the same in the registry text as one that works, so the criteria, diseases and drug names give the model little to go on.
- Recruitment (26%), Safety (24%) and Funding (22%) failures are caught more often than their phase mix predicts. These trials are mostly Phase I and II, and their text may carry hints such as narrow eligibility or hard-to-reach populations.
- Other falls in between at 50%. It is a mixed category that includes sponsor and business decisions the text cannot reveal.
- The misses do not cluster in time; they are spread across start years in the figure.
- Funding (9), Efficacy (20) and Safety (21) are small groups, so their rates are uncertain. The notebook reports 95% Wilson intervals.

### Our Midterm Part 1 stopping-reason model on the same trials
We also tested the Midterm Part 1 model, which labels why a trial stopped. It uses one-vs-rest logistic regression on the reason embeddings with two rounds of self-training, and it predicts Other only when none of the four other classifiers fires. `stopping_reason_val.csv` covers 171 distinct trials (27 appear once per phase with the same reasons). These trials were part of the Midterm Part 1 data, so we removed all 171 from the labeled training rows and from the self-training pool before predicting.

| Reason | Actual | Correct | False positive | False negative | F1 |
|---|---|---|---|---|---|
| Safety | 16 | 16 | 2 | 0 | 0.94 |
| Funding | 9 | 6 | 3 | 3 | 0.67 |
| Efficacy | 18 | 14 | 5 | 4 | 0.76 |
| Recruitment | 115 | 107 | 4 | 8 | 0.95 |
| Other | 31 | 14 | 8 | 17 | 0.53 |

Sample-wise F1 is 0.858 and macro F1 is 0.768; 81% of trials get exactly the right set of reasons. On the Midterm's own 78 validation trials it scored 0.897 sample-wise F1.

![Midterm Part 1 model vs. the actual stopping reasons](figures/q3_part1_reasons_vs_val.png)

*Top: actual reasons. Bottom: model result (blue correct, red-orange false positive, yellow false negative), sorted by start year.*

Safety and Recruitment are almost always right. Most errors are in Other. We first suspected the fallback rule, which predicts Other only when nothing else fires. Giving Other its own classifier does not fix it, though: it cuts missed Other labels from 17 to 12 but raises false alarms from 8 to 15, so the error count barely moves (25 vs. 27). The real causes are:

| Check | Result |
|---|---|
| Separability (ROC-AUC of a plain per-label regression) | Other 0.83; Safety 0.997, Recruitment 0.99, Efficacy 0.96, Funding 0.81 |
| Other ROC-AUC by start year | 0.96 for trials starting by 2005 (7 Other trials), 0.79 after (24 Other trials) |
| Training on all 1,378 trials in `stopping_reason_train.csv` (10x more labels) | Other ROC-AUC rises only to 0.88; Other F1 0.57 |

- **Other has no single meaning.** It is a catch-all (sponsor decisions, protocol changes, business reasons), so its trials do not form a group in the embedding space.
- **What counts as Other drifts over time.** Most Other validation trials started after 2005, while only 20% of the labeled training trials did, and the model separates post-2005 Other trials much worse.
- **More labels help only a little**, which points to the label itself being hard to learn rather than to a lack of data.

Code: the Q3 section of `2_part1_analysis.ipynb`.

The model's settings (C = 0.1, confidence threshold 0.7) were tuned on the Midterm validation set, which shares 5 trials with this one, so the effect on these results is negligible.

## Q4. Evaluation beyond log loss

Log loss mixes two things: how well the model **ranks** successes above failures, and how **calibrated** its probabilities are (whether "70%" really means 70% of such trials succeed). It also depends on each phase's success rate, so phases are hard to compare on it. We applied four extra measures to our Midterm Part 2 model, fit on `outcome_train.csv` and scored on `outcome_val.csv`:

1. **Macro ROC-AUC (main metric).** ROC-AUC computed within each phase, then averaged with equal weight. Pooled ROC-AUC partly rewards the model just for knowing Phase III succeeds more often; the per-phase version credits only ranking within a phase, and the macro average keeps the small Phase I set from being outweighed by Phase II.
2. **F1 for each class and balanced accuracy at 0.5.** These show which kind of mistake the model makes, and failure F1 measures how well it catches failing trials, which matters most to a sponsor.
3. **Calibration: expected calibration error (ECE), Brier score and a reliability curve.**
4. **Log-loss skill**: the share of a base-rate predictor's log loss (always predicting the phase's training success rate) that the model removes.

| Phase | n | Success rate | Log loss | Log-loss skill | ROC-AUC | F1 success | F1 failure | Macro F1 | Balanced acc. | PR-AUC (failure) | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| I | 149 | 57% | 0.573 | 16% | 0.758 | 0.72 | 0.64 | 0.68 | 0.68 | 0.70 | 0.196 | 0.066 |
| II | 501 | 47% | 0.583 | 16% | 0.754 | 0.66 | 0.70 | 0.68 | 0.68 | 0.76 | 0.200 | 0.039 |
| III | 363 | 66% | 0.502 | 22% | 0.814 | 0.84 | 0.55 | 0.70 | 0.68 | 0.67 | 0.167 | 0.056 |
| All | 1013 | 55% | 0.552 | 18% | 0.787 | 0.75 | 0.66 | 0.71 | 0.70 | 0.73 | 0.188 | 0.034 |

**Macro ROC-AUC = (0.758 + 0.754 + 0.814) / 3 = 0.775**, against 0.787 pooled.

![Reliability curve and ROC curves per phase](figures/q4_calibration_roc.png)

**What these reveal beyond log loss**

- **Ranking within a phase is weaker than the pooled score suggests.** Macro ROC-AUC (0.775) is below the pooled 0.787 because part of the pooled score comes from the phase alone. Phases I and II rank trials worst (0.76 and 0.75).
- **Phase III's good log loss hides poor failure detection.** Phase III has the best log loss (0.502) and success F1 (0.84) but the worst failure F1 (0.55): it calls most trials successful, which pays off because 66% of them are. Balanced accuracy, which weighs both classes equally, is the same 0.68 in all three phases, so Phase III's apparent lead comes from its success rate, not from a better model. This matches Q3, where 58% of Phase III failures were predicted successful.
- **Phase II is the reverse.** It is the only phase where failure F1 (0.70) beats success F1 (0.66), because failures are the majority there (53%).
- **The probabilities are trustworthy.** Overall ECE is 0.034: the average prediction (0.557) matches the success rate (0.554), and on the reliability curve trials given about 21%, 35%, 55% and 75% succeed 22%, 33%, 51% and 75% of the time. The only gap is at the top, where trials given about 87% succeed 95% of the time, so the model is slightly too cautious there. Most of the log loss therefore comes from weak ranking, not from badly scaled probabilities.
- **Relative to guessing, the model removes only 16-22% of the base-rate log loss.** It is clearly better than chance but far from separating the classes.

**Takeaway.** Log loss alone would call Phase III our strongest phase. Macro ROC-AUC and the per-class F1 scores show that Phase III is just the easiest phase to score on, that the model is equally balanced (about 0.68) in every phase, and that catching failures, especially late-phase ones, is where Part 2 should improve.

Code: the Q4 section of `2_part1_analysis.ipynb`.

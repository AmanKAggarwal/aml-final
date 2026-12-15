# Part 2. Improving clinical trial outcome prediction

## Methods

The Midterm model blends a TF-IDF logistic regression (70% of the logit) and histogram gradient boosting (30%). The regression uses word unigrams and bigrams from eligibility criteria, diseases, drug names and ICD codes. The trees use 100 truncated SVD components of the same sparse text representation, trial-level counts and phase flags. TF-IDF relies on recurring terms, and both branches use the same representation. A change in trial terminology can therefore affect both branches.

We added four frozen biomedical sentence embeddings per trial. We encoded inclusion and exclusion items separately and mean-pooled each set of items. We also embedded the disease and drug lists. Each vector has 768 dimensions. Model A augments the Midterm trees with 32 PCA components of the concatenated embeddings. Model B blends A (80%) with an embedding-only PyTorch MLP (20%) in logit space. The MLP takes the four standardized vectors and phase indicators, uses a 256-unit hidden layer with GELU and dropout, and averages five seeds. Early stopping uses a grouped 10% split of the fitting data. [PubMedBERT sentence embedding model card](https://huggingface.co/NeuML/pubmedbert-base-embeddings)

For the final model, we fine-tuned BiomedBERT on trial outcomes. A single sequence includes phase, disease and drug information followed by inclusion and exclusion criteria. This lets the encoder read each criterion in the context of the intervention. We used a grouped 10% holdout within each fitting split to select checkpoints and fit temperature scaling. We averaged calibrated logits over three seeds and combined them with Model B's logits, giving 80% weight to B and 20% to fine-tuned BiomedBERT.

We fit on the 8,037 official training rows and evaluated on the 1,013 official validation rows. Test trials started in 2014–2021, after the last labeled start year. To measure sensitivity to this shift, we also fit on 6,885 training rows dated through 2010 and evaluated on 1,285 labeled rows from 2011–2013. No trial ID appeared in both the fit and evaluation rows of either comparison. Log loss was the primary metric, and ROC-AUC measured ranking. After model selection, we used all 9,050 labeled rows for the submission refits.

## Results

| Model | Official log loss | Forward log loss | Forward ROC-AUC | Kaggle log loss |
|---|---:|---:|---:|---:|
| Pretrained HINT | — | — | — | 0.61076 |
| Midterm | 0.55164 | 0.51914 | 0.77957 | 0.59400 |
| A: Midterm with embedding PCA in the trees | **0.55101** | 0.51518 | 0.78521 | 0.59208 |
| B: A with embedding MLP | 0.55435 | 0.51088 | 0.79369 | 0.58671 |
| Embedding MLP alone | 0.59797 | 0.52022 | 0.77816 | — |
| B refit for the fine-tuning comparison | 0.55289 | 0.51158 | 0.79287 | — |
| Fine-tuned BiomedBERT alone | 0.59005 | 0.52877 | 0.77044 | — |
| **Final blend (80% B, 20% fine-tuned BiomedBERT)** | 0.55507 | **0.51054** | **0.79700** | **0.58211** |

**Final selection.** We chose the 20% share before submission because it had the lowest forward loss in the fine-tuning sweep. Compared with the matched B refit, the blend raised official loss by 0.00218 and lowered forward loss by 0.00104. The paired 95% bootstrap interval for the forward change [−0.0038, +0.0016] includes zero. On the public leaderboard, the final blend lowered loss by 0.00460 relative to the submitted Model B. The two B rows distinguish the original experiment from the refit used in this sweep.

B improved forward log loss by 0.00825 relative to the Midterm. The paired 95% bootstrap interval for the difference was [−0.01243, −0.00415], using 2,000 resamples grouped by trial ID. B's official loss was 0.00270 higher (95% interval [−0.00268, 0.00833]). On the forward holdout, loss improved in Phase I (−0.0159), Phase II (−0.0080) and Phase III (−0.0052). Eligibility criteria were also stratified by their maximum TF-IDF cosine similarity to a training trial. B helped in both the lowest- and highest-similarity quartiles (−0.0131 and −0.0128), so gains were present across different levels of lexical overlap.

The ablations supported retaining two views of the input. Adding ICD prefixes and drug-knowledge blocks at full weight increased official and forward loss. Historical success-rate features also failed to help the blend. Explicitly extrapolating phase-specific time trends increased mean log loss across three backtests from 0.5505 to 0.5813. The embedding MLP alone was weaker on official validation, but adding it to A improved forward log loss by 0.00430 and forward AUC by 0.00848. We selected the conservative 20% weight using the two validation schemes because it retained a forward gain with a smaller official penalty than 30% or 40%.

![Trial success rates by start year and paired validation differences](figures/part2_temporal_validation.png)

*Left* shows observed success fractions for historical year bins. Test outcomes are hidden. *Right* shows each candidate's log loss minus the Midterm's on official validation and the forward holdout, with paired 95% trial-cluster bootstrap intervals.

## Comparison with HINT

The final blend scored 0.58211 on public Kaggle, compared with 0.594 for the Midterm and 0.61076 for pretrained HINT. We selected the blend on later trials and combined lexical and neural predictors. We ran HINT without recalibration. In Phase I, HINT averaged 0.494 and the final blend averaged 0.583, compared with an observed success rate of 0.567 across labeled Phase I rows.

The [molecular input check in Notebook 2](2_part1_analysis.ipynb) found the same SMILES string in 571 test rows, all listing placebo. It was the only distinct string in 235 rows (15.7%), including trials of different interventions. This may limit HINT's ability to distinguish active drugs. Hidden outcomes prevent us from quantifying the effect of each factor. The public scores also come from separate competitions whose scoring subsets may differ. [HINT paper](https://doi.org/10.1016/j.patter.2022.100445)

## Additional experiments outside the submitted blend

A follow-up candidate increases the lexical regression's `C` from 2 to 4 and assigns 10% of the overall logit to a regularized linear model on four individually normalized embeddings. The MLP retains 10%, and the embedding trees retain 24%. We compared against a fresh refit of B.

| Evaluation | B log loss | Follow-up log loss | Difference |
|---|---:|---:|---:|
| Official validation | 0.55313 | 0.54950 | −0.00363 |
| Forward 2011–2013 | 0.51186 | 0.50801 | −0.00385 |
| Forward 2008–2009 | 0.58800 | 0.58567 | −0.00233 |
| Forward 2010 | 0.57267 | 0.57049 | −0.00218 |

The follow-up improved log loss across all four evaluations. Trial-cluster bootstrap intervals for the change were [−0.00725, +0.00024] on official validation and [−0.00746, −0.00007] on the 2011–2013 holdout. The earlier intervals both included zero. On the 2011–2013 holdout, ROC-AUC decreased from 0.79212 to 0.78968. A more flexible kernel, an additional CatBoost branch and phase-specific lexical weights did not provide a consistent advantage. A blend with weights learned on the older holdouts scored 0.54990 official and 0.50806 forward, close to the fixed follow-up model. Fitting a logit slope and intercept on only the 2008–2010 held-out predictions brought the follow-up to **0.54911 official and 0.50680 forward**. The paired intervals for its difference from refit B were [−0.00848, +0.00073] and [−0.00910, −0.00092], respectively. Calibrating B directly reached 0.50532 forward and 0.55073 official, so the preferred follow-up trades a small amount of forward loss for stronger official performance. The calibrated follow-up was refit on all 9,050 labeled rows and exported as an experimental Kaggle candidate. The leaderboard scores in the results table refer to the original submissions.

## Reproduction

[Notebook 3](3_part2_final_model.ipynb), Sections 7–8, uses the saved fine-tuning predictions to evaluate the weight sweep and rebuild the final submission. It checks those predictions against [the submitted CSV](submissions/part2_final_submission.csv). The fine-tuning scores and intervals are in [the experiment results](experiments/finetune/results/).

The figure and diagnostic tables are generated by `4_part2_report_figure.ipynb`. The refit script `part2_final.py` reads the outcome files and cached embeddings, evaluates the frozen-embedding candidates and exports predictions in Kaggle template order. A local CPU refit reproduced the direction and magnitude of the forward improvement (B 0.5119 vs. Midterm 0.5201). The submitted prediction CSV and original score tables are the reference for the reported Kaggle results.

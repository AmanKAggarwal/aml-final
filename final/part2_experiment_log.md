# Part 2 experiment log

Reference B is the team's submitted TF-IDF, embedding-tree and embedding-MLP blend. It scored 0.55435 on official validation, 0.51088 on the 2011–2013 holdout and 0.58671 on Kaggle. Local CPU refit yielded 0.5531 and 0.5119, with the same 1,500 test IDs and 0.9975 prediction correlation to the submitted CSV. Compare new variants to the reference within each evaluation. Treat forward results as a model-selection diagnostic, and require an official validation check before promotion. The test labels are hidden.

## Experiment 1 · Swap the lexical regression inside B

**Before running.** The submitted lexical regression pools all text into a single TF-IDF document. This can let long eligibility criteria dominate the disease and drug fields and can obscure whether a term appears as an inclusion or exclusion. Test stronger regularization settings on the original representation, then add field-specific TF-IDF blocks and a bounded character n-gram block. Hypothesis: the added lexical information improves official log loss and can complement embeddings on the forward holdout. Hold both nonlinear components fixed by changing only the weighted regression logit. Primary configurations use a prespecified 50% replacement of the lexical contribution for each field variant. Also measure the effect of a full replacement. Compare log loss and ROC-AUC, and prefer a gain on both splits to a larger single-split gain.

## Experiment 2 · Regularized kernel model on the four embedding fields

**Before running.** B's MLP uses featurewise-standardized PubMedBERT vectors and early stopping. Try L2 logistic regression on normalized embedding fields and on an approximate RBF kernel that can represent nonlinear similarity using 768 training landmarks. Hypothesis: field normalization and regularization reduce the MLP's official-split penalty while preserving part of the forward ranking gain. Keep the 20% embedding weight fixed, compare complete and 50% replacements of the MLP, and evaluate two kernel widths without using the Kaggle test outcomes.

**After running.** The best two-split trade-off was a 50% replacement of the embedding MLP with normalized linear regression at C=10. Official log loss was 0.55417 (B: 0.55435) and forward was 0.50942 (B: 0.51088). Full replacement gave the lowest forward loss (0.50855) and slightly worse official loss (0.55459). The strongest RBF variant scored 0.55432 and 0.50974, so the extra complexity is unwarranted at this point. Retain the half-replacement as a candidate and check paired uncertainty before deciding whether to change the submission.

## Experiment 3 · Fieldwise embedding PCA with CatBoost

**Before running.** The submitted boosted trees have only 32 joint embedding principal components alongside 100 lexical SVD features. Joint PCA may spend many directions on correlated fields. Test 24 components per field so each field has a fixed budget, then use CatBoost with depth 4 or 6. The text-only comparison uses the same CatBoost settings. Hypothesis: retaining field structure and text/count interactions improves the forward loss. Compare the standalone branches and their 20% logit blends with B. Check both splits before adopting this change.

## Experiment 4 · Earlier forward holdouts for the promising replacements

**Before running.** The 2011–2013 holdout has already been used to compare many variants. Check the C=4 and C=8 lexical alternatives and the half-replacement normalized linear embedding on nonoverlapping earlier training-only years. Fit through 2007 and score 2008–2009, then fit through 2009 and score 2010. Hypothesis: the normalized linear embedding and moderate lexical update are more stable across dates than increasing lexical confidence aggressively. Use the same fresh B fit as the reference for each comparison. Also check whether adding the linear embedding and lexical deltas gives a consistent joint gain.

### Results received while Experiment 4 runs

**Experiment 1.** Raising C from 2 to 4 improved log loss from 0.55435 to 0.55017 on official validation and from 0.51088 to 0.50850 forward. C=8 improved it to 0.54925 and 0.50824, with forward AUC dropping from 0.79369 to 0.78607. The separate-field variant gave the best forward point estimate (0.50797), with official loss 0.55297. Adding character features to the field variant improved official loss (0.55115) and slightly worsened forward loss (0.50829). The results favor retuning regularization and using field structure. Earlier holdouts and paired intervals will determine whether the gains are stable.

**Experiment 3.** Every 20% CatBoost addition worsened log loss on both splits. The best forward blend (depth-6 text only) scored 0.51265 forward and 0.55534 official. Fieldwise embedding PCA improved the depth-4 standalone forward tree by 0.00883, but the depth-6 tree and blends failed to improve against B. Drop these branches.

## Experiment 5 · Partially pooled phase-specific lexical effects

**Before running.** The Midterm changes the intercept by phase but otherwise shares text coefficients. Phase I eligibility concerns may carry a different signal than Phase III concerns. Add phase-specific residual text coefficients, with 0.25 or 0.5 scaling to shrink them toward the shared coefficients. Compare C=2 and C=4 with matched shared-only controls. Hypothesis: modest partial pooling improves phase I and overall log loss while maintaining forward discrimination. Replace the same lexical component as in Experiment 1 and assess by phase.

## Experiment 6 · Learn conservative blend adjustments on older trials

**Before running.** The lexical update improves log loss, while a partial replacement of the MLP preserves ranking better than the lexical update alone. Learn weights for the C=4 lexical delta, the C=8 lexical delta and the half-weight linear-embedding delta on the 2008–2009 and 2010 held-out predictions from Experiment 4. Bound all weights to [0, 1] and their two lexical weights to sum to at most 1; use a fixed L2 penalty of 0.0005 times the squared norm of the weights. No intercept or calibration term. Hypothesis: shrinkage will retain part of both effects without increasing forward loss when the underlying trial population changes. Compare the learned blend, fixed updates, and fresh B on official and 2011–2013 evaluation. Neither comparison contributes labels to the weight fitting.

**Experiment 4 result.** B scored 0.58800 and 0.57267 in 2008–2009 and 2010. C=4 plus the half-replacement embedding scored 0.58567 and 0.57049 (improvements of 0.00233 and 0.00218). The individual C=4 and embedding changes also improved both periods. C=8 alone was worse in 2008–2009 (0.58888), consistent with the concern about aggressive lexical weights. The two earlier holdouts favor C=4 and the regularized embedding update.

## Experiment 7 · Paired uncertainty for the shortlisted candidates

**Before running.** A gain of a few thousandths can depend on a small number of trials. On held-out predictions, resample entire trial IDs and compare C=4, the half-replacement normalized embedding, their fixed combination and the older-holdout stack against B. Use 2,000 paired resamples per split, matching the team's main analysis. Hypothesis: the fixed combined change improves average held-out loss across evaluation periods. The intervals describe sampling variability and are exploratory after model comparison. Preserve the scored Kaggle CSV and export an experimental alternative separately if the gain holds.

**Experiment 6 result.** Learned delta weights were 0.087 (C=4 lexical), 0.353 (C=8 lexical) and 0.825 (half-replacement embedding). The stack scored 0.54990 official and 0.50806 forward, versus the fresh B fit at 0.55313 and 0.51186. The simpler fixed C=4 plus half-replacement embedding scored 0.54950 and 0.50801 and also beat B in both earlier holdouts. Use that fixed combination as the experimental submission candidate. AUC on the 2011–2013 split decreased slightly (0.79212 to 0.78968), so the improvement is specific to probability loss. The scoring model used for the published Kaggle number is still B.

## Candidate export

**Before running.** Refit the fixed C=4 plus half-replacement blend on all 9,050 labeled rows and export the candidate against the Kaggle template. Expect 1,500 unique IDs and finite probabilities in [0, 1]. Store it apart from the already scored CSV.

**Experiment 5 result.** The stronger phase interactions with C=4 gave official loss 0.54983 compared with 0.55017 for shared C=4. Their forward loss was 0.50886 compared with 0.50850. Phase I follows the same pattern (official 0.56678 vs. 0.57154, forward 0.60020 vs. 0.59893). Keep the shared model for the candidate.

## Reproduction commands

Run from the repository root. The first three commands compare changes against the original frozen scores. The earlier backtests and the stack use freshly fitted reference models in the same environment. CatBoost is needed for `--experiment trees` only.

```bash
python final/part2_extensions.py --experiment lexical --output-dir final/results
python final/part2_extensions.py --experiment kernel --output-dir final/results
python final/part2_extensions.py --experiment trees --output-dir final/results
python final/part2_extensions.py --experiment phase --output-dir final/results
python final/part2_extensions.py --experiment backtest --output-dir final/results
python final/part2_extensions.py --experiment stacking --output-dir final/results
python final/part2_extension_intervals.py
python final/part2_extensions.py --experiment stacking --output-dir final/results --export-candidate "C4 + normalized linear"
```

**Experiment 7 result.** For the fixed follow-up candidate, the trial-cluster intervals on log-loss difference were [−0.00725, +0.00024] official, [−0.00746, −0.00007] forward 2011–2013, [−0.00595, +0.00138] forward 2008–2009 and [−0.00647, +0.00275] forward 2010. The point estimates favor the candidate in every split, with modest uncertainty. Only the 2011–2013 interval excludes zero, narrowly, so avoid claiming a general improvement beyond these evaluations. The alternative with learned weights narrowly improved AUC relative to the fixed candidate on 2011–2013, but its loss point estimate was slightly higher on both current splits.

## Experiment 8 · Calibration-only control

**Before running.** Increasing lexical C improved log loss even when forward ROC-AUC fell, which suggests that sharper probabilities may explain some of the gain. Fit a single logit scale, and separately a scale plus intercept, using only B's 2008–2009 and 2010 held-out predictions. Apply the frozen transforms to B on both recent evaluations. Hypothesis: calibration alone explains part of the gain, but the C=4 and embedding changes still improve relative to a calibrated B. A positive logit scale preserves ranking by construction.

**Experiment 8 result.** Rescaling B alone reduced loss to 0.55091 official and 0.50612 forward. Rescaling plus an intercept gave 0.55073 official and 0.50532 forward, with unchanged ROC-AUC. This beats the uncalibrated C=4 plus embedding candidate on the forward split. The observed loss gain therefore does not require changing model ranking. The fitted slope was 1.168 and the intercept −0.046, consistent with B being too conservative on average across the historical training years used for calibration.

## Experiment 9 · Check calibration stability and calibration after the feature changes

**Before running.** The historical calibrator was stronger than expected. Check whether fitting the same two-parameter calibration on the follow-up model retains its official gain and improves its forward loss. Also test both calibrators in a strictly chronological replay by fitting calibration on 2008–2009 predictions and checking it on 2010. Hypothesis: the direction of calibration gains is stable and the follow-up combines better official ranking with reduced forward loss. Prefer a simple candidate with gains on both recent splits and the chronological replay. Treat this as an exploratory comparison.

**Experiment 9 result.** Calibrated B was the strongest single forward point estimate (0.50532) and scored 0.55073 official. Calibrating the C=4 plus normalized embedding candidate yielded 0.54911 official and 0.50680 forward. In the chronological replay the calibrator slightly worsened 2010 loss relative to each uncalibrated model. The calibrated follow-up (0.57133) still beat B (0.57267) in that replay. Select the calibrated follow-up as the experimental submission for its stronger official result, improved most-recent holdout, and continued gain versus B in the strictly chronological replay. Keep the uncalibrated results available for comparison.

## Calibrated candidate check

**Before running.** Apply the follow-up's positive slope and intercept learned on 2008–2010 held-out predictions to its full-data test refit. Check the Kaggle schema, bounds and ordering, and measure paired uncertainty of the calibrated alternative on official and forward validation. The leaderboard score remains unknown for this file.

**After running.** The refit covered all 9,050 labeled rows. The calibrated CSV contains 1,500 unique IDs in template order and probabilities from 0.09297 to 0.98543. Its ranking matches the uncalibrated follow-up. The calibrated candidate's paired interval for change versus B was [−0.00848, +0.00073] official and [−0.00910, −0.00092] forward. The 0.54911 and 0.50680 losses improve on refit B by 0.00402 and 0.00506, respectively. The file is `final/submissions/candidates/part2_c4_embedding_calibrated.csv`. This candidate has no recorded Kaggle score.

```bash
python final/part2_extensions.py --experiment calibration --output-dir final/results
python final/part2_extensions.py --experiment replay --output-dir final/results --export-calibrated
python final/part2_extension_intervals.py
```

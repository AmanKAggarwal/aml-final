# Fine-tuned BiomedBERT (Colab T4, 2026-12-14)

Notebook `5_part2_finetune_colab.ipynb (in final/)` (script version `part2_finetune_colab.py`): end-to-end fine-tuning of
`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, 512 tokens (header + inclusion + exclusion),
3 epochs, lr 2e-5, best checkpoint and temperature from a 10% grouped holdout of the fitting rows.
3 seeds per run, about 10 min each on a T4. Outputs: `finetune_out/`. Scoring: `eval_finetune.py` ->
`finetune_scores.csv`, `finetune_bootstrap.csv`.

| Candidate | Time-shifted LL | Official LL | Time-shifted vs B (95% CI) |
|---|---|---|---|
| Midterm | 0.5204 | 0.5515 | |
| **B (Jacob)** | **0.5116** | 0.5529 | |
| Fine-tuned alone (3 seeds) | 0.5288 | 0.5901 | +0.0173 (+0.0035, +0.0310) |
| B + fine-tuned 0.1 | 0.5108 | 0.5537 | -0.0008 (-0.0022, +0.0005) |
| B + fine-tuned 0.2 | 0.5105 | 0.5551 | -0.0010 (-0.0038, +0.0016) |
| B + fine-tuned 0.3 | 0.5109 | 0.5571 | -0.0007 (-0.0048, +0.0033) |

Findings
- Fine-tuning alone is worse than frozen embeddings + MLP/trees (B) on both splits, and unstable across seeds
  (time-shifted 0.525-0.543; official 0.588-0.616). Too little data (~6-8k trials) for 110M parameters.
- In the blend it adds at most -0.001 on future trials (not significant) and hurts the official split.
- Correlation with B on logits 0.81-0.88: not much new information.
- Validation favored B as the reference model. The 20% blend was selected on the time-shifted split for the Kaggle comparison.

## Kaggle public leaderboard (2026-12-14)
- B alone ([Model B predictions](../../submissions/candidates/part2_emb_trees_mlp02.csv)): 0.58671
- **B + fine-tuned 0.2** ([final Part 2 predictions](../../submissions/part2_final_submission.csv)): **0.58211**
- The 0.2 weight was chosen on the time-shifted split before seeing Kaggle; other weights were not submitted,
  to avoid fitting the public leaderboard.

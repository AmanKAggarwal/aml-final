# Multi-task MLP (outcome + stopping reason) and fingerprints on top of model B (2026-12-14)

Code: `final/part2_multitask.py` (uses Jacob's `part2_final.components`, his embeddings, our `molecule_features.py`).
Results: `final/results/multitask_{scores,bootstrap,preds}.csv`, log `final/results_multitask.log`. ~5 min on CPU.
Stopping reasons used only for fitting rows (train); no validation labels or reasons enter any model.

| Candidate | Official LL | Time-shifted LL | Time-shifted change vs B (95% CI) |
|---|---|---|---|
| Midterm | 0.5515 | 0.5204 | +0.0088 (+0.0049, +0.0130) |
| **B: emb trees + MLP 0.2** (reproduced) | 0.5529 | 0.5116 | - |
| B with multi-task MLP (aux 0.3) | 0.5537 | 0.5110 | -0.0005 (-0.0017, +0.0006) |
| B with multi-task MLP (aux 1.0) | 0.5537 | 0.5106 | -0.0009 (-0.0021, +0.0003) |
| B + fingerprints in trees | 0.5537 | 0.5121 | +0.0005 (-0.0008, +0.0017) |
| MLP alone / multi-task MLP alone | 0.594 / 0.596 | 0.5215 / 0.5224 | - |

Findings
- Multi-task learning with stopping reasons: no reliable gain (time-shifted -0.0009, CI crosses 0; official +0.0008).
  The reason head does not make the outcome MLP better on its own either (+0.001 to +0.002).
  Likely reason: only 1,503 training trials have a reason, and the embeddings already separate failure types.
- Fingerprints: their -0.002 gain over the Midterm disappears on top of B (+0.0005). The embeddings (which
  include a drug-name embedding) already carry the drug information the fingerprints added.
- B reproduces Jacob's numbers (0.5529 / 0.5116 vs his 0.554 / 0.511).

# Part 2 experiment: drug chemistry / ADMET features (2026-12-14)

Code: `molecule_features.py` (features), `run_admet.py` (experiment). Results: `results/admet_scores.csv`,
`results/admet_bootstrap.csv`, `results/admet_preds.csv`. Runtime about 4 minutes on an M2 laptop.

Setup: same protocol as Jacob's Part 2 experiments. Blend = 0.7 x Midterm TF-IDF regression (unchanged) +
0.3 x trees (5 seeds); only the trees get the molecule features. Features come from `drug_smiles` only
(46% of train rows, 48% val, 39% test have one). Fingerprint SVD and imputation medians are fit on fitting
rows only. 95% intervals: 2,000 paired bootstrap resamples of evaluation trials vs the Midterm blend.

| Variant (trees get ...) | Official LL | Change (95% CI) | Time-shifted LL | Change (95% CI) |
|---|---|---|---|---|
| Midterm | 0.5515 | | 0.5204 | |
| + molecule flag/count | 0.5525 | +0.0009 (-0.0004, +0.0022) | 0.5198 | -0.0006 (-0.0017, +0.0006) |
| + physchem | 0.5528 | +0.0013 (-0.0006, +0.0032) | 0.5199 | -0.0005 (-0.0020, +0.0010) |
| + ADMET rules | 0.5523 | +0.0008 (-0.0008, +0.0023) | 0.5205 | +0.0001 (-0.0013, +0.0014) |
| + physchem + ADMET | 0.5519 | +0.0004 (-0.0017, +0.0024) | 0.5193 | -0.0011 (-0.0026, +0.0005) |
| + fingerprints (SVD 16) | 0.5520 | +0.0005 (-0.0015, +0.0024) | **0.5184** | **-0.0020 (-0.0036, -0.0004)** |
| + all, missing = NaN | 0.5519 | +0.0003 (-0.0019, +0.0025) | 0.5185 | -0.0019 (-0.0035, -0.0002) |
| + all, median imputed + flag | 0.5515 | -0.0000 (-0.0021, +0.0019) | 0.5193 | -0.0011 (-0.0027, +0.0005) |

Molecule features alone (trials with a molecule): ROC-AUC 0.65 (official) / 0.66 (time-shifted).

Findings
- Rule-based ADMET properties add nothing on either split.
- Molecular fingerprints (structure) give a small gain on future trials only: -0.002 log loss, +0.0035 AUC,
  interval excludes zero; neutral on the official split. Same pattern as the PubMedBERT embeddings.
- The gain sits in trials that have a molecule (time-shifted: 0.5300 -> 0.5266), as it should.
- Imputation: leaving missing values to the trees beats median imputation + flag on future trials.
- Caveat: 7 variants were compared, so the best one is chosen after the fact; the gain is small.

## Stopping-reason errors: Midterm vs. + fingerprints (`reason_errors.py` -> `results/reason_errors.csv`)

Failed trials predicted successful (p >= 0.5). Official = val (`stopping_reason_val.csv`); time-shifted =
2011-2013 trials (`stopping_reason_train/val.csv`, used only for scoring).

| Reason | Official n | Midterm | + fingerprints | Time-shifted n | Midterm | + fingerprints |
|---|---|---|---|---|---|---|
| Safety | 21 | 5 | 5 | 24 | 16 | 15 |
| Funding | 9 | 2 | 2 | 12 | 4 | 4 |
| Efficacy | 20 | 13 | 13 | 27 | **17** | **14** |
| Recruitment | 135 | 36 | 33 | 117 | 43 | 43 |
| Other | 34 | 16 | 16 | 24 | 10 | 9 |
| Any reason | 198 | 63 | 60 | 188 | 87 | 82 |
| Failed, no reason | 254 | 106 | 106 | 226 | 164 | 166 |
| Successes missed | 561 | 124 | 125 | 871 | 68 | 64 |

Changed calls on annotated failures: official 3 fixed / 0 broken (all Recruitment); time-shifted 7 fixed
(3 Efficacy, 2 Safety, 1 Recruitment, 1 Other) / 2 broken. All three time-shifted Efficacy fixes are trials
with a molecule (7 -> 4 of 12). Groups are small, so this is suggestive only.

# Duaa's Part 2 experiments (branch `duaa-part2-experiments`, built on `hausmann-part2-features`)

Start with **`TEAM_SUMMARY.md`**: a plain-language summary of the midterm model, Jacob's model B, and everything tried on top.

| Folder | What | Result vs B |
|---|---|---|
| `admet/` | RDKit drug chemistry: physchem, rule-based ADMET, Morgan fingerprints (+ stopping-reason error comparison) | rules: none; fingerprints help Midterm (-0.002) but not B |
| `multitask/` | multi-task MLP with stopping reasons; fingerprints on B; SPOT-style topics; MEXA-style part similarities; LIFTED-style MLP; learned blend weights | none significant |
| `finetune/` | end-to-end BiomedBERT fine-tuning on a Colab T4 (3 seeds x forward/official/test), scoring and blending | worse alone, ~0 in blend |

Each folder has a `RESULTS.md` with tables. Validation labels are never used for fitting (asserted in the scripts).

Running: the scripts were run from local copies with these paths. `multitask/*.py` go next to Jacob's `final/*.py`
(they import `part2_final`, `part2_embed_eval`, ...) and read `../data/part1` + `../data/embeddings`;
they also need `admet/molecule_features.py` on the path. `admet/run_admet.py` expects `midterm_model.py` next to it and
the Kaggle CSVs in `../cs-5785-final-2026-part-1`. The fine-tuning script reads `outcome_*.csv` from `/content` in Colab.
`finetune/eval_finetune.py` expects `finetune_out/` (= `predictions/`) and Jacob's `final_test_preds.csv`.

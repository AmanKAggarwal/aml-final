# Duaa's Part 2 experiments (branch `duaa-part2-experiments`, built on `hausmann-part2-features`)

Start with **`TEAM_SUMMARY.md`**: a plain-language summary of the midterm model, Jacob's model B, and everything tried on top.

| Folder | What | Result vs B |
|---|---|---|
| `admet/` | RDKit drug chemistry: physchem, rule-based ADMET, Morgan fingerprints (+ stopping-reason error comparison) | rules: none; fingerprints help Midterm (-0.002) but not B |
| `multitask/` | multi-task MLP with stopping reasons; fingerprints on B; SPOT-style topics; MEXA-style part similarities; LIFTED-style MLP; learned blend weights | none significant |
| `finetune/` | end-to-end BiomedBERT fine-tuning on a Colab T4 (3 seeds x forward/official/test), scoring and blending | worse alone, ~0 in blend |

Each folder has a `RESULTS.md` with tables. Validation labels are never used for fitting (asserted in the scripts).

Run the chemistry experiments from `final/duaa/admet/`:

```sh
PYTHONPATH=../.. python run_admet.py
python reason_errors.py
```

Run the multi-task and related experiments from `final/`:

```sh
PYTHONPATH=.:duaa/admet python duaa/multitask/part2_multitask.py
PYTHONPATH=. python duaa/multitask/part2_paper_ideas.py
PYTHONPATH=. python duaa/multitask/part2_stack.py
```

The Colab fine-tuning notebook reads the three outcome CSVs from `/content`. From the
repository root, run `python final/duaa/finetune/eval_finetune.py --output-dir /tmp/aml-finetune`
to rebuild the submitted predictions from the saved runs. To rescore the validation
sweep, pass `--validation-preds final/results/multitask_preds.csv` after rerunning
the multi-task experiment. The original validation scores are in [`finetune/results/`](finetune/results/).

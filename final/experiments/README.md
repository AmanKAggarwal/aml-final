# Part 2 follow-up experiments

Start with **`TEAM_SUMMARY.md`**: a plain-language summary of the midterm model, Jacob's model B, and everything tried on top.

| Folder | What | Result vs B |
|---|---|---|
| `admet/` | RDKit drug chemistry: physchem, rule-based ADMET, Morgan fingerprints (+ stopping-reason error comparison) | rules: none; fingerprints help Midterm (-0.002) but not B |
| `multitask/` | multi-task MLP with stopping reasons; fingerprints on B; SPOT-style topics; MEXA-style part similarities; LIFTED-style MLP; learned blend weights | none significant |
| `finetune/` | end-to-end BiomedBERT fine-tuning on a Colab T4 (3 seeds x forward/official/test), scoring and blending | worse alone; a 20% share in the blend lowered forward loss slightly and is the final submission (0.58211) |

Each folder has a `RESULTS.md` with tables. Validation labels are never used for fitting (asserted in the scripts).

Run the chemistry experiments from `final/experiments/admet/`:

```sh
PYTHONPATH=../.. python run_admet.py
python reason_errors.py
```

Run the multi-task and related experiments from `final/`:

```sh
PYTHONPATH=.:experiments/admet python experiments/multitask/part2_multitask.py
PYTHONPATH=. python experiments/multitask/part2_paper_ideas.py
PYTHONPATH=. python experiments/multitask/part2_stack.py
```

The Colab fine-tuning notebook reads the three outcome CSVs from `MyDrive/aml_final_data`
in Google Drive. Its script version, `finetune/part2_finetune_colab.py`, reads them from `/content`. From the
repository root, run `python final/experiments/finetune/eval_finetune.py --output-dir /tmp/aml-finetune`
to rebuild the submitted predictions from the saved runs. To rescore the validation
sweep, pass `--validation-preds final/results/multitask_preds.csv` after rerunning
the multi-task experiment. The original validation scores are in [`finetune/results/`](finetune/results/).

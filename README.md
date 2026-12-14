# CS 5785 Applied Machine Learning Final Project

Clinical trial outcome prediction under temporal shift. Aman Kumar Aggarwal, Jacob Hausmann, and Duaa Khalid.

## Submission

| Destination | File | Public log loss |
|---|---|---:|
| Gradescope · final-report | [Final report PDF](report/main.pdf) | |
| Gradescope · final-code | [Source and experiment files](final/) | |
| Kaggle · Part 1 | [Pretrained HINT predictions](final/submissions/hint_part1_submission.csv) | 0.61076 |
| Kaggle · Part 2 | [Final predictions](final/submissions/part2_final_submission.csv) | 0.58211 |

The Part 2 submission blends Model B and fine-tuned BiomedBERT at 80/20 in logit space. Model B scored 0.58671 on Part 2, and the original Midterm model scored 0.594 in the Midterm competition. The other Part 2 prediction files are in [candidates](final/submissions/candidates/).

## Data and setup

Install the local Python dependencies with `python -m pip install -r requirements.txt`. For the chemistry experiments, also install `rdkit`. For regenerating frozen embeddings, install `sentence-transformers`. The Colab notebooks have their own setup instructions. See the [HINT paper](https://doi.org/10.1016/j.patter.2022.100445) for model details.

Download the competition CSVs from the Kaggle Data tabs linked in the [assignment](AML_2026___Final_Project.pdf):

- `data/part1/` holds `outcome_{train,val,test}.csv`, `hint_smiles.csv`, `stopping_reason_{train,val}.csv`, and `sample_submission.csv`.
- `data/part2/` holds `outcome_{train,val,test}.csv` and `sample_submission.csv`. The main Part 2 refit also accepts these four files directly in `data/` or in `data/part1/`.
- `data/embeddings/` contains the cached PubMedBERT vectors and their row IDs. In a code-only export, get these files from the repository or regenerate them with `cd final && python part2_embed.py` using the Part 1 outcome files.

## Reproduce the figures and predictions

- **Part 1 HINT inference.** Open [the inference notebook](final/part1_hint_inference.ipynb) in Colab and follow its instructions for the three checkpoints and test inputs.
- **Part 1 validation.** Run [the analysis notebook](final/part1_complete.ipynb) with `final/` as its working directory. From the repo root, run `python final/part1_report_figure.py` to generate the report figure. The notebook includes the saved Midterm Kaggle and stopping-reason predictions. To refit the optional Midterm stopping-reason model, put the original Midterm `part1_{train,val,test}.csv` files in `data/midterm_part1/`.
- **Part 2 Model B.** From the repo root, run `python final/part2_final.py --output-dir /tmp/aml-part2-refit` to refit, evaluate, and export Model B. [The diagnostics notebook](final/part2_final_model.ipynb) reproduces the temporal-validation figure from the saved evaluation outputs.
- **Part 2 final blend.** From the repo root, run `python final/experiments/finetune/eval_finetune.py --output-dir /tmp/aml-part2-blend` to rebuild the submitted predictions from the saved Model B and three BiomedBERT test runs. The [fine-tuning notebook](final/experiments/finetune/part2_finetune_pubmedbert.ipynb) recreates the seed predictions in Colab. To use new outputs, pass `--base-submission` and `--prediction-dir`.

[Jacob’s experiment notes](README_Hausmann_2026-12-13.md), [Part 2 experiment guide](final/experiments/README.md), and the [Part 2 follow-up log](final/part2_experiment_log.md) detail the other experiments and their results.

## Build the report

Run `pdflatex -halt-on-error main.tex` twice from `report/`, or upload [the LaTeX source](report/main.tex) and the two figures in that directory to Overleaf. The report directory includes the figure copies for a standalone build. Their source code and generated outputs are in `final/`.

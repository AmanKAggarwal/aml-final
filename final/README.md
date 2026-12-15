# Final project code

Clinical trial outcome prediction, CS 5785. Aman Kumar Aggarwal, Jacob Hausmann, and Duaa Khalid.

This folder has the code for every result and figure in the report. Run all commands below from inside this folder.
The full repository is at https://github.com/AmanKAggarwal/aml-final.

## Notebooks

All outputs are saved, so the notebooks can be read without running them. Notebook 5 has no outputs because its
runs used the script version. Its predictions are in `experiments/finetune/predictions/`.

| Notebook | What it covers | Where it runs |
|---|---|---|
| `1_part1_hint_inference_colab.ipynb` | Part 1 Q2: pretrained HINT predictions | Colab CPU |
| `2_part1_analysis.ipynb` | Part 1 Q1-Q4 answers, HINT input check | Laptop |
| `3_part2_final_model.ipynb` | Part 2 models, final submission, written answers (Section 9) | Laptop |
| `4_part2_report_figure.ipynb` | Report Figure 4 and its diagnostics | Laptop |
| `5_part2_finetune_colab.ipynb` | BiomedBERT fine-tuning, 3 seeds per split | Colab T4 GPU, about 1.5 hours |

## Setup

```sh
python -m pip install -r requirements.txt
```

The code reads data from a `data/` folder **next to** this one, not inside it:

```
data/
  part1/        Kaggle files: outcome_{train,val,test}.csv, hint_smiles.csv,
                stopping_reason_{train,val}.csv, sample_submission.csv
  embeddings/   inclusion.npy, exclusion.npy, diseases.npy, drugs.npy, ids.npy
final/          this folder
```

- **Kaggle files:** download them from the Part 1 competition's Data tab. They are not included here.
- **Embeddings (about 130 MB):** download the five files from
  https://github.com/AmanKAggarwal/aml-final/tree/main/data/embeddings, or rebuild them with
  `python part2_embed.py`. Rebuilding needs `sentence-transformers` and is slow without a GPU.

## Reproduce the results

| Output | Command |
|---|---|
| Final Kaggle file, from saved Model B and fine-tuning predictions | `python experiments/finetune/eval_finetune.py --output-dir /tmp/aml-part2-blend` |
| Model B refit and evaluation | `python part2_final.py --output-dir /tmp/aml-part2-refit` |
| Figures 1 and 2 (architecture) | `python experiments/make_architecture_figures.py` |
| Figure 3 (Midterm calibration and ROC) | `python part1_report_figure.py` |
| Figure 4 (temporal validation) | Run notebook 4 |
| Figure 5 (blend shares) | `python part2_weight_figure.py` |

The first command and Figures 1, 2 and 5 need no Kaggle data or embeddings.

The submitted files are `submissions/hint_part1_submission.csv` (public log loss 0.61076) and
`submissions/part2_final_submission.csv` (0.58211).

## Fine-tuning data paths in Colab

- **Notebook 5** reads the three outcome CSVs from `MyDrive/aml_final_data` in Google Drive (`DATA_DIR` in its settings cell).
- **`experiments/finetune/part2_finetune_colab.py`** reads them from `/content`.

The other experiments in Table 3 are described in `experiments/README.md` and `part2_experiment_log.md`.

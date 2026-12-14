"""Plot how the blend shares in Model B and the final model were chosen.

Reads saved validation scores (no refitting):
  results/final_scores.csv                     MLP share inside Model B (part2_final.py)
  experiments/finetune/results/finetune_scores.csv   fine-tuned share inside the final blend
Writes figures/part2_blend_weights.{pdf,png} at the report's single-column width.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FINAL_DIR = Path(__file__).resolve().parent
COLORS = {"official": "#0173B2", "forward": "#DE8F05"}
LABELS = {"official": "Official", "forward": "Forward (2011-2013)"}


def mlp_curve():
    scores = pd.read_csv(FINAL_DIR / "results" / "final_scores.csv")
    names = {0.0: "Midterm LR + emb trees"}
    names.update({w: f"Midterm LR + emb trees + MLP {w}" for w in (0.2, 0.3, 0.4)})
    return {scheme: pd.Series({w: scores.query("scheme == @scheme and candidate == @name")["log_loss"].item()
                               for w, name in names.items()}) for scheme in COLORS}


def finetune_curve():
    scores = pd.read_csv(FINAL_DIR / "experiments" / "finetune" / "results" / "finetune_scores.csv")
    names = {0.0: "B"}
    names.update({w: f"B + fine-tuned {w}" for w in (0.1, 0.2, 0.3, 0.4, 0.5)})
    return {scheme: pd.Series({w: scores.query("scheme == @scheme and candidate == @name")["log_loss"].item()
                               for w, name in names.items()}) for scheme in COLORS}


def panel(ax, curves, chosen, xlabel, title):
    for scheme, series in curves.items():
        change = series - series.loc[0.0]
        ax.plot(change.index * 100, change.values, color=COLORS[scheme], marker="o", markersize=2.5,
                lw=1, label=LABELS[scheme])
    ax.axhline(0, color="#777777", lw=0.6, ls="--")
    ax.axvline(chosen * 100, color="#333333", lw=0.6, ls=":")
    ax.set_xlabel(xlabel)
    ax.set_title(title)


def main():
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6})
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.375, 1.45), layout="constrained", sharey=True)
    panel(left, mlp_curve(), 0.2, "MLP share (%)", "MLP in Model B")
    panel(right, finetune_curve(), 0.2, "Fine-tuned share (%)", "Fine-tuned in final")
    left.set_ylabel("Log loss change")
    fig.legend(*left.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=2)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    out = FINAL_DIR / "figures" / "part2_blend_weights"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=240)
    print(f"Saved {out}.pdf and .png")


if __name__ == "__main__":
    main()

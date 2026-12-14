"""Render the Midterm diagnostics at the final report's single-column width."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from midterm_model import PHASES, load_frame, predict_midterm

FINAL_DIR = Path(__file__).resolve().parent


def validation_predictions():
    root = FINAL_DIR.parent / "data"
    directory = root / "part1" if (root / "part1" / "outcome_val.csv").is_file() else root
    frame = load_frame(directory)
    validation = frame.loc[frame["split"].eq("val"), ["phase", "label"]].copy()
    with threadpool_limits(limits=2):
        return validation.assign(prob=predict_midterm(frame, fit="train", predict="val"))


def main(predictions=None):
    if predictions is None:
        predictions = validation_predictions()
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, (calibration, roc) = plt.subplots(1, 2, figsize=(3.375, 1.85), layout="constrained")
    edges = np.linspace(0, 1, 11)
    styles = (("#0173B2", "o"), ("#DE8F05", "s"), ("#029E73", "^"), ("#232b3c", "D"))
    for phase, (color, marker) in zip([*PHASES, "All"], styles, strict=True):
        group = predictions if phase == "All" else predictions[predictions["phase"].eq(phase)]
        bins = pd.cut(group["prob"], edges, include_lowest=True)
        rates = group.groupby(bins, observed=True).agg(
            predicted=("prob", "mean"), observed=("label", "mean"), count=("label", "size")
        ).query("count >= 5")
        calibration.plot(rates["predicted"], rates["observed"], color=color, marker=marker,
                         markersize=2.3, lw=1, label=phase)
        fpr, tpr, _ = roc_curve(group["label"], group["prob"])
        auc = roc_auc_score(group["label"], group["prob"])
        roc.plot(fpr, tpr, color=color, lw=1, label=f"{phase} {auc:.2f}")

    for ax in (calibration, roc):
        ax.plot([0, 1], [0, 1], "--", lw=0.65, color="#757575", zorder=0)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.spines[["top", "right"]].set_visible(False)
    calibration.set(title="Reliability", xlabel="Mean prediction", ylabel="Observed rate")
    roc.set(title="ROC by phase", xlabel="False positive rate", ylabel="True positive rate")
    calibration.legend(loc="upper left", frameon=False, labelspacing=0.15, handlelength=1.2)
    roc.legend(loc="lower right", frameon=False, labelspacing=0.15, handlelength=1.2)
    fig.savefig(FINAL_DIR / "figures" / "part1_report_calibration_roc.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

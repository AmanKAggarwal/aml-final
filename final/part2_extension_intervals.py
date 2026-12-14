"""Paired cluster intervals for the preregistered extension shortlist."""
from pathlib import Path

import pandas as pd

from part2_final import FINAL_DIR, bootstrap, data_directory


def main():
    data = data_directory()
    labeled = pd.concat([pd.read_csv(data / f"outcome_{split}.csv") for split in ("train", "val")])
    trials = labeled.set_index("ID")["trial_id"]
    results = FINAL_DIR / "results"
    names = ["B", "original C4 (1)", "normalized linear C10 (0.5)", "C4 + normalized linear",
             "older-holdout stack", "B calibrated", "C4 + normalized linear calibrated"]
    output = []
    for experiment, splits in (("backtest", ("2008-2009", "2010-2010")),
                               ("replay", ("official", "forward"))):
        for split in splits:
            frame = pd.read_csv(results / f"{experiment}_{split}.csv")
            predictions = {name: frame[name].to_numpy() for name in names if name in frame}
            intervals = bootstrap(
                frame["label"].to_numpy(), predictions, trials.loc[frame["ID"]].to_numpy(), base="B"
            )
            output.append(intervals.assign(split=split))
    intervals = pd.concat(output, ignore_index=True)
    intervals.to_csv(results / "extension_intervals.csv", index=False)
    print(intervals[["split", "candidate", "d_logloss", "d_logloss_lo", "d_logloss_hi"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()

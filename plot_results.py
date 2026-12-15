import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    results = Path("results")
    with (results / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, suffix, title in zip(axes, ["", "_hp"], ["RGB", "High-pass"]):
        values = np.array(
            [
                [
                    np.mean(
                        [
                            float(r["auc"])
                            for r in rows
                            if r["model"] == group + suffix and r["year"] == str(year)
                        ]
                    )
                    for year in range(2022, 2027)
                ]
                for group in "ABCDE"
            ]
        )
        axis.imshow(values, vmin=0.5, vmax=1, cmap="Blues", aspect="auto")
        axis.set_xticks(range(5), range(2022, 2027))
        axis.set_yticks(range(5), list("ABCDE"))
        axis.set_title(title)
        for (i, j), value in np.ndenumerate(values):
            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.75 else "black",
            )
    fig.suptitle("Mean ROC-AUC across three seeds")
    fig.savefig(results / "matrix.svg")
    plt.close(fig)

    with (results / "history.csv").open() as file:
        history = list(csv.DictReader(file))
    fig, axes = plt.subplots(
        2, 5, figsize=(13, 5), sharex=True, sharey=True, layout="constrained"
    )
    for axis, model in zip(axes.flat, list("ABCDE") + [g + "_hp" for g in "ABCDE"]):
        for column in ["train_loss", "val_loss"]:
            values = [
                [
                    float(r[column])
                    for r in history
                    if r["model"] == model and int(r["seed"]) == seed
                ]
                for seed in [42, 123, 2026]
            ]
            axis.plot(range(1, 13), np.mean(values, axis=0), label=column)
        axis.set_title(model)
    axes[0, 0].legend()
    fig.supxlabel("Epoch")
    fig.supylabel("Binary cross-entropy")
    fig.savefig(results / "learning.svg")


if __name__ == "__main__":
    main()

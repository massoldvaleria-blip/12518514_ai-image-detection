"""One final evaluation of selected checkpoints. Include the locked DRAGON reserve last."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from train import DEVICE, RESULTS_DIR, RUNS, SEEDS, Detector, epoch, load

METRICS = ["accuracy", "precision", "recall", "f1", "auc"]


def metrics(labels, scores):
    y = np.asarray(labels) == 1
    scores = np.asarray(scores)
    predicted = scores >= 0.5
    tp = (predicted & y).sum()
    assert 0 < y.sum() < len(y)
    positive = scores[y, None]
    negative = scores[~y]
    auc = (positive > negative).mean() + 0.5 * (positive == negative).mean()
    return [
        (predicted == y).mean(),
        tp / max(1, predicted.sum()),
        tp / y.sum(),
        2 * tp / (predicted.sum() + y.sum()),
        auc,
    ]


def main():
    split = json.loads(Path("metadata/split.json").read_text())
    with (
        (RESULTS_DIR / "metrics.csv").open("w", newline="") as file,
        (RESULTS_DIR / "predictions.csv").open("w", newline="") as raw,
    ):
        table = csv.writer(file)
        table.writerow(["model", "seed", "year"] + METRICS)
        predictions = csv.writer(raw)
        predictions.writerow(["model", "seed", "year", "id", "label", "score"])
        for year in [2022, 2023, 2024, 2025, 2026, "reserve"]:
            ids = split["sets"][str(year)]
            data = load(ids, split["images"])
            labels = data[1].cpu().numpy().astype(int)
            for name in RUNS:
                model = Detector(name.endswith("_hp")).to(
                    DEVICE, memory_format=torch.channels_last
                )
                for seed in SEEDS:
                    model.load_state_dict(
                        torch.load(
                            f"weights/{name}-{seed}.pt",
                            map_location=DEVICE,
                            weights_only=True,
                        )
                    )
                    scores = epoch(model, data)[2]
                    table.writerow([name, seed, year, *metrics(labels, scores)])
                    predictions.writerows(
                        [name, seed, year, k, y, float(s)]
                        for k, y, s in zip(ids, labels, scores)
                    )
            print("Scored", year, len(ids))


if __name__ == "__main__":
    main()

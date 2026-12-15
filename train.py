"""Fit two architectures across five cutoffs, using only development data for selection."""

import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path("results")
SEEDS = [42, 123, 2026]
RUNS = [group + suffix for group in "ABCDE" for suffix in ("", "_hp")]
EPOCHS = 12
BATCH_SIZE = 64


class Detector(nn.Module):
    def __init__(self, highpass=False):
        super().__init__()
        self.highpass = highpass
        channels = 3
        layers = []
        for width in [16, 32, 64, 96]:
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            channels = width
        self.network = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(96, 1)
        )

    def forward(self, x):
        if self.highpass:
            x = 4 * (
                x - F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
            )
        return self.network(x.contiguous(memory_format=torch.channels_last)).flatten()


def load(ids, images):
    inputs = []
    for key in ids:
        path = Path("data") / (key + ".jpg")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == images[key]["sha"]
        with Image.open(path) as image:
            inputs.append(np.array(image))
    x = torch.from_numpy(np.stack(inputs)).permute(0, 3, 1, 2).to(DEVICE)
    y = torch.tensor(
        [images[key]["label"] for key in ids], device=DEVICE, dtype=torch.float
    )
    return x, y


def epoch(model, data, optimizer=None):
    x, y = data
    training = optimizer is not None
    model.train(training)
    order = (
        torch.randperm(len(y), device=DEVICE)
        if training
        else torch.arange(len(y), device=DEVICE)
    )
    scores = []
    losses = []
    with torch.set_grad_enabled(training):
        for ids in order.split(BATCH_SIZE):
            batch = x[ids].float() / 127.5 - 1
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"
            ):
                logits = model(batch).float()
                loss = F.binary_cross_entropy_with_logits(logits, y[ids])
            if training:
                loss.backward()
                optimizer.step()
            losses.append(loss.detach() * len(ids))
            scores.append(logits.detach().sigmoid())
    scores = torch.cat(scores)
    accuracy = ((scores >= 0.5) == y[order]).float().mean()
    return float(sum(losses) / len(y)), float(accuracy), scores.cpu().numpy()


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    Path("weights").mkdir(exist_ok=True)
    split = json.loads(Path("metadata/split.json").read_text())
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE,
    }
    print(info)
    (RESULTS_DIR / "device.json").write_text(json.dumps(info))
    validation = load(split["sets"]["validation"], split["images"])
    with (RESULTS_DIR / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "model",
                "seed",
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "elapsed_s",
            ]
        )
        for name in RUNS:
            if not name.endswith("_hp"):
                training = load(split["sets"][name[0]], split["images"])
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = Detector(name.endswith("_hp")).to(
                    DEVICE, memory_format=torch.channels_last
                )
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
                start = time.monotonic()
                best = float("inf")
                for step in range(1, EPOCHS + 1):
                    loss, acc, _ = epoch(model, training, optimizer)
                    val, validation_accuracy, _ = epoch(model, validation)
                    assert np.isfinite(loss + val)
                    if val < best:
                        torch.save(model.state_dict(), f"weights/{name}-{seed}.pt")
                        best = val
                    writer.writerow(
                        [
                            name,
                            seed,
                            step,
                            loss,
                            acc,
                            val,
                            validation_accuracy,
                            time.monotonic() - start,
                        ]
                    )
                    file.flush()
                    if step in [4, 8, EPOCHS]:
                        print(
                            name,
                            seed,
                            step,
                            round(loss, 3),
                            round(acc, 3),
                            round(val, 3),
                            round(validation_accuracy, 3),
                        )


if __name__ == "__main__":
    main()

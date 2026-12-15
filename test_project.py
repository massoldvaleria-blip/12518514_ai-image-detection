"""Fast checks without downloading any training images."""

import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import prepare_data as fetch
from evaluate import metrics
from train import Detector, epoch


def audit_results():
    split = json.loads(Path("metadata/split.json").read_text())
    scores = defaultdict(list)
    with Path("results/predictions.csv").open() as f:
        for model, seed, year, key, label, score in list(csv.reader(f))[1:]:
            assert int(label) == split["images"][key]["label"]
            assert 0 <= float(score) <= 1
            scores[model, seed, year].append((key, int(label), float(score)))
    assert len(scores) == 180
    with Path("results/metrics.csv").open() as f:
        for model, seed, year, *values in list(csv.reader(f))[1:]:
            rows = scores.pop((model, seed, year))
            assert [r[0] for r in rows] == split["sets"][year]
            y = np.array([r[1] for r in rows])
            p = np.array([r[2] for r in rows])
            tn, fp, fn, tp = np.bincount(2 * y + (p >= 0.5), minlength=4)
            ranks = np.array([1 + (p < v).sum() + ((p == v).sum() - 1) / 2 for v in p])
            n = y.sum()
            auc = (ranks[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
            check = [
                (tp + tn) / len(y),
                tp / max(1, tp + fp),
                tp / (tp + fn),
                2 * tp / (2 * tp + fp + fn),
                auc,
            ]
            np.testing.assert_allclose(check, np.array(values, float), atol=1e-8)
    assert not scores
    print(
        "180 comparisons verified, including image order, source labels and rank AUC."
    )


class Checks(unittest.TestCase):
    def test_results_consistency(self):
        audit_results()

    def test_preprocess(self):
        with TemporaryDirectory() as folder, patch.object(fetch, "ROOT", Path(folder)):
            fetch.save(Image.new("L", (512, 300)), "x")
            with Image.open(Path(folder) / "x.jpg") as im:
                self.assertEqual((im.size, im.mode), ((256, 256), "RGB"))
            with self.assertRaises(ValueError):
                fetch.save(Image.new("RGB", (255, 800)), "tiny")

    def test_metrics_and_ties(self):
        np.testing.assert_allclose(
            metrics([1, 1, 0, 0], [0.9, 0.4, 0.7, 0.1]), [0.5, 0.5, 0.5, 0.5, 0.75]
        )
        np.testing.assert_allclose(metrics([1, 0], [0.1, 0.1]), [0.5, 0, 0, 0, 0.5])

    def test_no_leakage(self):
        data = json.loads(Path("metadata/split.json").read_text())
        groups = {}
        images = data["images"]
        self.assertEqual(len(images), len({r["sha"] for r in images.values()}))
        for name, ids in data["sets"].items():
            self.assertEqual(len(set(ids)), len(ids))
            partition = (
                "train" if name in "ABCDE" else "test" if name.isdigit() else name
            )
            for key in ids:
                r = images[key]
                self.assertEqual(groups.setdefault(r["group"], partition), partition)
                if name.isdigit() and r["label"]:
                    self.assertEqual(r["year"], int(name))
            for a, b in zip(ids[::2], ids[1::2]):
                self.assertEqual((images[a]["label"], images[b]["label"]), (1, 0))
                self.assertEqual(images[a]["motif"], images[b]["motif"])

    def test_recent_tasks(self):
        data = json.loads(Path("metadata/split.json").read_text())
        sets = data["sets"]
        rows = [r for r in data["images"].values() if "original_group" in r]
        tasks = {r["id"]: Path(r["file"]).stem.rsplit("-", 1)[0] for r in rows}
        train = set(sets["E"]).intersection(tasks)
        test = set(sets["2025"] + sets["2026"]).intersection(tasks)
        self.assertEqual(len(train), 98)
        self.assertEqual(len(test), 93)
        self.assertEqual(train | test, set(tasks))
        self.assertTrue({tasks[k] for k in train}.isdisjoint(tasks[k] for k in test))
        self.assertEqual(
            set(sets["D"]).intersection(tasks),
            {k for k in train if data["images"][k]["year"] == 2025},
        )

    def test_matched_training(self):
        data = json.loads(Path("metadata/split.json").read_text())
        sets = data["sets"]
        for n, name in enumerate("ABCDE", 1):
            self.assertEqual(sets[name][1::2], sets["A"][1::2])
            rows = [data["images"][k] for k in sets[name][::2]]
            self.assertEqual({r["year"] for r in rows}, set(range(2022, 2022 + n)))
            for k, old in zip(sets[name][::2], sets["A"][::2]):
                r = data["images"][k]
                if r["year"] <= 2024:
                    self.assertEqual(r["group"], data["images"][old]["group"])
            self.assertEqual(len(rows), 1416)

    def test_highpass(self):
        model = Detector(True).eval()
        x = torch.ones(2, 3, 32, 32)
        with torch.no_grad():
            torch.testing.assert_close(
                model(x), model.network(torch.zeros_like(x)).flatten()
            )
            x[:, :, 16, 16] = 0
            expected = 4 * (
                x - torch.nn.functional.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
            )
            torch.testing.assert_close(model(x), model.network(expected).flatten())

    def test_same_capacity(self):
        for highpass in [False, True]:
            model = Detector(highpass)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 79281)

    def test_cpu_update(self):
        with patch("train.DEVICE", "cpu"):
            for highpass in (True, False):
                model = Detector(highpass)
                before = model.network[-1].weight.detach().clone()
                batch = (
                    torch.randint(256, (4, 3, 256, 256)),
                    torch.tensor([0.0, 1.0, 0.0, 1.0]),
                )
                loss, _, scores = epoch(
                    model, batch, torch.optim.AdamW(model.parameters())
                )
                self.assertTrue(np.isfinite(loss))
                self.assertEqual(scores.shape, (4,))
                self.assertFalse(torch.equal(before, model.network[-1].weight))

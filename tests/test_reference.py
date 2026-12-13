# SPDX-License-Identifier: MIT
"""Run with python -m unittest discover -s tests -v."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from kgdasr import Rollout, RolloutConfig, stage_masks
from kgdasr.demo import example_models, example_readout, synthetic_inputs, write_csv


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_alignment_and_bounds(self):
        weather, static = synthetic_inputs(9)
        model = Rollout()
        out = model(weather, static)
        x = out["states"]
        self.assertEqual(x.shape, (4, 9, 4))
        torch.testing.assert_close(x[:, 0], model.initial.expand(4, -1))
        torch.testing.assert_close(x[:, 1], torch.lerp(x[:, 0], x[:, 3], 1 / 3))
        torch.testing.assert_close(x[:, 7], (x[:, 6] + x[:, 8]) / 2)
        self.assertTrue(((x >= model.lower) & (x <= model.upper)).all())
        torch.testing.assert_close(out["raw"], out["coupled"])
        self.assertEqual(out["sequence"].shape[-1], 16)
        self.assertEqual(out["context"].shape[-1], 28)
        self.assertTrue((stage_masks(weather).sum(1) > 0).all())

    def test_matched_rainfall(self):
        weather, static = synthetic_inputs()
        model, _ = example_models()
        out = model(weather, static)
        x = out["states"]
        torch.testing.assert_close(x[:2, :46], x[2:, :46])
        self.assertTrue((x[2:, 105, 3] < x[:2, 105, 3]).all())
        self.assertTrue(((out["static_gates"] - 1).abs() <= .100001).all())
        w = out["windows"]
        self.assertEqual(w["contributions"].shape, (4, 4, 6))
        torch.testing.assert_close(w["contributions"].sum(-1), w["window_stress"])
        self.assertTrue(((w["factor"] >= .78) & (w["factor"] <= 1)).all())
        single = model(weather[2:3], static[2:3])
        torch.testing.assert_close(out["endpoint"][2:3], single["endpoint"])

    def test_gradients(self):
        weather, static = synthetic_inputs()
        model, _ = example_models()
        model(weather.requires_grad_(), static)["endpoint"].sum().backward()
        for value in (weather, model.coupling.net[-1].weight, model.windows.raw_sensitivity):
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.abs().max().item(), 0.)

    def test_frozen_features(self):
        weather, static = synthetic_inputs(13)
        for name in ("transformer", "lstm"):
            model, head = example_models(readout=name)
            result = model(weather, static)
            before = result["states"].detach().clone()
            correction = example_readout(head, result)
            self.assertEqual(correction.shape, (4,))
            correction.sum().backward()
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertIsNotNone(head.corn_head.weight.grad)
            torch.testing.assert_close(result["states"], before)
            _, same = example_models(readout=name)
            torch.testing.assert_close(correction, example_readout(same, result))

    def test_export(self):
        weather, static = synthetic_inputs(7)
        out = Rollout(RolloutConfig(stride=1))(weather, static)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "traces.csv"
            write_csv(path, weather, out)
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 28)
            self.assertEqual(float(rows[-1]["lai"]), out["states"][-1, -1, 0].item())
            with self.assertRaises(FileExistsError):
                write_csv(path, weather, out)

    def test_invalid_inputs(self):
        weather, static = synthetic_inputs(4)
        model = Rollout()
        with self.assertRaises(ValueError):
            RolloutConfig(stride=0)
        with self.assertRaises(ValueError):
            model(weather[..., :6], static)
        with self.assertRaises(ValueError):
            model(weather, static + .1)
        weather[0, 0, 1] = torch.nan
        with self.assertRaises(ValueError):
            model(weather, static)


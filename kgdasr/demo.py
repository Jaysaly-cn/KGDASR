# SPDX-License-Identifier: MIT
"""A matched rainfall perturbation on synthetic seasons, without checkpoints."""

import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn

from . import PhysicsConditionedResidual, Rollout, RolloutConfig, stage_masks
from .windows import WINDOW_NAMES

SCENARIOS = ("baseline", "less_rain")
CROPS = ("corn", "soybean")
RESPONSES = ("temperature", "water", "nitrogen", "vpd", "development")


def synthetic_inputs(days=151):
    """Two crops per scenario. Only precipitation changes between scenarios."""
    day = torch.arange(days, dtype=torch.float32)
    season = torch.sin(math.pi * day / max(1, days - 1))
    temp = 16 + 12 * season + 3 * torch.sin(day / 5)
    dgdd = (temp - 10).relu()
    weather = torch.stack((
        2.8 + 1.8 * torch.cos(day / 3), 2 + 3 * season, 12 + 11 * season,
        temp, .6 + .9 * season, dgdd, dgdd.cumsum(0),
    ), dim=-1).repeat(4, 1, 1)
    weather[2:, 45:105, 0] *= .25
    static = torch.zeros(4, 11)
    static[:, 3], static[:, 7], static[:, 8] = 1.3, 1., 6.5
    static[:, 10] = torch.tensor([1., 5., 1., 5.])
    return weather, static


def example_models(seed=42, stride=3, readout="transformer"):
    """Generate unfitted example parameters without changing the caller's CPU RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = Rollout(RolloutConfig(stride=stride))
        # The default coupling is neutral. Make modulation visible in this demo.
        for layer in (model.coupling.net[-1], model.coupling.static_gate[-1]):
            nn.init.normal_(layer.weight, std=.04)
        head = PhysicsConditionedResidual(16, 28, model_type=readout)
    return model.eval(), head.eval()


def example_readout(head, result):
    """Fixed example scales only. Return a correction separately from the rollout."""
    seq = result["sequence"].detach()
    ctx = result["context"].detach()
    seq_scale = seq.new_tensor([10, 5, 25, 30, 2, 20, 1700, 6, 20, 150, .5] + [1] * 5)
    ctx_scale = ctx.new_tensor([1] * 11 + [150, 6, 6, 20, 150, .5] + [1] * 5
                               + [1700, 1] + [3] * 4)
    residual = head(seq / seq_scale, ctx / ctx_scale, ctx[:, 10].long(), stage_masks(seq))
    return 10. * residual  # illustrative residual scale: 10 bu/ac


def write_csv(path, weather, out):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "crop", "day", "rain_mm", "lai", "biomass_t_ha",
                         "nitrogen_kg_ha", "soil_water", "stress_multiplier"]
                        + ["raw_" + name for name in RESPONSES]
                        + ["coupled_" + name for name in RESPONSES]
                        + ["gate_" + name for name in WINDOW_NAMES])
        daily = torch.cat((weather[..., :1], out["states"], out["stress"][..., None],
                           out["raw"], out["coupled"], out["windows"]["gates"]), -1)
        for i, series in enumerate(daily.tolist()):
            for day, values in enumerate(series):
                writer.writerow([SCENARIOS[i // 2], CROPS[i % 2], day, *values])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stride", type=int, choices=[1, 3], default=3)
    parser.add_argument("--readout", choices=["transformer", "lstm"], default="transformer")
    parser.add_argument("--csv", type=Path, help="new file for daily traces (no overwrite)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, head = example_models(args.seed, args.stride, args.readout)
    weather, static = synthetic_inputs()
    result = model(weather, static)
    correction = example_readout(head, result)
    print("Synthetic inputs | untrained example parameters | yields in bu/ac")
    print(f"seed={args.seed}  stride={args.stride}  readout={args.readout}")
    print("scenario    crop      peak LAI  min water  structured  correction    total")
    for i, value in enumerate(result["endpoint"]):
        peak = result["states"][i, :, 0].max()
        water = result["states"][i, :, 3].min()
        print(f"{SCENARIOS[i // 2]:11} {CROPS[i % 2]:8} {peak:8.2f} {water:10.3f}"
              f" {value:11.2f} {correction[i]:+11.2f} {value + correction[i]:8.2f}")
    if args.csv:
        if args.csv.suffix.lower() != ".csv":
            parser.error("--csv must end in .csv")
        try:
            write_csv(args.csv, weather, result)
        except OSError as exc:
            parser.error(str(exc))
        print(f"Daily traces: {args.csv}")


if __name__ == "__main__":
    main()


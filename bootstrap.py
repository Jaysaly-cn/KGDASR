# SPDX-License-Identifier: MIT
"""Paired RMSE intervals for one family of aligned county-level predictions."""
import argparse
import csv
from collections import defaultdict

import numpy as np


def load(path):
    """Align the same trajectories across models and seeds before resampling."""
    groups = defaultdict(dict)
    with open(path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row.get("partition", "test") not in {"test", "frozen_test"}:
                continue
            group = groups[row["model"], int(row["seed"])]
            key = row["sample_id"]
            if not key or key in group:
                raise ValueError(f"Empty or duplicate sample ID: {key}")
            y, pred = float(row["target_bu_ac"]), float(row["pred_bu_ac"])
            if not np.isfinite([y, pred]).all() or not row["county"] or not row["crop"]:
                raise ValueError(f"Invalid record for {key}")
            group[key] = (row["county"], row["crop"], y, pred - y)
    models = sorted({m for m, s in groups})
    seeds = sorted({s for m, s in groups})
    if len(models) < 2:
        raise ValueError("Provide at least two models")
    base = groups[models[0], seeds[0]]
    ids = sorted(base)
    errors = {}
    for model in models:
        runs = []
        for seed in seeds:
            g = groups[model, seed]
            if g.keys() != base.keys() or any(g[k][:3] != base[k][:3] for k in ids):
                raise ValueError(f"Misaligned IDs, counties, crops or targets: {model}, {seed}")
            runs.append([g[k][3] for k in ids])
        errors[model] = np.asarray(runs)
    return errors, np.array([base[k][0] for k in ids]), np.array([base[k][1] for k in ids])


def trajectory_intervals(errors, reference, draws=10000):
    """Table 1: sample seeds and trajectories independently, paired across models."""
    s, n = errors[reference].shape
    rng = np.random.default_rng(42)
    seeds = rng.integers(s, size=(draws, s))
    samples = rng.integers(n, size=(draws, n))

    def pooled(e):
        out = np.empty(draws)
        for start in range(0, draws, 500):
            b = slice(start, start + 500)
            selected = e[seeds[b, :, None], samples[b, None, :]]
            out[b] = np.sqrt(np.mean(selected**2, axis=(1, 2)))
        return out

    baseline = pooled(errors[reference])
    return {m: np.quantile(pooled(e) - baseline, [0.025, 0.975])
            for m, e in errors.items() if m != reference}


def county_intervals(errors, counties, crops, reference, families=6, draws=50000):
    """Simultaneous bands over all model-by-scope contrasts in the input family."""
    if families < 1:
        raise ValueError("families must be positive")
    s = errors[reference].shape[0]
    labels, index = np.unique(counties, return_inverse=True)
    k = len(labels)
    rng = np.random.Generator(np.random.PCG64(20261026))
    sw = np.empty((draws, s))
    cw = np.empty((draws, k))
    # Preserve the order of the two random draws in each original block.
    for start in range(0, draws, 500):
        b = slice(start, start + 500)
        size = min(500, draws - start)
        sw[b] = rng.multinomial(s, np.full(s, 1 / s), size=size)
        cw[b] = rng.multinomial(k, np.full(k, 1 / k), size=size)

    points, deltas = {}, {}
    for scope in [None, *np.unique(crops)]:
        keep = np.ones(len(crops), dtype=bool) if scope is None else crops == scope
        cluster = index[keep]
        denom = cw @ np.bincount(cluster, minlength=k)
        if np.any(denom == 0):
            raise ValueError("An empty crop draw occurred; no draws were discarded")

        def rmse(e):
            squared = e[:, keep] ** 2
            sums = np.stack([np.bincount(cluster, weights=x, minlength=k)
                             for x in squared], axis=1)
            return np.sqrt(squared.mean(axis=1)), np.sqrt((cw @ sums) / denom[:, None])

        point0, boot0 = rmse(errors[reference])
        for model, e in errors.items():
            if model == reference:
                continue
            point, boot = rmse(e)
            key = (model, scope)
            points[key] = np.mean(point - point0)
            deltas[key] = np.sum(sw * (boot - boot0), axis=1) / s

    sd = {key: values.std(ddof=1) for key, values in deltas.items()}
    if not all(np.isfinite(v) and v > 0 for v in sd.values()):
        raise ValueError("Cannot standardize a degenerate contrast")
    maxima = np.maximum.reduce([abs(deltas[k] - points[k]) / sd[k] for k in points])
    critical = np.quantile(maxima, 1 - 0.05 / families)
    return {k: (v, v - critical * sd[k], v + critical * sd[k]) for k, v in points.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    parser.add_argument("--reference", default="KG-DASR")
    parser.add_argument("--families", type=int, default=6)
    args = parser.parse_args()
    errors, counties, crops = load(args.predictions)
    if args.reference not in errors:
        parser.error("Reference model not found")
    raw = trajectory_intervals(errors, args.reference)
    bands = county_intervals(errors, counties, crops, args.reference, args.families)
    print(f"{len(bands)} contrasts in this family; correction across {args.families} families")
    for model, (lo, hi) in raw.items():
        delta, a, b = bands[model, None]
        print(f"{model}: delta={delta:.4f}, 95%=[{lo:.4f}, {hi:.4f}], adjusted=[{a:.4f}, {b:.4f}]")


if __name__ == "__main__":
    main()

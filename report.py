# SPDX-License-Identifier: MIT
"""Aggregate independent training runs and display the archived paired intervals."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parent / "data"
SEEDS = [42, 2027, 3407, 8811, 12345]


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def stats(rows, key, digits=2, scale=1):
    if sorted(int(r["seed"]) for r in rows) != SEEDS:
        raise ValueError(f"Missing or duplicated training seeds: {key}")
    values = [scale * float(r[key]) for r in rows]
    return f"{mean(values):.{digits}f} +/- {stdev(values):.{digits}f}"


def report():
    runs = defaultdict(list)
    for row in read("scores.csv"):
        runs[row["method"]].append(row)
    intervals = read("intervals.csv")
    pairs = {r["method"]: r for r in intervals}
    if len(pairs) != len(intervals) or set(pairs) != set(runs) - {"KG-DASR"}:
        raise ValueError("Intervals and comparator names disagree")
    rmse = {k: mean(float(r["rmse_bu_ac"]) for r in v) for k, v in runs.items()}
    print("Method | RMSE | MAE | R2 | Delta RMSE | 95% CI | Adjusted 95% CI")
    for method in sorted(runs, key=rmse.get):
        rows = runs[method]
        line = [method, stats(rows, "rmse_bu_ac"), stats(rows, "mae_bu_ac"), stats(rows, "r2", 4)]
        if method in pairs:
            delta = rmse[method] - rmse["KG-DASR"]
            pair = {k: float(v) for k, v in pairs[method].items() if k != "method"}
            if abs(delta - pair["delta"]) > 1e-8:
                raise ValueError(f"Archived comparison differs for {method}")
            line.append(f"{delta:.2f}")
            for prefix in ("", "adjusted_"):
                lo, hi = pair[prefix + "low"], pair[prefix + "high"]
                line.append(f"[{lo:.2f}, {hi:.2f}]")
        else:
            line.extend(["--"] * 3)
        print(" | ".join(line))
    readout = read("readout.csv")
    for key in ("mean_abs_residual_over_physical", "fraction_residual_smaller_than_physical",
                "fraction_residual_improves_physical_error"):
        print(f"{key}: {stats(readout, key, scale=100)}%")


if __name__ == "__main__":
    report()

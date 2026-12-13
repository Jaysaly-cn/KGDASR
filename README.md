# KG-DASR | AAAI 2027

Kaijie Yu, Mengting Bian, Huijia Kang, Hongwei Yao, Jiajun Bu, and Xiaoxu Cai.
**KG-DASR: Knowledge-Guided Differentiable Auditable State Rollout for Partially Observed Systems**. AAAI-27.

## Reproduce the summary tables

Run `python report.py` with Python 3.9 or later. No third-party dependencies, network access, GPU, or model weights are required.

| Five-seed result | Mean +/- sample SD |
| --- | ---: |
| RMSE (bu/ac) | 11.59 +/- 0.26 |
| MAE (bu/ac) | 8.31 +/- 0.30 |
| R2 | 0.9694 +/- 0.0014 |
| Relative readout correction | 7.12 +/- 0.32% |

The report covers the county-disjoint benchmark (813 training, 145 validation, 240 test trajectories; 71 test counties). This is not the earlier AgriWorld development split.

- `data/scores.csv`: one record per method and training seed. The script calculates means, sample standard deviations, and comparator minus KG-DASR mean RMSE. Positive differences favor KG-DASR. RMSE and MAE are in bu/ac.
- `data/readout.csv`: pooled per-seed correction statistics from the same five runs. Values are fractions; the report converts them to percent.
- `data/intervals.csv`: archived paired 95% intervals. The first pair uses 10,000 seed/trajectory bootstrap draws with pooled squared errors. The adjusted pair uses 50,000 seed/county draws, averaging per-seed RMSE, with simultaneous adjustment over 69 contrasts in six families. The report checks point estimates and displays the saved intervals; it does not regenerate them from aggregate scores.

This release supports verification of Table 1 and the readout rows of Table 2. It does not include training, model checkpoints, individual predictions, or the underlying observations.

## Evaluate other predictions

Use [bootstrap.py](bootstrap.py) with NumPy and your own aligned predictions
to compute paired intervals. The [reproduction guide](REPRODUCIBILITY.md)
specifies the input format, split, seeds and run counts. See [metrics](METRICS.md)
for the estimators, [environment](environment.json) for the training host
and [hyperparameters](hyperparameters.json) for recorded model settings.

## License

Only the Python scripts are released under the [MIT license](LICENSE).
This license does not cover the tables, configuration files, documentation,
paper, data or any unreleased software or model weights.

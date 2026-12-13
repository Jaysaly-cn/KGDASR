# KG-DASR | AAAI 2027

Kaijie Yu, Mengting Bian, Huijia Kang, Hongwei Yao, Jiajun Bu, and Xiaoxu Cai.
**KG-DASR: Knowledge-Guided Differentiable Auditable State Rollout for Partially Observed Systems**. AAAI-27.

KG-DASR models a system through named states that evolve over time. In the
crop example, daily weather drives canopy growth, biomass accumulation,
nitrogen cycling and soil water. A separate sequence model reads the frozen
trajectory and corrects the final estimate without changing those states.

| Goal | Start here | Requirements |
| --- | --- | --- |
| Trace a rainfall perturbation | `python -m kgdasr.demo` | PyTorch, CPU |
| Recompute published summary statistics | `python report.py` | Python only |
| Estimate intervals on your predictions | [Paired bootstrap](REPRODUCIBILITY.md) | NumPy |

## Run a synthetic season

From the repository root in an environment with PyTorch 2 or later:

```bash
python -m kgdasr.demo --csv traces.csv
python -m kgdasr.demo --readout lstm --stride 1
python -m unittest discover -s tests -v
```

Alternatively, install the package with `python -m pip install .`. The demo
requires no data download, checkpoint or GPU. It compares corn and soybean
under two identical weather sequences except for a 75% rainfall reduction on
days 45 through 104. In the CSV, compare `soil_water`, `raw_water` and
`coupled_water` before and after the change. Use a new filename for each run.

**The demo uses untrained parameters.** The [reference implementation](MODEL.md)
exposes the coupling head, phase integration, a simplified differentiable
rollout and both readouts. It illustrates the computation, not the paper's
trained predictions. The results below come from a separate evaluation archive.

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

## Citation

```bibtex
@inproceedings{yu2027kgdasr,
  title = {{KG-DASR}: Knowledge-Guided Differentiable Auditable State Rollout for Partially Observed Systems},
  author = {Yu, Kaijie and Bian, Mengting and Kang, Huijia and Yao, Hongwei and Bu, Jiajun and Cai, Xiaoxu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## License

Only the Python source files are released under the [MIT license](LICENSE).
This license does not cover the tables, configuration files, documentation,
paper, data or any unreleased software or model weights.

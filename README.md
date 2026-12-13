<h1 align="center">KG-DASR</h1>

<p align="center">
  <strong>Knowledge-Guided Differentiable Auditable State Rollout for Partially Observed Systems</strong><br>
  AAAI 2027 &nbsp; &middot; &nbsp; Kaijie Yu, Mengting Bian, Huijia Kang, Hongwei Yao, Jiajun Bu, Xiaoxu Cai
</p>

<p align="center">
  <a href="paper/KG-DASR-AAAI27.pdf"><b>Paper (PDF)</b></a> &nbsp; / &nbsp;
  <a href="paper/README.md">Four figures</a> &nbsp; / &nbsp;
  <a href="#try-a-drier-season">CPU demo</a> &nbsp; / &nbsp;
  <a href="MODEL.md">Model guide</a> &nbsp; / &nbsp;
  <a href="REPRODUCIBILITY.md">Evaluation</a> &nbsp; / &nbsp;
  <a href="#citation">Cite</a>
</p>

![A synthetic corn season: weather drives factor responses and four crop states. The rollout produces a structured yield, then a frozen-trajectory readout corrects it on day 150.](assets/rollout.gif)

*One frame per three-day step. The green curve shows what the structured model
would yield if the season ended at that step, not a forecast of the final harvest.
Only day 150 uses the full trajectory for the readout correction.*

**When the rain comes back, does the soil recover right away?** A final yield
estimate alone cannot tell you. KG-DASR lets you follow the states that lead
to it. In our crop study, those states are leaf area index, biomass, mineral
nitrogen and soil water. A separate readout corrects the final estimate
without changing the history.

## Try a drier season

Run from the repository root with PyTorch 2 or later. No GPU, data download
or checkpoint is needed.

```bash
python -m kgdasr.demo --csv traces.csv
```

<details>
<summary>Recreate the animation</summary>

From the repository root, with PyTorch and Arial or DejaVu Sans installed:

```bash
python -m pip install "Pillow>=10.4"
python animate.py --output corn.gif
```

[animate.py](animate.py) runs the reduced-rainfall corn example with seed 42
and untrained parameters. At each step it recomputes the structured endpoint
using only the weather up to that day. Bar lengths represent response multipliers
on a 0–1 scale. VPD is vapor pressure deficit; PAR is photosynthetically active
radiation. The plant is a schematic, not an observed image.

</details>

![Simulated volumetric soil water: rain returns on day 105, with the low point at day 108](assets/rainfall.svg)

The two corn runs share the same weather except for **75% less rain on days
45–104**. Rain returns to baseline on day 105. Soil water in the drier run
reaches its minimum of **0.236 on day 108**, then begins to recover.
This is a synthetic example with untrained parameters and a three-day solver
step. The timing illustrates what you can inspect, not a measured field delay.

Try `python -m kgdasr.demo --stride 1 --csv daily.csv` to see how the solver
step affects the trace. Compare `soil_water`, `raw_water` and `coupled_water`
for the same crop and day. Both CSV files also contain soybean runs.

<details>
<summary>Install the package, swap the readout or run the tests</summary>

```bash
python -m pip install .
python -m kgdasr.demo --readout lstm
python -m unittest discover -s tests -v
```

Use a new filename for each CSV export. The demo never overwrites a trace.
See the [model guide](MODEL.md) for tensor shapes and example parameters.

</details>

## Inside the model

[![Figure 2: Daily forcing drives the state rollout. A separate readout corrects the structured endpoint.](assets/fig2.png)](paper/README.md#2-where-does-the-correction-enter)

*Figure 2 from the [accepted manuscript](paper/KG-DASR-AAAI27.pdf).*
Follow the blue path to see what changes during rollout. The readout on
the right learns from frozen features.

| Question | Code |
| --- | --- |
| How does yesterday's state change today's response? | [Coupling head](kgdasr/coupling.py) and [state update](kgdasr/rollout.py) |
| When does a stressor matter? | [Four overlapping phases](kgdasr/windows.py) |
| What changes after the rollout is frozen? | [Transformer and LSTM readouts](kgdasr/readout.py) |

[Explore all four paper figures](paper/README.md) &middot; [Reference implementation and simplifications](MODEL.md)

## Reproduce the summary tables

The following numbers come from the paper's five trained runs, **not** from
the synthetic demo. Run `python report.py` with Python 3.9 or later and no
third-party dependencies.

| Held-out county metric | Mean ± sample SD |
| --- | ---: |
| RMSE (bu/ac) | 11.59 ± 0.26 |
| MAE (bu/ac) | 8.31 ± 0.30 |
| R² | 0.9694 ± 0.0014 |
| Relative readout correction | 7.12 ± 0.32% |

The county-disjoint benchmark contains 813 training, 145 validation and
240 test trajectories, with 71 counties in the test split.

<details>
<summary>What's in the evaluation archive?</summary>

- `data/scores.csv`: one record per method and training seed. The script calculates means, sample standard deviations, and comparator minus KG-DASR mean RMSE. Positive differences favor KG-DASR. RMSE and MAE are in bu/ac.
- `data/readout.csv`: pooled per-seed correction statistics from the same five runs. Values are fractions; the report converts them to percent.
- `data/intervals.csv`: archived paired 95% intervals. The first pair uses 10,000 seed/trajectory bootstrap draws with pooled squared errors. The adjusted pair uses 50,000 seed/county draws, averaging per-seed RMSE, with simultaneous adjustment over 69 contrasts in six families. The report checks point estimates and displays the saved intervals; it does not regenerate them from aggregate scores.

This release supports verification of Table 1 and the readout rows of Table 2. It does not include training, model checkpoints, individual predictions, or the underlying observations.

</details>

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
paper, illustrations, data or any unreleased software or model weights.
The [author's accepted manuscript](paper/KG-DASR-AAAI27.pdf) and Figures 1–4
are credited to the AAAI-27 paper above. Copyright © 2027, Association for the
Advancement of Artificial Intelligence. This is not the version of record.

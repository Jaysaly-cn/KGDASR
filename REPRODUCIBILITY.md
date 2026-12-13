# Reproducing the reported statistics

## Evidence and scope

Run `python report.py` from the repository root. It uses only the Python
standard library. It reads 45 method-seed rows, five readout rows and eight
archived comparisons. No downloaded weights or private paths are required.
For KG-DASR, expect RMSE 11.59 +/- 0.26 bu/ac and a mean relative correction
of 7.12 +/- 0.32%. The script verifies each unrounded difference in mean RMSE
against the interval archive. It cannot infer intervals from seed means.

The report is for statistical verification. The separate [reference model](MODEL.md)
uses synthetic inputs and untrained parameters. Neither reconstructs the
training data, refits the models or publishes sample-level predictions.
[Environment](environment.json) records the original training host, not the
requirements for running this report. [Hyperparameters](hyperparameters.json)
records available settings, not all development trials. The standard baseline
protocol applies to the supervised baseline stage; the rollout and the two
frozen-feature readouts use their own settings. The five-seed protocol applies
to Table 1, not every architecture in the settings file.

## Data and run counts

- County experiment: Iowa, Illinois, Indiana, Minnesota and Nebraska,
  2019-2023. Of 1,327 county-crop-year trajectories, 129 lacked sufficient
  LAI coverage. The 1,198 retained records cover 794 corn and 404 soybean
  trajectories. Each has 365 days, seven forcing channels, 11 static features,
  partial Sentinel-2 LAI and a USDA NASS yield target.
- Hold counties together across years and crops. Split seed 42 produced
  813 training, 145 validation and 240 evaluation trajectories (71 evaluation
  counties). Select checkpoints on validation loss. These evaluation counties
  had appeared in development validation; the comparison measures spatial
  separation in the final fits, not prospective validation. The scope of
  static-feature imputation could not be verified.
- Table 1: five fits per method, with seeds 42, 2027, 3407, 8811 and 12345.
  Pass the same training seed to NumPy and PyTorch before initialization
  (`numpy.random.seed`, `torch.manual_seed`; the benchmark also calls
  `torch.cuda.manual_seed_all` on CUDA). Keep the split seed fixed.
  Each run used one GPU; five seeds could run concurrently. TF32 was allowed
  in training; the environment snapshot records its value before setup.
  Seed control does not imply bitwise equality across GPU environments.
- Fit the rollout for up to 250 epochs. Emphasize LAI for 20 epochs, then
  increase endpoint and interaction terms over 30 epochs. Freeze the selected
  rollout before training the readout for 100 epochs. The numerical audit uses
  projected three-day Euler steps with a shorter final step and linear
  interpolation to daily output. The generic configured step size is not
  the audited interval.
- Table 2 separates development ablations from five-seed readout diagnostics.
  The fixed-rollout feature comparison uses five readout seeds on one rollout.
  The perturbation table averages over five seeds. The broader architecture
  sweep was single-seed. Leave-one-state-out evaluation used one run at seed
  42 per held-out state and method. The temporal comparison uses five seeds:
  train on 2019-2021, select on 2022 and evaluate 217 trajectories in 2023.
  Field observations are not independent training runs.

## Paired resampling with your own predictions

Install NumPy (tested with 1.26.4), then run:

```sh
python bootstrap.py predictions.csv --reference KG-DASR --families 6
```

This optional command needs a **different input** from the aggregate CSVs.
Supply one row per model, seed and trajectory, with this header:

```text
model,seed,sample_id,county,crop,target_bu_ac,pred_bu_ac
```

Use a unique trajectory ID, a state-qualified county ID and consistent crop
names. Include test rows only. If an optional partition column is present,
only test and frozen_test are used. Targets, crops and counties must agree
exactly across runs. Supply all five seeds for every model. Use the original
string ordering of IDs and counties for identical random draws.

The program prints pooled comparisons. To match Table 1's adjusted family,
supply the reference, the eight comparators and the structured estimate
without readout. The pooled, corn and soybean contrasts give 27 comparisons.
The original six families contained 27, 18, 6, 3, 12 and 3 contrasts. The
Bonferroni factor uses the number of families; no other family's predictions
enter the maximum for this family. Changing the model or crop set changes
the bands. For a single independent family use `--families 1`.
See [metric definitions](METRICS.md) for the two estimands.

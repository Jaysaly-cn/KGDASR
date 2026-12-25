# KG-DASR

Evaluation scripts, aggregate results and a CPU demo for crop yield estimation.
Run the commands below from the repository root with Python 3.9 or later.

## Summarize results

```sh
python report.py
```

This reads the CSV files in `data/` using only the Python standard library.

## Run the demo and tests

```sh
python -m pip install .
python -m kgdasr.demo --csv traces.csv
python -m unittest discover -s tests -v
```

The demo uses synthetic inputs and untrained parameters. Choose a new filename
for each export. Training data and model checkpoints are not included.

## Compare predictions

Install NumPy and supply a CSV with matching samples and seeds for each model.
Use the columns `model,seed,sample_id,county,crop,target_bu_ac,pred_bu_ac`.

```sh
python bootstrap.py predictions.csv --reference KG-DASR --families 1
```

The [MIT license](LICENSE) applies only to the Python source files.

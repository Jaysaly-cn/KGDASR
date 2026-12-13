# KG-DASR reference model

![From daily weather through three stages of plant growth to a structured yield estimate and a correction](assets/season.svg)

The public modules run independently of the original project. To inspect a
single season, start with the structured endpoint and then add the readout:

```python
from kgdasr.demo import synthetic_inputs, example_models, example_readout
from kgdasr.windows import WINDOW_NAMES, FACTOR_NAMES

weather, static = synthetic_inputs()
rollout, head = example_models(seed=42, stride=3, readout="transformer")
out = rollout(weather, static)
print(out["states"][0, -1])  # final LAI, biomass, mineral nitrogen, soil water
water = FACTOR_NAMES.index("water")
for name, row in zip(WINDOW_NAMES, out["windows"]["contributions"][0]):
    print(name, row[water].item())
correction = example_readout(head, out)
print(out["endpoint"].detach() + correction)
```

Rows 0 and 1 are the baseline seasons for corn and soybean, respectively.
Rows 2 and 3 repeat those inputs with less rain. Compare rows 0 and 2, or
1 and 3. These outputs are not agronomic forecasts or causal estimates.

## What is implemented

1. [State update](kgdasr/rollout.py). Weather and current states determine
   temperature, water, nitrogen and vapor pressure responses and development
   progress. The combined stress multiplier limits photosynthesis. A projected
   Euler step updates four states. The default uses forcing at the left endpoint
   of each three-day step and linearly interpolates daily states. The last step
   shortens as needed. Set `RolloutConfig(stride=1)` to update every day.
2. [Coupling](kgdasr/coupling.py). A 6-16-3 network combines temperature,
   water and nitrogen responses with normalized LAI, nitrogen and soil water.
   Its relative water and nitrogen adjustments are bounded by 15% and the
   joint adjustment by 10%. Four static gates modulate water, nitrogen,
   vapor pressure deficit and heat. The optional year input is unused here.
3. [Phase integration](kgdasr/windows.py). Four overlapping thermal windows
   pool daily exposures to water deficit, vapor pressure deficit, heat, cold,
   low radiation and nitrogen deficit. Crop-specific sensitivities weight
   these exposures. Integration uses the daily **raw** responses evaluated on
   the rolled-out states; the **coupled** responses drive the solver. Window
   contributions are stress scores, not additive changes in yield.
4. [Endpoint](kgdasr/rollout.py). Final biomass, harvest index, maturity,
   heat and window factors determine the structured estimate. Conversion uses
   56 lb/bu for corn and 60 lb/bu for soybean.
5. [Readout](kgdasr/readout.py). A two-layer Transformer (four heads) or LSTM
   of width 96 pools the sequence globally and by thermal stage. These four
   hard bins differ from the soft stress windows. Empty bins use the global
   mean. The Transformer supports at most 400 days. A crop-specific head
   predicts a standardized residual. [The example](kgdasr/demo.py) detaches
   both inputs and uses fixed feature scales and a 10 bu/ac residual scale.

## Inputs and outputs

Use finite float32 tensors on the same device as the model, with aligned,
unpadded days. The default initial state is (0.05, 0.05, 120, 0.30).

| Tensor | Shape | Channel order / meaning |
| --- | --- | --- |
| `weather` | B x T x 7 | Rain and reference evapotranspiration (mm/day), PAR (MJ/m2/day), mean temperature (C), VPD (kPa), daily and cumulative growing degree days |
| `static` | B x 11 | All channels enter static gates. Zero-based columns 3, 7, 8 and 10 supply bulk density (g/cm3), total soil nitrogen (g/kg), pH and crop code (1 or 5). Other fields are zero in the example. |
| `states` | B x T x 4 | LAI, biomass (t/ha), mineral nitrogen (kg/ha), volumetric soil water |
| `raw`, `coupled` | B x T x 5 | Temperature, water, nitrogen, VPD, development |
| `windows.gates` | B x T x 4 | Establishment, vegetative, reproductive, grain fill |
| `windows.contributions` | B x 4 x 6 | Phase by stress score, in the order of `FACTOR_NAMES` |
| `sequence` | B x T x 16 | Weather, states, raw responses |
| `context` | B x 28 | Static inputs, structured yield, peak LAI, final states, mean raw responses, final thermal time, window factor, four stress scores |
| `endpoint` | B | Structured yield (bu/ac), before the readout |

## Parameters and scope

- `Rollout()` starts with neutral coupling and static gates. The window
  sensitivities are initialization priors. `example_models()` seeds the CPU
  generator and initializes the final gate and coupling weights with small
  random values (standard deviation 0.04) to make their effects visible.
  No fitted tensors are loaded. Exact values can vary by PyTorch version.
- [RolloutConfig](kgdasr/rollout.py) controls the integration stride, thermal
  thresholds, gate range, radiation efficiency, harvest index and yield scale.
  These editable example settings are distinct from the archived
  [experiment settings](hyperparameters.json).
- The coupling and readout architectures follow the research implementation.
  The public rollout uses fixed soil and response constants, shared thermal
  thresholds and a simplified endpoint in place of fitted local calibration.
  It omits data preparation, training, fitted normalizers and checkpoints.
  Use [report.py](report.py) for the archived five-seed statistics.


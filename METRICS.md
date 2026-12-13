# Metrics and uncertainty

## Endpoint accuracy

For one seed, let `e = prediction - target` across the same test trajectories.

| Metric | Definition | Why report it? |
| --- | --- | --- |
| RMSE | sqrt(mean(e^2)) | Gives larger misses more weight in the original yield units. |
| MAE | mean(abs(e)) | Shows typical absolute error without squaring. |
| R2 | 1 - sum(e^2) / sum((target - mean(target))^2) | Compares squared error against predicting the test mean. Undefined for constant targets. |

Yield errors are in bushels per acre. The pooled RMSE for one run is
`sqrt((155 * RMSE_corn^2 + 85 * RMSE_soybean^2) / 240)`, not the arithmetic
mean of crop RMSEs. Crop scales differ, so compare models within a crop.
Report the mean and sample SD (denominator 5 - 1) of each metric over five
training seeds. This SD is not a confidence interval. A positive RMSE
difference means the comparator has higher error than KG-DASR. Subtract
unrounded seed means before rounding.

## Readout diagnostics

Write the structured prediction as P, correction as R and target as Y.
For each seed, compute the following over the 240 test records, then
summarize the five results as percentages (mean and sample SD).

- Relative correction: `mean(abs(R)) / max(mean(abs(P)), 1e-6)`. This ratio
  of means measures correction scale, not a fraction of explained variance.
- Smaller than rollout: fraction satisfying `abs(R) < abs(P)`.
- Absolute error reduced: fraction satisfying `abs(P + R - Y) < abs(P - Y)`.

The perturbation audit in Table 3 uses `200 * (H - L) / (abs(H) + abs(L))`
for high and low predictions with a nonzero denominator. It measures
directional sensitivity, not a causal effect. These records are not included
in the aggregate CSV files.

## Intervals for paired differences

**Unadjusted (Table 1).** With NumPy default_rng(42), first draw 10,000
sets of five seed indices and then 10,000 sets of 240 trajectory indices,
both with replacement. Share both sets across methods. Within a replicate
compute each RMSE over the entire resampled seed-by-trajectory array.
Take the 2.5th and 97.5th percentiles of the paired differences. This pooled
statistic differs slightly from the table's mean of per-seed RMSEs.

**County-clustered, adjusted (Table 1).** Use PCG64(20261026), drawing
multinomial seed counts then county counts in blocks of 500 for 50,000
replicates. Each sampled county contributes all its years and crops,
including multiplicities. Compute RMSE for each seed separately and average
the paired differences using the sampled seed counts. Keep the same draws
for all contrasts, including crop-specific contrasts.

For contrast j, let d_j be the original mean difference, b_j its bootstrap
value and s_j the sample SD of its bootstrap distribution. Within each
replicate compute `max_j abs((b_j - d_j) / s_j)` over the entire family.
Let q be its empirical `1 - 0.05/6` quantile with linear interpolation.
The band is `d_j +/- q * s_j`. This is a post-hoc, approximate simultaneous
interval with Bonferroni adjustment across six families. It is not a
p-value. A band spanning zero does not establish equivalence. With only
five training seeds, the estimated training variability remains uncertain.

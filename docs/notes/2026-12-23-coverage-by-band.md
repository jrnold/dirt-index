# Interval coverage by score band (JRN-692)

**Most of the undercoverage at the extremes comes from choosing the band by the outcome. What is
real is that noise differs by model:** 90% intervals cover too little for weak models and too much
for strong ones.

The 0.2 holdout showed 90% intervals covering 78% of scores below 0 and 62% of scores of 97 and
above. This repeats the check on all 6,975 cells of the 0.4 fit, with each cell's leave-one-out
predictive distribution (PSIS-LOO; the largest Pareto k is 0.51, so no cell needs an exact refit).

## By observed score

A band chosen by the observed score fills up with cells that landed far from their prediction, so
it undercovers at the extremes even when the model is right. "Expected" is what the same banding
gives when every cell is replaced by a draw from its own predictive distribution.

<!-- generated:coverage_bands/observed_band -->
| Observed Brier skill | Cells | Covered | Missed above | Missed below | Models missed | Expected | Expected, 90% range |
|---|---|---|---|---|---|---|---|
| below 0 | 989 | 78.4 | 0.5 | 21.1 | 87 | 83.0 | 80.7 to 85.1 |
| 0 to 50 | 2653 | 93.1 | 1.8 | 5.1 | 92 | 92.1 | 91.3 to 93.1 |
| 50 to 90 | 2777 | 95.4 | 3.3 | 1.3 | 83 | 92.8 | 91.9 to 93.6 |
| 90 to 97 | 389 | 95.4 | 3.9 | 0.8 | 17 | 83.6 | 80.8 to 86.6 |
| 97 and above | 167 | 68.9 | 31.1 | 0.0 | 38 | 69.6 | 65.0 to 75.1 |
<!-- /generated -->

At 97 and above, a correct model would cover about as little as we see. Below 0, a correct model
would cover 83%, so about 7 of the 12 points of shortfall come from the banding, and about 5 are real.

## By predicted score

Banding by the prediction selects nothing on the outcome, so a correct model covers 90% everywhere.

<!-- generated:coverage_bands/predicted_band -->
| Predicted Brier skill | Cells | Covered | Missed above | Missed below | Models missed | Expected | Expected, 90% range |
|---|---|---|---|---|---|---|---|
| below 0 | 738 | 89.8 | 4.9 | 5.3 | 36 | 90.0 | 87.9 to 91.9 |
| 0 to 50 | 2994 | 88.9 | 3.5 | 7.5 | 121 | 90.1 | 89.1 to 91.0 |
| 50 to 90 | 2832 | 94.4 | 1.8 | 3.8 | 89 | 90.0 | 89.1 to 90.9 |
| 90 to 97 | 345 | 94.8 | 3.2 | 2.0 | 17 | 90.3 | 88.1 to 92.8 |
| 97 and above | 66 | 83.3 | 15.2 | 1.5 | 11 | 90.0 | 84.8 to 95.5 |
<!-- /generated -->

Cells predicted below 0 are covered as they should be, and those predicted from 0 to 50 are within
about a point. From 50 to 97 the intervals are too wide. Predictions of 97 and above are slightly
short, with nearly all misses above the interval, but that is 11 cells of 66.

## By capability

<!-- generated:coverage_bands/third -->
| Third of models by capability | Cells | Covered | Missed above | Missed below | Models missed | Expected | Expected, 90% range |
|---|---|---|---|---|---|---|---|
| bottom | 2301 | 85.9 | 4.3 | 9.7 | 61 | 90.0 | 89.0 to 91.1 |
| middle | 2318 | 92.8 | 2.3 | 5.0 | 54 | 90.1 | 89.0 to 91.1 |
| top | 2356 | 95.6 | 2.5 | 1.8 | 43 | 90.1 | 89.2 to 90.9 |
<!-- /generated -->

This is the clear failure. One noise term per benchmark is a compromise between erratic weak models
and steady strong ones. By benchmark, only Home appliance simulator falls below its expected range:
it covers 80%, with most misses above the interval, on near-perfect scores.

## What follows

- **JRN-693 (noise multiplier per model): worth doing.** It targets the difference by capability,
  and should be judged on that table, not on the below-0 band. Strong models' intervals would
  narrow and weak models' would widen.
- **JRN-694 (noise near a perfect score): low priority.** The gap at 97 and above is what banding
  by outcome produces. What is left is mostly one benchmark, and the far tail: at the 99% level, 81%
  covered against 92% expected.
- **JRN-695 (the post):** report coverage by predicted band and by capability. If the observed bands
  are shown, show the expected coverage with them.

Both model changes mean a refit, which the frozen 0.4 curves rule out for now.

The expected ranges treat cells as independent. Misses cluster in models, so the ranges are
somewhat too narrow; the bottom third's misses are spread over all 61 of its models.

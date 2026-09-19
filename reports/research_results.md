# Research results

## Objective

Estimate interpretable physical coefficients for air mass, precipitable water, and aerosol optical depth, then learn only the residual component with an MLP. The test rollout does not use observed test-period APE residuals.

## Independent test result

The evaluated historical target averages duplicate APE records at the same timestamp. On its held-out chronological test period:

| Model | R² | RMSE | MAE | Mean bias (prediction − truth) |
|---|---:|---:|---:|---:|
| Fixed β | 0.6334 | 24.906 meV | 16.511 meV | −7.015 meV |
| Seasonally pooled β | 0.6719 | 23.561 meV | 15.178 meV | −4.957 meV |
| **Fixed β + recursive residual MLP + calibration** | **0.7037** | **22.392 meV** | 14.689 meV | **−0.520 meV** |
| Seasonally pooled β + recursive residual MLP + calibration | 0.7030 | 22.416 meV | **14.670 meV** | −0.656 meV |

The residual learner improved both fixed and seasonally pooled physical branches. Once the residual MLP was added, the performance difference between the two β parameterizations became small, suggesting that the nonlinear residual path absorbed part of the seasonal structure.

## Interpretation boundary

These numbers use a historical, duplicate-time-averaged target. They are not directly comparable with the later HSR-only and HSR/TSR experiments, which preserve surfaces separately and use different evaluation cohorts. A higher cross-study R² must not be presented as a model-only improvement.

For the current non-averaged targets and multi-surface analyses, see the related repositories linked from the main README.


# Weak Regime Error Analysis

- Model: `hybrid065_h1_convgru`
- Baseline: legacy `gfs_adapter`
- Weak regime: source dates `2025-09-01..2025-10-31`
- Rows: `427` date/horizon samples

Important: this period belongs to the train/validation part of the current chronological split, so the results are diagnostic. It is used to understand the weak physical regime and design the next model, not as the final holdout quality claim.

Negative dMAE/dRMSE and positive dIoU15 are better.

## Month Summary

| Month | Rows | dMAE | dRMSE | dIoU15 | Candidate Bias | Adapter Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-09 | 210 | 0.0069 | -0.0084 | 0.0335 | 0.0025 | -0.0099 |
| 2025-10 | 217 | 0.0076 | -0.0652 | 0.1605 | -0.0093 | -0.0708 |

## Horizon Summary

| Horizon | Rows | dMAE | dRMSE | dIoU15 | MAE Wins | RMSE Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0000 | 61 | 0.0166 | 0.0481 | 0.1075 | 23 | 23 |
| 2.0000 | 61 | 0.0040 | -0.0364 | 0.1129 | 13 | 20 |
| 3.0000 | 61 | 0.0033 | -0.0476 | 0.0928 | 21 | 28 |
| 4.0000 | 61 | 0.0085 | -0.0157 | 0.0766 | 24 | 29 |
| 5.0000 | 61 | 0.0085 | -0.0391 | 0.0859 | 25 | 30 |
| 6.0000 | 61 | 0.0047 | -0.0864 | 0.0987 | 21 | 29 |
| 7.0000 | 61 | 0.0054 | -0.0837 | 0.0962 | 19 | 24 |

## Spatial Zone Summary

| Zone | Rows | Mean Cells | dMAE | dRMSE | Cand Bias | Adapter Bias | Cand Ice Rate | Adapter Ice Rate | Target Ice Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| consolidated_ice_target_ge80 | 427 | 0.2178 | -22.2577 | -22.1481 | -49.8756 | -72.1334 | 0.8000 | 0.2800 | 1.0000 |
| ice_edge_target_15_80 | 427 | 13.9297 | -4.5354 | -4.2375 | -20.4177 | -25.7245 | 0.2079 | 0.0475 | 1.0000 |
| open_water_target_lt15 | 427 | 12646.2131 | 0.0210 | 0.1298 | 0.0234 | 0.0011 | 0.0004 | 0.0001 | 0.0000 |

## Worst Source Dates By MAE Delta

| Source Date | dMAE | dRMSE | dIoU15 | Cand Bias | Adapter Bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025-09-19 | 0.1136 | 0.3249 | 0.0520 | 0.1033 | -0.0290 |
| 2025-10-28 | 0.1018 | -0.0348 | 0.3008 | 0.0303 | -0.2703 |
| 2025-10-27 | 0.0708 | -0.2208 | 0.3717 | 0.0056 | -0.2671 |
| 2025-09-22 | 0.0521 | 0.1983 | 0.0000 | 0.0778 | 0.0256 |
| 2025-10-24 | 0.0508 | 0.1056 | 0.0000 | -0.0056 | -0.0555 |
| 2025-10-29 | 0.0368 | -0.3438 | 0.3374 | -0.0501 | -0.3329 |
| 2025-10-25 | 0.0298 | -0.2758 | 0.1795 | -0.0584 | -0.1797 |
| 2025-09-21 | 0.0201 | 0.0100 | 0.0383 | 0.0391 | 0.0079 |
| 2025-10-26 | 0.0097 | -0.3400 | 0.4275 | -0.0526 | -0.2571 |
| 2025-09-20 | 0.0096 | -0.0670 | 0.0918 | 0.0232 | -0.0071 |

## Interpretation

- The weak-regime analysis separates two questions: temporal degradation by date/horizon and spatial degradation by SIC regime.
- September is mostly open water in this region, so very small absolute errors can dominate MAE comparisons while IoU15 may be undefined for some rows.
- The spatial-zone table should be used to decide whether the next model should target false ice in open water, missed ice in the edge zone, or bias in consolidated ice.
- The next model improvement should be evaluated against this diagnostic period and then rechecked on the strict March-April holdout to avoid overfitting the weak regime.

## Artifacts

```text
data/reports/weak_regime_error_analysis/weak_regime_rows.csv
data/reports/weak_regime_error_analysis/weak_regime_group_summary.csv
data/reports/weak_regime_error_analysis/weak_regime_worst_dates.csv
data/reports/weak_regime_error_analysis/weak_regime_worst_rows.csv
data/reports/weak_regime_error_analysis/weak_regime_zone_metrics.csv
data/reports/weak_regime_error_analysis/weak_regime_zone_summary.csv
```

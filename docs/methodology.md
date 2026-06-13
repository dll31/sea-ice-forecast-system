# Methodology

## Problem Formulation

The forecasting problem is formulated as supervised spatial prediction of sea
ice concentration. For each source date, the model receives a three-day SIC
history and atmospheric forecast fields from GFS. The output is a sequence of
SIC fields for horizons +1..+7 days.

Each field is defined on a fixed spatial grid for the Barents-Kara region. SIC
is treated both as a continuous variable in the range 0..100 and as an ice mask
with a 15% threshold for ice-edge oriented verification.

## Predictors

The input tensor contains 24 channels:

- three SIC history fields;
- U10, V10, and T2M GFS fields for seven forecast horizons.

The GFS fields are normalized as follows:

```text
U10 -> U10 / 20
V10 -> V10 / 20
T2M -> (T2M - 273.15) / 30
```

## Baselines

The model is compared against four baselines:

- Persistence Baseline: uses the current SIC field as the forecast.
- Climatological Baseline: uses the historical seasonal mean for the target date.
- Anomaly Persistence Baseline: preserves the current anomaly relative to the seasonal state.
- GFS Adapter Model: uses the current SIC and GFS atmospheric predictors.

## Model Family

The experiments include spatial convolutional models, U-Net style models,
edge-aware variants, recurrent convolutional models, and ensembles. The final
choice is based on strict chronological testing, ablation, and bootstrap
confidence intervals.

## Verification

Quality is measured using continuous SIC metrics and ice-mask metrics:

- MAE and RMSE for SIC;
- IoU15 and Dice for the 15% ice mask;
- win counts by date/horizon pair;
- bootstrap confidence intervals;
- weak-regime analysis for open water, ice edge, and consolidated ice zones.

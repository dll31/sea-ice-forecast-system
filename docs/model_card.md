# Model Card

## Forecast Task

The system forecasts sea ice concentration (SIC) for the Barents-Kara shelf
region on horizons +1..+7 days. The target variable is OSI SAF SIC in percent
within the range 0..100. Input predictors include a three-day SIC history and
GFS U10, V10, and T2M forecast fields.

## Selected Model

The selected model is a horizon-dependent ensemble. The nearest horizon uses a
ConvGRU Model. Horizons +2..+7 use a Weighted Hybrid Model:

```text
Weighted Hybrid Model =
  0.65 * Spatial Ensemble
  + 0.35 * Edge-Aware Ensemble
```

The Spatial Ensemble combines the Dilated CNN Model and the U-Net Model. The
Edge-Aware Ensemble combines the Edge-Aware Dilated CNN Model and the
Edge-Aware U-Net Model.

## Strict Test Protocol

- Test interval: 2026-03-16..2026-04-18.
- Evaluation rows: 238 date/horizon samples.
- Metrics: MAE, RMSE, IoU15, Dice, and win counts.
- Confidence intervals: bootstrap with 2000 resamples.
- Main comparison baseline: GFS Adapter Model.

## Main Result

Against the GFS Adapter Model on the strict chronological test interval:

```text
Delta MAE  = -0.2038
Delta RMSE = -0.3507
Delta IoU15 = +0.0129
MAE wins  = 145/238
RMSE wins = 139/238
IoU wins  = 176/238
```

Negative MAE/RMSE deltas and positive IoU15 deltas indicate improvement of the
selected model over the baseline.

## Bootstrap Confidence Intervals

Against the GFS Adapter Model:

```text
Delta MAE  = -0.2075, 95% CI [-0.4034, -0.0246]
Delta RMSE = -0.3488, 95% CI [-0.6950, -0.0091]
Delta IoU15 = +0.0130, 95% CI [+0.0083, +0.0175]
```

## Limitations

- The September-October ice-minimum regime remains the weakest regime.
- False ice over open water requires additional calibration and future
  independent validation.
- Operational use depends on the availability and timeliness of OSI SAF and GFS
  data.
- The current model is deterministic; probabilistic uncertainty estimation is a
  direction for further development.

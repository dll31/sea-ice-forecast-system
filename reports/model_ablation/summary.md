# Model Ablation Study

- Scope: strict full-test interval `2026-03-16..2026-04-18`.
- Rows: `238` date/horizon samples.
- Negative dMAE/dRMSE and positive dIoU15 are better.

## Models vs Adapter

| Model | dMAE | dRMSE | dIoU15 | MAE wins | RMSE wins | IoU wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dilated_single | 0.0095 | 0.4702 | 0.0037 | 114/238 | 91/238 | 129/238 |
| unet_front_loaded | 0.2166 | 0.6967 | 0.0102 | 85/238 | 73/238 | 143/238 |
| current_mean_ensemble | -0.1769 | -0.1192 | 0.0125 | 138/238 | 124/238 | 170/238 |
| edge_mean_ensemble | -0.0042 | -0.1962 | 0.0073 | 110/238 | 124/238 | 142/238 |
| hybrid_current065_edge035 | -0.2000 | -0.3368 | 0.0125 | 140/238 | 132/238 | 171/238 |
| horizon_conv_gru | 0.1114 | 0.3381 | -0.0024 | 118/238 | 116/238 | 127/238 |
| horizon_conv_lstm | 0.2375 | 0.7272 | -0.0001 | 102/238 | 87/238 | 120/238 |
| hybrid065_h1_convgru | -0.2038 | -0.3507 | 0.0129 | 145/238 | 139/238 | 176/238 |
| hybrid065_h1_convlstm | -0.1899 | -0.3288 | 0.0127 | 140/238 | 135/238 | 173/238 |

## Incremental Gains

| Step | dMAE | dRMSE | dIoU15 | MAE wins | RMSE wins | IoU wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adapter -> current mean ensemble | -0.1769 | -0.1192 | 0.0125 | 138/238 | 124/238 | 170/238 |
| current mean -> 0.65/0.35 edge hybrid | -0.0231 | -0.2175 | 0.0000 | 139/238 | 194/238 | 120/238 |
| 0.65/0.35 hybrid -> +1 ConvGRU selector | -0.0038 | -0.0139 | 0.0004 | 18/238 | 21/238 | 26/238 |
| 0.65/0.35 hybrid -> +1 ConvLSTM selector | 0.0101 | 0.0080 | 0.0002 | 13/238 | 16/238 | 23/238 |
| pure ConvGRU -> selected hybrid | -0.3152 | -0.6888 | 0.0153 | 120/238 | 126/238 | 141/238 |
| pure ConvLSTM -> selected hybrid | -0.4274 | -1.0559 | 0.0128 | 125/238 | 135/238 | 139/238 |

## Bootstrap CI For Incremental Steps

| Step | Metric | Mean delta | 95% CI low | 95% CI high |
| --- | --- | ---: | ---: | ---: |
| adapter -> current mean ensemble | mae | -0.1765 | -0.3698 | 0.0205 |
| adapter -> current mean ensemble | rmse | -0.1175 | -0.4605 | 0.2535 |
| adapter -> current mean ensemble | iou15 | 0.0125 | 0.0076 | 0.0171 |
| current mean -> 0.65/0.35 edge hybrid | mae | -0.0239 | -0.0668 | 0.0124 |
| current mean -> 0.65/0.35 edge hybrid | rmse | -0.2183 | -0.3083 | -0.1362 |
| current mean -> 0.65/0.35 edge hybrid | iou15 | 0.0000 | -0.0006 | 0.0006 |
| 0.65/0.35 hybrid -> +1 ConvGRU selector | mae | -0.0037 | -0.0177 | 0.0097 |
| 0.65/0.35 hybrid -> +1 ConvGRU selector | rmse | -0.0139 | -0.0415 | 0.0135 |
| 0.65/0.35 hybrid -> +1 ConvGRU selector | iou15 | 0.0004 | 0.0003 | 0.0006 |
| 0.65/0.35 hybrid -> +1 ConvLSTM selector | mae | 0.0101 | -0.0066 | 0.0269 |
| 0.65/0.35 hybrid -> +1 ConvLSTM selector | rmse | 0.0080 | -0.0262 | 0.0400 |
| 0.65/0.35 hybrid -> +1 ConvLSTM selector | iou15 | 0.0002 | -0.0000 | 0.0004 |
| pure ConvGRU -> selected hybrid | mae | -0.3155 | -0.5875 | -0.0563 |
| pure ConvGRU -> selected hybrid | rmse | -0.6920 | -1.1951 | -0.1741 |
| pure ConvGRU -> selected hybrid | iou15 | 0.0153 | 0.0092 | 0.0215 |
| pure ConvLSTM -> selected hybrid | mae | -0.4300 | -0.7178 | -0.1147 |
| pure ConvLSTM -> selected hybrid | rmse | -1.0570 | -1.6219 | -0.4841 |
| pure ConvLSTM -> selected hybrid | iou15 | 0.0128 | 0.0074 | 0.0180 |

## Interpretation

- The final selector is the strongest tested full-test candidate.
- The `0.65/0.35` edge hybrid improves average MAE/RMSE over the current mean ensemble, but the bootstrap CI shows this step is modest and should be interpreted as ensemble calibration rather than a large standalone breakthrough.
- The +1 ConvGRU selector improves the previous best hybrid on average and win counts; its bootstrap CI is narrow because it changes only one horizon, so the effect is practically useful but small in aggregate.
- Pure ConvGRU and ConvLSTM are not competitive as all-horizon models, which supports the horizon-specific hybrid design.

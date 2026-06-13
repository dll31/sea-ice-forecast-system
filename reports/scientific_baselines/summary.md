# Scientific Baselines

- Climatology window: `+/-7 days`
- Source dates: `230`
- Rows: `1610`

Negative dMAE/dRMSE means the candidate is better than the baseline. Positive dIoU15 means the candidate is better.

## Baselines

- `persistence`: SIC at source date.
- `climatology`: mean SIC for valid day-of-year in a +/- day window, excluding the target year when possible.
- `anomaly_climatology`: valid-date climatology plus source-date anomaly.
- `adapter`: legacy ERA5-trained GFS adapter from the robustness report.

## By split

| Group | Model | Rows | dMAE vs candidate | dRMSE vs candidate | dIoU15 vs candidate | Candidate MAE wins | Candidate RMSE wins | Candidate IoU wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | persistence | 238 | -0.2624 | -1.6529 | 0.0174 | 133/238 | 176/238 | 184/238 |
| test | climatology | 238 | -9.3915 | -15.5083 | 0.1579 | 238/238 | 238/238 | 238/238 |
| test | anomaly_climatology | 238 | -0.8468 | -1.8159 | 0.0220 | 177/238 | 191/238 | 200/238 |
| test | adapter | 238 | -0.2038 | -0.3507 | 0.0129 | 145/238 | 139/238 | 176/238 |
| train | persistence | 1127 | -0.8546 | -2.5596 | 0.1044 | 894/1127 | 933/1127 | 736/875 |
| train | climatology | 1127 | -5.4269 | -9.8724 | 0.2514 | 1120/1127 | 1119/1127 | 756/876 |
| train | anomaly_climatology | 1127 | -1.5090 | -2.9779 | 0.1263 | 1092/1127 | 1086/1127 | 742/875 |
| train | adapter | 1127 | -0.7532 | -1.6571 | 0.0891 | 827/1127 | 860/1127 | 720/873 |
| val | persistence | 245 | -0.6072 | -2.4157 | 0.0109 | 189/245 | 224/245 | 193/245 |
| val | climatology | 245 | -6.2860 | -9.6892 | 0.0701 | 240/245 | 225/245 | 215/245 |
| val | anomaly_climatology | 245 | -0.8555 | -2.4296 | 0.0122 | 217/245 | 224/245 | 188/245 |
| val | adapter | 245 | -0.4536 | -0.9736 | 0.0040 | 190/245 | 172/245 | 154/245 |

## By season

| Group | Model | Rows | dMAE vs candidate | dRMSE vs candidate | dIoU15 vs candidate | Candidate MAE wins | Candidate RMSE wins | Candidate IoU wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| freeze_up | persistence | 427 | -0.2193 | -1.1614 | 0.1741 | 277/427 | 294/427 | 239/295 |
| freeze_up | climatology | 427 | -5.7786 | -11.3329 | 0.4343 | 427/427 | 427/427 | 249/295 |
| freeze_up | anomaly_climatology | 427 | -1.2925 | -2.2215 | 0.2271 | 426/427 | 415/427 | 244/295 |
| freeze_up | adapter | 427 | -0.2774 | -0.8978 | 0.1614 | 249/427 | 255/427 | 236/294 |
| minimum | persistence | 210 | -0.0002 | -0.1265 | 0.0103 | 130/210 | 150/210 | 13/90 |
| minimum | climatology | 210 | -0.0856 | -0.8439 | 0.0506 | 203/210 | 202/210 | 17/91 |
| minimum | anomaly_climatology | 210 | -0.0099 | -0.1799 | 0.0103 | 178/210 | 182/210 | 13/90 |
| minimum | adapter | 210 | 0.0069 | -0.0084 | 0.0335 | 98/210 | 126/210 | 16/89 |
| winter_growth | persistence | 973 | -1.1106 | -3.4403 | 0.0472 | 809/973 | 889/973 | 861/973 |
| winter_growth | climatology | 973 | -7.6114 | -12.5125 | 0.1462 | 968/973 | 953/973 | 943/973 |
| winter_growth | anomaly_climatology | 973 | -1.6010 | -3.4915 | 0.0522 | 882/973 | 904/973 | 873/973 |
| winter_growth | adapter | 973 | -0.9163 | -1.8545 | 0.0323 | 815/973 | 790/973 | 798/973 |

## By horizon_days

| Group | Model | Rows | dMAE vs candidate | dRMSE vs candidate | dIoU15 vs candidate | Candidate MAE wins | Candidate RMSE wins | Candidate IoU wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | persistence | 230 | -0.1901 | -0.8690 | 0.0275 | 173/230 | 191/230 | 163/190 |
| 1 | climatology | 230 | -7.4195 | -13.5029 | 0.2479 | 229/230 | 228/230 | 179/191 |
| 1 | anomaly_climatology | 230 | -0.3667 | -0.9306 | 0.0272 | 207/230 | 203/230 | 166/190 |
| 1 | adapter | 230 | -0.0921 | -0.2092 | 0.0247 | 147/230 | 136/230 | 130/189 |
| 2 | persistence | 230 | -0.4931 | -1.8538 | 0.0528 | 167/230 | 191/230 | 165/190 |
| 2 | climatology | 230 | -6.7697 | -12.0508 | 0.2256 | 230/230 | 229/230 | 178/190 |
| 2 | anomaly_climatology | 230 | -0.8238 | -1.9853 | 0.0521 | 209/230 | 214/230 | 166/190 |
| 2 | adapter | 230 | -0.3196 | -0.8673 | 0.0473 | 157/230 | 159/230 | 153/190 |
| 3 | persistence | 230 | -0.7132 | -2.4407 | 0.0729 | 177/230 | 194/230 | 165/192 |
| 3 | climatology | 230 | -6.3862 | -11.2057 | 0.2115 | 230/230 | 230/230 | 176/192 |
| 3 | anomaly_climatology | 230 | -1.1842 | -2.6591 | 0.0770 | 214/230 | 219/230 | 163/192 |
| 3 | adapter | 230 | -0.5625 | -1.3717 | 0.0583 | 171/230 | 174/230 | 158/192 |
| 4 | persistence | 230 | -0.8357 | -2.7231 | 0.0813 | 178/230 | 192/230 | 158/194 |
| 4 | climatology | 230 | -6.0582 | -10.4695 | 0.1986 | 229/230 | 228/230 | 171/194 |
| 4 | anomaly_climatology | 230 | -1.4371 | -3.0366 | 0.1029 | 214/230 | 219/230 | 161/194 |
| 4 | adapter | 230 | -0.7300 | -1.6203 | 0.0653 | 174/230 | 176/230 | 154/193 |
| 5 | persistence | 230 | -0.9270 | -2.9231 | 0.0901 | 185/230 | 195/230 | 155/196 |
| 5 | climatology | 230 | -5.7724 | -9.8477 | 0.1917 | 229/230 | 225/230 | 172/196 |
| 5 | anomaly_climatology | 230 | -1.6496 | -3.3310 | 0.1096 | 215/230 | 217/230 | 158/196 |
| 5 | adapter | 230 | -0.8296 | -1.7472 | 0.0741 | 171/230 | 174/230 | 152/196 |
| 6 | persistence | 230 | -0.9751 | -3.0207 | 0.0952 | 171/230 | 189/230 | 155/198 |
| 6 | climatology | 230 | -5.4708 | -9.1988 | 0.1795 | 226/230 | 224/230 | 167/198 |
| 6 | anomaly_climatology | 230 | -1.8103 | -3.5222 | 0.1218 | 214/230 | 216/230 | 160/198 |
| 6 | adapter | 230 | -0.9234 | -1.8857 | 0.0771 | 172/230 | 178/230 | 153/198 |
| 7 | persistence | 230 | -0.9714 | -2.9949 | 0.0842 | 165/230 | 181/230 | 152/198 |
| 7 | climatology | 230 | -5.1293 | -8.4681 | 0.1643 | 225/230 | 218/230 | 166/198 |
| 7 | anomaly_climatology | 230 | -1.9097 | -3.5942 | 0.1177 | 213/230 | 213/230 | 156/198 |
| 7 | adapter | 230 | -0.9279 | -1.8184 | 0.0736 | 170/230 | 174/230 | 150/198 |

## Bootstrap Confidence Intervals

| Scope | Baseline | Metric | Mean delta | 95% CI low | 95% CI high |
| --- | --- | --- | ---: | ---: | ---: |
| all | persistence | mae | -0.7289 | -0.8476 | -0.6157 |
| all | persistence | rmse | -2.4032 | -2.6971 | -2.1332 |
| all | persistence | iou15 | 0.0723 | 0.0590 | 0.0868 |
| all | climatology | mae | -6.1477 | -6.6870 | -5.6342 |
| all | climatology | rmse | -10.6747 | -11.5092 | -9.7805 |
| all | climatology | iou15 | 0.2022 | 0.1790 | 0.2261 |
| all | anomaly_climatology | mae | -1.3133 | -1.4512 | -1.1811 |
| all | anomaly_climatology | rmse | -2.7222 | -2.9824 | -2.4703 |
| all | anomaly_climatology | iou15 | 0.0872 | 0.0711 | 0.1036 |
| all | adapter | mae | -0.6288 | -0.7207 | -0.5332 |
| all | adapter | rmse | -1.3631 | -1.5530 | -1.1672 |
| all | adapter | iou15 | 0.0604 | 0.0485 | 0.0735 |
| test | persistence | mae | -0.2611 | -0.5059 | -0.0198 |
| test | persistence | rmse | -1.6546 | -2.2104 | -1.1557 |
| test | persistence | iou15 | 0.0174 | 0.0106 | 0.0253 |
| test | climatology | mae | -9.3897 | -10.2574 | -8.6074 |
| test | climatology | rmse | -15.5099 | -16.7991 | -14.2929 |
| test | climatology | iou15 | 0.1578 | 0.1427 | 0.1722 |
| test | anomaly_climatology | mae | -0.8480 | -1.1227 | -0.5694 |
| test | anomaly_climatology | rmse | -1.8101 | -2.3653 | -1.2764 |
| test | anomaly_climatology | iou15 | 0.0220 | 0.0154 | 0.0293 |
| test | adapter | mae | -0.2075 | -0.4034 | -0.0246 |
| test | adapter | rmse | -0.3488 | -0.6950 | -0.0091 |
| test | adapter | iou15 | 0.0130 | 0.0083 | 0.0175 |

# Model card — Delivery-time estimation

## Intended use

Estimate delivery minutes at order time. Do not treat the estimate as a guaranteed delivery promise.

## Training data

Training: 9,568 orders; test: 2,392 orders.

Instructor-provided synthetic data. Fixed stratified split, seed 42.

## Overall evaluation

| Metric | Value |
| --- | --- |
| baseline_rmse | 14.749624 |
| eta_rmse | 4.920069 |
| eta_improvement | 0.666428 |
| eta_mae | 3.536703 |

## City-level evaluation

| City | Orders | Actual cancellations | MAE | RMSE |
| --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 3.477388 | 4.628102 |
| Delhi | 450 | 25 | 3.370219 | 4.740012 |
| Hyderabad | 426 | 29 | 3.420457 | 4.934164 |
| Mumbai | 525 | 29 | 3.557727 | 4.821524 |
| Pune | 473 | 41 | 3.841411 | 5.463996 |

## Limitations and ethical considerations

Synthetic data, missing input values and distribution shift limit transfer to real deliveries. Monitor systematic city-level errors. Do not penalise customers, restaurants or delivery partners using this estimate alone. Validate prospectively before deployment.

# Model card — Cancellation risk

## Intended use

Prioritise customer confirmation or human assistance. Never automatically cancel or restrict an order using this score.

## Training data

Training: 9,568 orders; test: 2,392 orders.

Instructor-provided synthetic data. Fixed stratified split, seed 42.

## Overall evaluation

| Metric | Value |
| --- | --- |
| cancel_prevalence | 0.065635 |
| cancel_average_precision | 0.340059 |
| cancel_threshold | 0.570000 |

## City-level evaluation

| City | Orders | Positives | Selection | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.185328 | 0.575758 | 0.158763 | 0.197917 |
| Delhi | 450 | 25 | 0.164444 | 0.600000 | 0.138824 | 0.202703 |
| Hyderabad | 426 | 29 | 0.176056 | 0.655172 | 0.141058 | 0.253333 |
| Mumbai | 525 | 29 | 0.224762 | 0.689655 | 0.197581 | 0.169492 |
| Pune | 473 | 41 | 0.188161 | 0.609756 | 0.148148 | 0.280899 |

## Limitations and ethical considerations

The score is not a calibrated customer-outcome probability. Group statistics are uncertain because cancellations are rare. Inspect disparate interventions, preserve human review and measure operational costs before using the model for real customers.

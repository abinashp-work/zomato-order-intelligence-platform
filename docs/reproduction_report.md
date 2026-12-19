# Independent reproduction report

Recorded: 2026-12-19T20:40:18.518437+05:30

Baseline commit: `cbcc4090416df27d16529f72cc214203659010c2`

## Execution

The project was executed from an independent checkout using
the documented Python environment and pinned CPU dependencies.

The first support evaluation completed its calculations but
could not persist evidence because the ignored logs directory
was absent. The directory was created and evaluation repeated.

## Reproduced results

| Measurement | Result |
|---|---:|
| Raw dataset checksum matches | 8/8 |
| Training orders | 9568 |
| Test orders | 2392 |
| Partition overlap | 0 |
| ETA MAE | 3.536703 |
| ETA RMSE | 4.920069 |
| ETA RMSE improvement | 66.64% |
| Cancellation average precision | 0.340059 |
| ETA maximum prediction difference | 0.0000000000 |
| Cancellation maximum prediction difference | 0.0000000000 |
| Correct supported answers | 14/16 |
| Incorrect accepted answers | 0 |
| Incorrect supported refusals | 2 |
| Unsupported refusals | 8/8 |
| Valid previous human grades | 8/8 |
| Human mean grade | 4.00/5 |
| Successful HTTP endpoints | 6/6 |

## Artifact comparison

| Artifact | Result |
|---|---|
| `data/orders.csv` | Byte-identical |
| `data/restaurants.csv` | Byte-identical |
| `data/customers.csv` | Byte-identical |
| `data/interactions.csv` | Byte-identical |
| `data/tickets.csv` | Byte-identical |
| `data/anomaly_truth.csv` | Byte-identical |
| `data/help_center.json` | Byte-identical |
| `data/golden_set.json` | Byte-identical |
| `data/train.csv` | Byte-identical |
| `data/test.csv` | Byte-identical |
| `data/train_imputed.csv` | Byte-identical |
| `data/test_imputed.csv` | Byte-identical |
| `models/eta_pipeline.joblib` | Byte-identical |
| `models/cancel_pipeline.joblib` | Byte-identical |
| `models/cancel_threshold.json` | Byte-identical |
| `models/cancel_mlp.pt` | Byte-identical |
| `reports/partA_data_audit.md` | Byte-identical |
| `reports/partB_eta_model.md` | Byte-identical |
| `reports/partB_cancel_risk.md` | Byte-identical |
| `reports/partB_neural_challenger.md` | Byte-identical |
| `reports/partC_customer_intelligence.md` | Byte-identical |
| `reports/partD_support_assistant.md` | Byte-identical |
| `reports/partE_serving_and_responsible_ai.md` | Regenerated; differs |

## Serving acceptance

- Regression tests completed successfully.
- Independent API checks completed successfully.
- All six required endpoints exercised over local HTTP.
- Docker build and HTTP acceptance passed.

## Limitations

Reproduction establishes consistency on the recorded assessment
data rather than independent generalisation or production capacity.
Existing human grades were retained only when the reproduced
answers matched their stored fingerprint.

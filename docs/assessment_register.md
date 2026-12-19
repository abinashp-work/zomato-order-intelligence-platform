# Assessment register

| Task | Requirement | Evidence |
|---|---|---|
| A1-A8 | Cleaning, audit, split, statistics and hypothesis tests | `reports/partA_data_audit.md` |
| B1 | ETA models, baseline, search and error analysis | `reports/partB_eta_model.md` |
| B2 | Cancellation models, cost threshold and SHAP | `reports/partB_cancel_risk.md` |
| B3 | Neural challenger, parameter count and reload checks | `reports/partB_neural_challenger.md` |
| C1-C5 | Segmentation, anomalies and recommendation | `reports/partC_customer_intelligence.md` |
| D1 | Zero-shot and few-shot ticket triage | `reports/partD_support_assistant.md` |
| D2-D3 | Embeddings, ChromaDB and four retrievers | `scripts/partD_build_index.py` |
| D4 | Threshold sweep and grounded answers | `reports/partD_support_assistant.md` |
| D5 | Input and output guardrails | `guardrails/` |
| D6 | Judge evaluation and author grades | `data/partD_human_scores.json` |
| E1 | Six API endpoints and contract verification | `tests/api_checks.py` |
| E2 | Pinned dependencies and container packaging | `Dockerfile` |
| E3-E4 | Release gates, request logging and latency | `reports/partE_serving_and_responsible_ai.md` |
| E5-E6 | Drift, fairness, privacy and model cards | `reports/partE_serving_and_responsible_ai.md` |
| E7 | Repository history and reproduction instructions | `README.md` |
| Replay | Independent reproduction | `docs/reproduction_report.md` |
| Transport | Uvicorn and Docker HTTP verification | `scripts/partE_verify_transport.py` |

This register identifies evidence locations and does not
replace inspection of the individual assessment requirements.

## Known limitations

- Two supported questions are falsely refused.
- Eight author-entered grades average 4.0 out of 5.
- Independent support generalisation is not established.
- Production load capacity is not established.
- The eight-distinct-commit-days requirement is not satisfied.
- Final public visibility and submission inspection remain pending.

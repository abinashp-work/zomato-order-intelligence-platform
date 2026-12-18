# System architecture

## Offline processing

    generate_data.py
           |
    Raw synthetic datasets
           |
    Cleaning and fixed partitions
           |
    Training-only feature transformations
           |
    Fitted ETA and cancellation pipelines
           |
    Saved models and frozen threshold

The neural checkpoint is retained for comparative evaluation.

Customer segmentation, anomaly evaluation and restaurant
recommendation use their corresponding source datasets.
Recommendation-panel user IDs are separate from customer IDs.

## Online processing

    Request validation
           |
    app/main.py
           |
    +------+-----------+----------------+
    |                  |                |
    Predictive models  Recommender      Support assistant
    |                  |                |
    +------+-----------+----------------+
           |
    Response and operational metadata

Predictive requests reuse the fitted preprocessing pipelines.
The cancellation threshold is loaded from its saved artifact.

## Support decision

    Question
       |
    Content policy and injection checks
       |
    Retrieval and original similarity gate
       |
    Query expansion and ranking
       |
    Learned answerability decision
       |
    Grounded response or refusal
       |
    Output sanitisation

The committed policy corpus remains the source of supported answers.
The service does not execute refunds or account changes.

## Operational controls

| Area | Implementation |
| --- | --- |
| Data integrity | Schema, ranges and partition checks |
| Model integrity | Saved artifacts and baseline comparison |
| Output validity | Finite ETA and bounded probabilities |
| Logging | Request ID, route, method, status and latency |
| Privacy | No raw customer identifiers or ticket text in logs |
| Drift | KS test and PSI |
| Fairness | City ETA errors, TPR, FPR and confidence intervals |
| Oversight | Review bands around the cancellation threshold |

The API does not automatically cancel orders. Human review is
required for uncertain and elevated-risk decisions.

All six routes passed ASGI acceptance. Network readiness and
container execution remain separate verification tasks.

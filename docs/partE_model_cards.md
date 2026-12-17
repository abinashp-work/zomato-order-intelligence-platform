# Model cards

## Delivery-time estimation

- Purpose: estimate delivery duration before the order is fulfilled.
- Training data: the fixed synthetic training partition.
- Evaluation: MAE, baseline improvement and errors by city.
- Serving: original fitted preprocessing and regression pipeline.
- Limitation: synthetic data does not establish real-world delivery accuracy.
- Oversight: exceptional predictions and sustained group errors require review.

## Cancellation-risk classification

- Purpose: support review of potentially cancellable orders.
- Training data: the fixed synthetic training partition.
- Evaluation: average precision, business-cost threshold and group error rates.
- Serving: stored classifier pipeline and frozen threshold.
- Limitation: the score is not guaranteed to be a calibrated probability
  for new populations.
- Oversight: borderline and elevated-risk orders require human review.
- Restriction: predictions must not automatically cancel or deny orders.

## Neural-network challenger

- Purpose: compare neural classification against the selected baseline.
- Architecture: the existing saved PyTorch MLP.
- Status: retained for research and comparative evaluation.
- Serving: not used to replace the selected cancellation classifier.

## Restaurant recommender

- Purpose: recommend restaurants from a separate synthetic rating panel.
- Method: existing item-based collaborative filtering implementation.
- Serving: fitted using the available observed ratings.
- Limitation: sparse ratings and cold-start users reduce reliability.
- Oversight: recommendations must not be treated as guaranteed preferences.

## Support assistant

- Purpose: ticket classification and answers supported by policy documents.
- Method: existing retrieval, answerability decision and guardrails.
- Evaluation: reported retrospective golden-question and human review results.
- Limitation: two supported questions were incorrectly refused in the
  published Part D acceptance. The benchmark is not independent evidence
  of generalisation.
- Oversight: unsupported questions and uncertain decisions are escalated
  rather than treated as authorised refunds or account actions.

## Deployment boundaries

The project uses synthetic data. External deployment would require
authentication, rate limiting, transport security, consent and retention
policies, access controls, independent evaluation and incident procedures.

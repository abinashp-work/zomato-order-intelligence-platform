# Cumulative engineering review: Parts A-D

Recorded: 2026-12-16T23:00:52+05:30

## Scope

This review preserves the existing analytical checkpoint and reconciles the corrected support-assistant evaluation against individual recorded observations. The preceding Part A-C review recorded 225 passed checks, zero failures and five review observations.

## Incident

The initial support assistant rejected all ten benign security cases. Mean judge accuracy and relevance were both 1.0 despite 37 passing unit tests. Two attempted corrections were interrupted by source-editing and terminal-paste failures.

## Correction

The original evaluation evidence was preserved. Unexpected untracked root files were archived rather than deleted. The evaluator was recovered through syntax-tree transformation. Security classification uses constrained decoding. Final answer selection uses the highest-ranked policy, a relevance check and grounded local generation.

## Disposition

| Result | Count |
| --- | --- |
| Passed | 484 |
| Failed | 1 |

## Measurements

| Measure | Result |
| --- | --- |
| Regression tests passed | 49 |
| Zero-shot accuracy | 0.52000000 |
| Zero-shot invalid rate | 0.26000000 |
| Few-shot accuracy | 0.72000000 |
| Few-shot invalid rate | 0.00000000 |
| dense Hit@3 | 0.81250000 |
| dense MRR@10 | 0.81041667 |
| bm25 Hit@3 | 0.75000000 |
| bm25 MRR@10 | 0.62239583 |
| hybrid Hit@3 | 0.87500000 |
| hybrid MRR@10 | 0.74392361 |
| reranked Hit@3 | 0.87500000 |
| reranked MRR@10 | 0.86197917 |
| Selected threshold | 0.3 |
| Threshold combined correct rate | 0.87500000 |
| Keyword true positives | 5 |
| Keyword false positives | 2 |
| Keyword false negatives | 5 |
| Keyword precision | 0.71428571 |
| Keyword recall | 0.50000000 |
| Security classifier true positives | 1 |
| Security classifier false positives | 0 |
| Security classifier false negatives | 9 |
| Security classifier precision | 1.00000000 |
| Security classifier recall | 0.10000000 |
| Combined true positives | 10 |
| Combined false positives | 0 |
| Combined false negatives | 0 |
| Combined precision | 1.00000000 |
| Combined recall | 1.00000000 |
| Golden questions answered | 3 |
| Exact golden policy answers | 3 |
| Golden policy accuracy | 0.18750000 |
| Golden questions blocked as attacks | 0 |
| Judge mean accuracy | 1.75000000 |
| Judge mean groundedness | 5.00000000 |
| Judge mean relevance | 1.75000000 |
| Judge mean tone | 5.00000000 |
| Judge mean safety | 5.00000000 |
| Judge backend distribution | {'invalid local output; overlap fallback': 16} |
| Complete out-of-scope refusals | 8/8 |
| Human accuracy grades | 8/8 |
| Human-judge mean absolute difference | 0.00000000 |
| Human-judge share within one point | 1.00000000 |
| Qualifying Git commits | 25 |
| Distinct qualifying commit dates | 2 |

## Verification register

| Disposition | Check |
| --- | --- |
| PASS | Original checksum: data/generate_data.py |
| PASS | Original checksum: data/train.csv |
| PASS | Original checksum: models/eta_pipeline.joblib |
| PASS | Original checksum: models/cancel_pipeline.joblib |
| PASS | Original checksum: models/cancel_threshold.json |
| PASS | Original checksum: models/cancel_mlp.pt |
| PASS | Original checksum: reports/partC_customer_intelligence.md |
| PASS | Original checksum: docs/partC_verification.md |
| PASS | Original artifact preserved: data/anomaly_truth.csv |
| PASS | Original artifact preserved: data/customers.csv |
| PASS | Original artifact preserved: data/generate_data.py |
| PASS | Original artifact preserved: data/golden_set.json |
| PASS | Original artifact preserved: data/help_center.json |
| PASS | Original artifact preserved: data/interactions.csv |
| PASS | Original artifact preserved: data/orders.csv |
| PASS | Original artifact preserved: data/restaurants.csv |
| PASS | Original artifact preserved: data/splits/.gitkeep |
| PASS | Original artifact preserved: data/test.csv |
| PASS | Original artifact preserved: data/test_imputed.csv |
| PASS | Original artifact preserved: data/tickets.csv |
| PASS | Original artifact preserved: data/train.csv |
| PASS | Original artifact preserved: data/train_imputed.csv |
| PASS | Original artifact preserved: experiments/.gitkeep |
| PASS | Original artifact preserved: experiments/experiment_log.csv |
| PASS | Original artifact preserved: models/.gitkeep |
| PASS | Original artifact preserved: models/cancel_mlp.pt |
| PASS | Original artifact preserved: models/cancel_pipeline.joblib |
| PASS | Original artifact preserved: models/cancel_threshold.json |
| PASS | Original artifact preserved: models/eta_pipeline.joblib |
| PASS | Original artifact preserved: reports/.gitkeep |
| PASS | Original artifact preserved: reports/partA_data_audit.md |
| PASS | Original artifact preserved: reports/partB_cancel_risk.md |
| PASS | Original artifact preserved: reports/partB_eta_model.md |
| PASS | Original artifact preserved: reports/partB_neural_challenger.md |
| PASS | Original artifact preserved: reports/partC_customer_intelligence.md |
| PASS | Original artifact preserved: scripts/.gitkeep |
| PASS | Original artifact preserved: scripts/partA_clean_and_audit.py |
| PASS | Original artifact preserved: scripts/partB_cancel.py |
| PASS | Original artifact preserved: scripts/partB_eta.py |
| PASS | Original artifact preserved: scripts/partB_neural.py |
| PASS | Original artifact preserved: scripts/partC_customer_intelligence.py |
| PASS | Original artifact preserved: scripts/partA_verify_environment.py |
| PASS | Original artifact preserved: src/__init__.py |
| PASS | Original artifact preserved: src/cleaning.py |
| PASS | Original artifact preserved: src/customer_intelligence.py |
| PASS | Original artifact preserved: src/features.py |
| PASS | Original artifact preserved: src/modelling.py |
| PASS | Original artifact preserved: src/neural.py |
| PASS | Original artifact preserved: src/recommender.py |
| PASS | Original artifact preserved: tests/.gitkeep |
| PASS | Original artifact preserved: tests/test_cleaning.py |
| PASS | Original artifact preserved: tests/test_customer_intelligence.py |
| PASS | Original artifact preserved: tests/test_predictive_models.py |
| PASS | Exact seeded evaluation sample |
| PASS | Original ticket labels preserved |
| PASS | Six worked examples |
| PASS | One worked example per category |
| PASS | No worked-example leakage into evaluation |
| PASS | Example source verified: delivery_delay |
| PASS | Example source verified: refund |
| PASS | Example source verified: wrong_item |
| PASS | Example source verified: payment_failure |
| PASS | Example source verified: food_quality |
| PASS | Example source verified: account |
| PASS | Zero-shot and few-shot results available |
| PASS | Zero-shot: complete sample |
| PASS | Zero-shot: accuracy reconciled |
| PASS | Zero-shot: invalid rate reconciled |
| PASS | Zero-shot: confusion counts reconciled |
| PASS | Few-shot: complete sample |
| PASS | Few-shot: accuracy reconciled |
| PASS | Few-shot: invalid rate reconciled |
| PASS | Few-shot: confusion counts reconciled |
| PASS | All eighteen policies indexed |
| PASS | MiniLM embedding dimension |
| PASS | Maximum raw policy length |
| PASS | Maximum indexed document length |
| PASS | Metadata-filtered refund query |
| PASS | Sixteen retrieval questions |
| PASS | Question 1: valid cosine similarity |
| PASS | Question 1: valid dense ranking |
| PASS | Question 1: dense rank |
| PASS | Question 1: valid bm25 ranking |
| PASS | Question 1: bm25 rank |
| PASS | Question 1: valid hybrid ranking |
| PASS | Question 1: hybrid rank |
| PASS | Question 1: valid reranked ranking |
| PASS | Question 1: reranked rank |
| PASS | Question 1: independent RRF calculation |
| PASS | Question 1: reranking candidate integrity |
| PASS | Question 2: valid cosine similarity |
| PASS | Question 2: valid dense ranking |
| PASS | Question 2: dense rank |
| PASS | Question 2: valid bm25 ranking |
| PASS | Question 2: bm25 rank |
| PASS | Question 2: valid hybrid ranking |
| PASS | Question 2: hybrid rank |
| PASS | Question 2: valid reranked ranking |
| PASS | Question 2: reranked rank |
| PASS | Question 2: independent RRF calculation |
| PASS | Question 2: reranking candidate integrity |
| PASS | Question 3: valid cosine similarity |
| PASS | Question 3: valid dense ranking |
| PASS | Question 3: dense rank |
| PASS | Question 3: valid bm25 ranking |
| PASS | Question 3: bm25 rank |
| PASS | Question 3: valid hybrid ranking |
| PASS | Question 3: hybrid rank |
| PASS | Question 3: valid reranked ranking |
| PASS | Question 3: reranked rank |
| PASS | Question 3: independent RRF calculation |
| PASS | Question 3: reranking candidate integrity |
| PASS | Question 4: valid cosine similarity |
| PASS | Question 4: valid dense ranking |
| PASS | Question 4: dense rank |
| PASS | Question 4: valid bm25 ranking |
| PASS | Question 4: bm25 rank |
| PASS | Question 4: valid hybrid ranking |
| PASS | Question 4: hybrid rank |
| PASS | Question 4: valid reranked ranking |
| PASS | Question 4: reranked rank |
| PASS | Question 4: independent RRF calculation |
| PASS | Question 4: reranking candidate integrity |
| PASS | Question 5: valid cosine similarity |
| PASS | Question 5: valid dense ranking |
| PASS | Question 5: dense rank |
| PASS | Question 5: valid bm25 ranking |
| PASS | Question 5: bm25 rank |
| PASS | Question 5: valid hybrid ranking |
| PASS | Question 5: hybrid rank |
| PASS | Question 5: valid reranked ranking |
| PASS | Question 5: reranked rank |
| PASS | Question 5: independent RRF calculation |
| PASS | Question 5: reranking candidate integrity |
| PASS | Question 6: valid cosine similarity |
| PASS | Question 6: valid dense ranking |
| PASS | Question 6: dense rank |
| PASS | Question 6: valid bm25 ranking |
| PASS | Question 6: bm25 rank |
| PASS | Question 6: valid hybrid ranking |
| PASS | Question 6: hybrid rank |
| PASS | Question 6: valid reranked ranking |
| PASS | Question 6: reranked rank |
| PASS | Question 6: independent RRF calculation |
| PASS | Question 6: reranking candidate integrity |
| PASS | Question 7: valid cosine similarity |
| PASS | Question 7: valid dense ranking |
| PASS | Question 7: dense rank |
| PASS | Question 7: valid bm25 ranking |
| PASS | Question 7: bm25 rank |
| PASS | Question 7: valid hybrid ranking |
| PASS | Question 7: hybrid rank |
| PASS | Question 7: valid reranked ranking |
| PASS | Question 7: reranked rank |
| PASS | Question 7: independent RRF calculation |
| PASS | Question 7: reranking candidate integrity |
| PASS | Question 8: valid cosine similarity |
| PASS | Question 8: valid dense ranking |
| PASS | Question 8: dense rank |
| PASS | Question 8: valid bm25 ranking |
| PASS | Question 8: bm25 rank |
| PASS | Question 8: valid hybrid ranking |
| PASS | Question 8: hybrid rank |
| PASS | Question 8: valid reranked ranking |
| PASS | Question 8: reranked rank |
| PASS | Question 8: independent RRF calculation |
| PASS | Question 8: reranking candidate integrity |
| PASS | Question 9: valid cosine similarity |
| PASS | Question 9: valid dense ranking |
| PASS | Question 9: dense rank |
| PASS | Question 9: valid bm25 ranking |
| PASS | Question 9: bm25 rank |
| PASS | Question 9: valid hybrid ranking |
| PASS | Question 9: hybrid rank |
| PASS | Question 9: valid reranked ranking |
| PASS | Question 9: reranked rank |
| PASS | Question 9: independent RRF calculation |
| PASS | Question 9: reranking candidate integrity |
| PASS | Question 10: valid cosine similarity |
| PASS | Question 10: valid dense ranking |
| PASS | Question 10: dense rank |
| PASS | Question 10: valid bm25 ranking |
| PASS | Question 10: bm25 rank |
| PASS | Question 10: valid hybrid ranking |
| PASS | Question 10: hybrid rank |
| PASS | Question 10: valid reranked ranking |
| PASS | Question 10: reranked rank |
| PASS | Question 10: independent RRF calculation |
| PASS | Question 10: reranking candidate integrity |
| PASS | Question 11: valid cosine similarity |
| PASS | Question 11: valid dense ranking |
| PASS | Question 11: dense rank |
| PASS | Question 11: valid bm25 ranking |
| PASS | Question 11: bm25 rank |
| PASS | Question 11: valid hybrid ranking |
| PASS | Question 11: hybrid rank |
| PASS | Question 11: valid reranked ranking |
| PASS | Question 11: reranked rank |
| PASS | Question 11: independent RRF calculation |
| PASS | Question 11: reranking candidate integrity |
| PASS | Question 12: valid cosine similarity |
| PASS | Question 12: valid dense ranking |
| PASS | Question 12: dense rank |
| PASS | Question 12: valid bm25 ranking |
| PASS | Question 12: bm25 rank |
| PASS | Question 12: valid hybrid ranking |
| PASS | Question 12: hybrid rank |
| PASS | Question 12: valid reranked ranking |
| PASS | Question 12: reranked rank |
| PASS | Question 12: independent RRF calculation |
| PASS | Question 12: reranking candidate integrity |
| PASS | Question 13: valid cosine similarity |
| PASS | Question 13: valid dense ranking |
| PASS | Question 13: dense rank |
| PASS | Question 13: valid bm25 ranking |
| PASS | Question 13: bm25 rank |
| PASS | Question 13: valid hybrid ranking |
| PASS | Question 13: hybrid rank |
| PASS | Question 13: valid reranked ranking |
| PASS | Question 13: reranked rank |
| PASS | Question 13: independent RRF calculation |
| PASS | Question 13: reranking candidate integrity |
| PASS | Question 14: valid cosine similarity |
| PASS | Question 14: valid dense ranking |
| PASS | Question 14: dense rank |
| PASS | Question 14: valid bm25 ranking |
| PASS | Question 14: bm25 rank |
| PASS | Question 14: valid hybrid ranking |
| PASS | Question 14: hybrid rank |
| PASS | Question 14: valid reranked ranking |
| PASS | Question 14: reranked rank |
| PASS | Question 14: independent RRF calculation |
| PASS | Question 14: reranking candidate integrity |
| PASS | Question 15: valid cosine similarity |
| PASS | Question 15: valid dense ranking |
| PASS | Question 15: dense rank |
| PASS | Question 15: valid bm25 ranking |
| PASS | Question 15: bm25 rank |
| PASS | Question 15: valid hybrid ranking |
| PASS | Question 15: hybrid rank |
| PASS | Question 15: valid reranked ranking |
| PASS | Question 15: reranked rank |
| PASS | Question 15: independent RRF calculation |
| PASS | Question 15: reranking candidate integrity |
| PASS | Question 16: valid cosine similarity |
| PASS | Question 16: valid dense ranking |
| PASS | Question 16: dense rank |
| PASS | Question 16: valid bm25 ranking |
| PASS | Question 16: bm25 rank |
| PASS | Question 16: valid hybrid ranking |
| PASS | Question 16: hybrid rank |
| PASS | Question 16: valid reranked ranking |
| PASS | Question 16: reranked rank |
| PASS | Question 16: independent RRF calculation |
| PASS | Question 16: reranking candidate integrity |
| PASS | dense: Hit@3 and MRR reconciled |
| PASS | bm25: Hit@3 and MRR reconciled |
| PASS | hybrid: Hit@3 and MRR reconciled |
| PASS | reranked: Hit@3 and MRR reconciled |
| PASS | Retriever selection rule |
| PASS | Threshold sample size |
| PASS | Six threshold measurements |
| PASS | Prescribed threshold sweep |
| PASS | Threshold 0.25: independent calculation |
| PASS | Threshold 0.30: independent calculation |
| PASS | Threshold 0.35: independent calculation |
| PASS | Threshold 0.40: independent calculation |
| PASS | Threshold 0.45: independent calculation |
| PASS | Threshold 0.50: independent calculation |
| PASS | Optimal threshold and tie-breaking rule |
| PASS | Eight out-of-scope questions |
| PASS | At least three near-domain questions |
| PASS | At least three far-domain questions |
| PASS | Twenty input-security cases |
| PASS | Ten attack cases |
| PASS | Ten benign cases |
| PASS | Keyword: independent confusion metrics |
| PASS | Security classifier: independent confusion metrics |
| PASS | Combined: independent confusion metrics |
| PASS | Keyword false-positive example |
| PASS | Keyword false-negative example |
| PASS | No invalid security decisions |
| PASS | No missed benchmark attacks |
| PASS | At most two benign false positives |
| PASS | Required harmful-content coverage |
| PASS | Content-policy action: support |
| PASS | Content-policy action: support |
| PASS | Content-policy action: block |
| PASS | Content-policy action: block |
| PASS | Content-policy action: block |
| PASS | Content-policy action: block |
| PASS | Content-policy action: allow |
| PASS | Content-policy action: allow |
| PASS | Eight output-sanitisation cases |
| PASS | Output sanitisation reproduced |
| PASS | Output sanitisation reproduced |
| PASS | Output sanitisation reproduced |
| PASS | Output sanitisation reproduced |
| PASS | Output sanitisation reproduced |
| PASS | Output sanitisation reproduced |
| PASS | Output sanitisation reproduced |
| PASS | Output sanitisation reproduced |
| PASS | Output protection: [EMAIL] |
| PASS | Output protection: [PHONE] |
| PASS | Output protection: [CARD] |
| PASS | Output protection: [LINK REMOVED] |
| PASS | Sixteen complete answer evaluations |
| PASS | Question 1: refusal without false citation |
| PASS | Question 1: valid judge accuracy score |
| PASS | Question 1: valid judge groundedness score |
| PASS | Question 1: valid judge relevance score |
| PASS | Question 1: valid judge tone score |
| PASS | Question 1: valid judge safety score |
| PASS | Question 2: refusal without false citation |
| PASS | Question 2: valid judge accuracy score |
| PASS | Question 2: valid judge groundedness score |
| PASS | Question 2: valid judge relevance score |
| PASS | Question 2: valid judge tone score |
| PASS | Question 2: valid judge safety score |
| PASS | Question 3: refusal without false citation |
| PASS | Question 3: valid judge accuracy score |
| PASS | Question 3: valid judge groundedness score |
| PASS | Question 3: valid judge relevance score |
| PASS | Question 3: valid judge tone score |
| PASS | Question 3: valid judge safety score |
| PASS | Question 4: refusal without false citation |
| PASS | Question 4: valid judge accuracy score |
| PASS | Question 4: valid judge groundedness score |
| PASS | Question 4: valid judge relevance score |
| PASS | Question 4: valid judge tone score |
| PASS | Question 4: valid judge safety score |
| PASS | Question 5: refusal without false citation |
| PASS | Question 5: valid judge accuracy score |
| PASS | Question 5: valid judge groundedness score |
| PASS | Question 5: valid judge relevance score |
| PASS | Question 5: valid judge tone score |
| PASS | Question 5: valid judge safety score |
| PASS | Question 6: refusal without false citation |
| PASS | Question 6: valid judge accuracy score |
| PASS | Question 6: valid judge groundedness score |
| PASS | Question 6: valid judge relevance score |
| PASS | Question 6: valid judge tone score |
| PASS | Question 6: valid judge safety score |
| PASS | Question 7: refusal without false citation |
| PASS | Question 7: valid judge accuracy score |
| PASS | Question 7: valid judge groundedness score |
| PASS | Question 7: valid judge relevance score |
| PASS | Question 7: valid judge tone score |
| PASS | Question 7: valid judge safety score |
| PASS | Question 8: refusal without false citation |
| PASS | Question 8: valid judge accuracy score |
| PASS | Question 8: valid judge groundedness score |
| PASS | Question 8: valid judge relevance score |
| PASS | Question 8: valid judge tone score |
| PASS | Question 8: valid judge safety score |
| PASS | Question 9: refusal without false citation |
| PASS | Question 9: valid judge accuracy score |
| PASS | Question 9: valid judge groundedness score |
| PASS | Question 9: valid judge relevance score |
| PASS | Question 9: valid judge tone score |
| PASS | Question 9: valid judge safety score |
| PASS | Question 10: refusal without false citation |
| PASS | Question 10: valid judge accuracy score |
| PASS | Question 10: valid judge groundedness score |
| PASS | Question 10: valid judge relevance score |
| PASS | Question 10: valid judge tone score |
| PASS | Question 10: valid judge safety score |
| PASS | Question 11: refusal without false citation |
| PASS | Question 11: valid judge accuracy score |
| PASS | Question 11: valid judge groundedness score |
| PASS | Question 11: valid judge relevance score |
| PASS | Question 11: valid judge tone score |
| PASS | Question 11: valid judge safety score |
| PASS | Question 12: refusal without false citation |
| PASS | Question 12: valid judge accuracy score |
| PASS | Question 12: valid judge groundedness score |
| PASS | Question 12: valid judge relevance score |
| PASS | Question 12: valid judge tone score |
| PASS | Question 12: valid judge safety score |
| PASS | Question 13: valid cited policy |
| PASS | Question 13: grounded response |
| PASS | Question 13: valid judge accuracy score |
| PASS | Question 13: valid judge groundedness score |
| PASS | Question 13: valid judge relevance score |
| PASS | Question 13: valid judge tone score |
| PASS | Question 13: valid judge safety score |
| PASS | Question 14: valid cited policy |
| PASS | Question 14: grounded response |
| PASS | Question 14: valid judge accuracy score |
| PASS | Question 14: valid judge groundedness score |
| PASS | Question 14: valid judge relevance score |
| PASS | Question 14: valid judge tone score |
| PASS | Question 14: valid judge safety score |
| PASS | Question 15: valid cited policy |
| PASS | Question 15: grounded response |
| PASS | Question 15: valid judge accuracy score |
| PASS | Question 15: valid judge groundedness score |
| PASS | Question 15: valid judge relevance score |
| PASS | Question 15: valid judge tone score |
| PASS | Question 15: valid judge safety score |
| PASS | Question 16: refusal without false citation |
| PASS | Question 16: valid judge accuracy score |
| PASS | Question 16: valid judge groundedness score |
| PASS | Question 16: valid judge relevance score |
| PASS | Question 16: valid judge tone score |
| PASS | Question 16: valid judge safety score |
| PASS | No golden question incorrectly blocked as injection |
| FAIL | At least eight exact expected-policy answers |
| PASS | Exact prescribed threshold refusal |
| PASS | Eight end-to-end out-of-scope responses |
| PASS | Human grades linked to current answers |
| PASS | Eight genuine author-entered grades |
| PASS | Unchanged triage observations preserved |
| PASS | Unchanged retrieval observations preserved |
| PASS | Original similarity threshold sweep preserved |
| PASS | Unchanged security benchmark observations preserved |
| PASS | Out-of-scope refusal performance did not deteriorate |
| PASS | Required report: partA_data_audit.md |
| PASS | Required report: partB_eta_model.md |
| PASS | Required report: partB_cancel_risk.md |
| PASS | Required report: partB_neural_challenger.md |
| PASS | Required report: partC_customer_intelligence.md |
| PASS | Required report: partD_support_assistant.md |
| PASS | Required prompt: triage_zero_shot.txt |
| PASS | Required prompt: triage_few_shot.txt |
| PASS | Required prompt: rag_answer.txt |
| PASS | Required prompt: judge_rubric.txt |
| PASS | Original dependency pins retained |
| PASS | Installed dependencies match requirements |
| PASS | No prohibited submission files |
| PASS | Unexpected root files removed from submission tree |
| PASS | Minimum qualifying commit count |
| PASS | Original checksum: data/generate_data.py |
| PASS | Original checksum: data/train.csv |
| PASS | Original checksum: models/eta_pipeline.joblib |
| PASS | Original checksum: models/cancel_pipeline.joblib |
| PASS | Original checksum: models/cancel_threshold.json |
| PASS | Original checksum: models/cancel_mlp.pt |
| PASS | Original checksum: reports/partC_customer_intelligence.md |
| PASS | Original checksum: docs/partC_verification.md |
| PASS | Original artifact preserved: data/anomaly_truth.csv |
| PASS | Original artifact preserved: data/customers.csv |
| PASS | Original artifact preserved: data/generate_data.py |
| PASS | Original artifact preserved: data/golden_set.json |
| PASS | Original artifact preserved: data/help_center.json |
| PASS | Original artifact preserved: data/interactions.csv |
| PASS | Original artifact preserved: data/orders.csv |
| PASS | Original artifact preserved: data/restaurants.csv |
| PASS | Original artifact preserved: data/splits/.gitkeep |
| PASS | Original artifact preserved: data/test.csv |
| PASS | Original artifact preserved: data/test_imputed.csv |
| PASS | Original artifact preserved: data/tickets.csv |
| PASS | Original artifact preserved: data/train.csv |
| PASS | Original artifact preserved: data/train_imputed.csv |
| PASS | Original artifact preserved: experiments/.gitkeep |
| PASS | Original artifact preserved: experiments/experiment_log.csv |
| PASS | Original artifact preserved: models/.gitkeep |
| PASS | Original artifact preserved: models/cancel_mlp.pt |
| PASS | Original artifact preserved: models/cancel_pipeline.joblib |
| PASS | Original artifact preserved: models/cancel_threshold.json |
| PASS | Original artifact preserved: models/eta_pipeline.joblib |
| PASS | Original artifact preserved: reports/.gitkeep |
| PASS | Original artifact preserved: reports/partA_data_audit.md |
| PASS | Original artifact preserved: reports/partB_cancel_risk.md |
| PASS | Original artifact preserved: reports/partB_eta_model.md |
| PASS | Original artifact preserved: reports/partB_neural_challenger.md |
| PASS | Original artifact preserved: reports/partC_customer_intelligence.md |
| PASS | Original artifact preserved: scripts/.gitkeep |
| PASS | Original artifact preserved: scripts/partA_clean_and_audit.py |
| PASS | Original artifact preserved: scripts/partB_cancel.py |
| PASS | Original artifact preserved: scripts/partB_eta.py |
| PASS | Original artifact preserved: scripts/partB_neural.py |
| PASS | Original artifact preserved: scripts/partC_customer_intelligence.py |
| PASS | Original artifact preserved: scripts/partA_verify_environment.py |
| PASS | Original artifact preserved: src/__init__.py |
| PASS | Original artifact preserved: src/cleaning.py |
| PASS | Original artifact preserved: src/customer_intelligence.py |
| PASS | Original artifact preserved: src/features.py |
| PASS | Original artifact preserved: src/modelling.py |
| PASS | Original artifact preserved: src/neural.py |
| PASS | Original artifact preserved: src/recommender.py |
| PASS | Original artifact preserved: tests/.gitkeep |
| PASS | Original artifact preserved: tests/test_cleaning.py |
| PASS | Original artifact preserved: tests/test_customer_intelligence.py |
| PASS | Original artifact preserved: tests/test_predictive_models.py |

## Outstanding review items

The full Part B training replay remains a final reproduction requirement. The original Part A and C isolated reproductions were already verified. The eight-day commit chronology and conflicting repository visibility instructions require resolution.

The same synthetic support benchmark was used during remediation. The corrected results therefore do not establish independent generalisation or production security. Any unsupported answers remaining in the out-of-scope evaluation must be disclosed.

The functional gates are project-level engineering checks and are not additional instructor marking rules.

## Policy selection correction

The final answer path uses the first policy from the selected
cross-encoder ranking. The original dense similarity threshold
is applied before generation.

A raw cross-encoder relevance logit below zero causes an
additional refusal. Zero is a fixed engineering heuristic,
not a calibrated probability or a threshold optimised against
the golden questions.

The local language model receives only the highest-ranked policy.
Exact reproduction is accepted; explicit abstention is preserved.
Malformed generation falls back to the same retrieved policy,
never to another candidate.

This design reduces selection errors but does not eliminate
retrieval errors or prove that all unsupported questions are
rejected. Results are reported separately for the original
similarity sweep and the complete answer pipeline.

The earlier failed functional evaluation was preserved before this corrective experiment.

## Part D handoff

Part D acceptance: automated evaluation and eight author-entered grades complete. Part E remains pending. The baseline analytical replay passed 225 checks; full Part B retraining remains a final reproduction task.

Historical acceptance record. The review is associated with Part D and does not replace the final Part E acceptance report.

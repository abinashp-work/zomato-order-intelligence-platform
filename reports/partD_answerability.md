# Part D — Learned answerability decision

The development-only regularised logistic model uses six measured retrieval features. Its stored standardisation, coefficients and threshold were reproduced from the recorded development questions. The original content, injection and dense-similarity gates remain active. The score is not a calibrated customer-outcome probability.

Development questions: 30; supported: 18; unsupported: 12. Out-of-fold balanced rate: 0.944444. Frozen threshold: 0.618034274265.

Retrospective assessment: 14/16 correct, 0 incorrect, 8/8 unsupported refusals. These questions have been inspected during development and are not an independent generalisation estimate.

Eight author-entered accuracy grades are recorded in the main support report. The two false refusals, if present, are limitations rather than evidence of unsupported answers.

Reproduce the development fit: `PYTHONPATH=. python scripts/partD_answerability.py`. Reproduce the full support evaluation: `PYTHONPATH=. python scripts/partD_support_assistant.py --human-review`.

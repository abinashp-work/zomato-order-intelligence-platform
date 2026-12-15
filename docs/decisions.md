# Engineering decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-001 | Browser-based Linux development | Avoid local hardware constraints |
| ADR-002 | Python 3.12 with isolated dependencies | Runtime compatibility and reproducibility |
| ADR-003 | Preserve the original generator and seed 2026 | Deterministic synthetic data |
| ADR-004 | Version all eight generated datasets | Assessment requirement |
| ADR-005 | Fit statistical transformations on training data only | Prevent evaluation leakage |
| ADR-006 | Exclude runtime logs and retrieval storage | Regenerable runtime state |
| ADR-007 | Private development repository, public final submission | Controlled development and grader access |
| ADR-008 | Preserve genuine commit timestamps | Academic and engineering integrity |

The eight-day commit requirement cannot be satisfied within the remaining
submission window and requires instructor clarification.

Further decisions will be recorded after measured experiments.

## Part A decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-009 | Parse both timestamp formats explicitly | Prevent silent day-month reversal |
| ADR-010 | Stratify the order split on cancellation | Preserve representation of the rare positive class |
| ADR-011 | Preserve extreme valid baskets | Retain anomaly-detection evidence for Part C |
| ADR-012 | Maintain separate raw and imputed partitions | Support fold-local imputation in Part B |
| ADR-013 | Apply training-derived IQR fences to both partitions | Avoid held-out information leakage |
| ADR-014 | Independently verify pandas aggregations using NumPy | Establish numerical equivalence |
| ADR-015 | Exclude identifiers and outcome-derived columns from exploratory feature correlations | Avoid misleading feature associations |

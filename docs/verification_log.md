# Engineering Verification Log

Project: Zomato Order Intelligence Platform
Author: Abinash Panda
Reference: CAPSTONE-01

## Infrastructure

| Parameter | Configuration |
|---|---|
| Provider | GitHub Codespaces |
| Operating system | Ubuntu 24.04.5 LTS |
| Kernel | 6.8.0-1070-azure |
| Architecture | x86_64 |
| CPU | 2 cores |
| Memory | 7.8 GiB |
| Filesystem capacity | 32 GiB |
| Python | 3.12.3 |
| Git | 2.56.0 |
| GitHub CLI | 2.103.3 |
| Docker CLI | 29.9.2-2 |
| Branch | main |

Infrastructure specifications were recorded on 15 December 2026.
Docker runtime verification remains pending.

## Foundation verification

| Reference | Activity | Result |
|---|---|---|
| GH-01 | Account security and billing | Self-verified |
| GH-02 | Repository creation | Verified |
| GH-03 | Remote development environment | Operational |
| GH-04 | Infrastructure and Git authentication | Passed |
| GH-05 | Repository structure | Passed |
| GH-06 | Documentation and Git exclusions | Passed |
| GH-07 | Python environment and dependencies | Passed |

## Incident register

| Reference | Issue | Resolution | Status |
|---|---|---|---|
| INC-001 | DNS resolution failure | Browser Secure DNS configuration | Resolved |
| INC-002 | Markdown trailing whitespace | Metadata formatting correction | Resolved |
| INC-003 | Missing ensurepip dependency | Installed python3.12-venv | Resolved |
| INC-004 | Incomplete shell input | Corrected command formatting | Recovery initiated |

## Environment verification

Executed: 2026-12-15 20:19:09 IST

Command: `.venv/bin/python scripts/verify_environment.py`

    No broken requirements found.
    Python: 3.12.3
    Platform: Linux x86_64
    numpy==2.5.5
    pandas==3.1.2
    scipy==1.18.1
    scikit-learn==1.10.0
    joblib==1.6.0
    Directories verified: 14
    Numerical verification passed
    Environment verification passed

## Assessment status

| Component | Status |
|---|---|
| Dataset generation | Pending |
| Part A: Data foundation | Pending |
| Part B: Predictive modelling | Pending |
| Part C: Customer intelligence | Pending |
| Part D: Support assistant | Pending |
| Part E: Serving and responsible AI | Pending |
| Fresh-clone reproduction | Pending |

## Constraints

Development commenced on 15 December 2026. The assessment
requires commits across at least eight distinct calendar days.
The existing development window does not satisfy this condition.

Commit timestamps will remain authentic. Instructor clarification
is required regarding the commit frequency requirement and final
repository visibility.

No model performance results have been recorded.

## GH-10: Dataset integrity and reproduction

Executed: 2026-12-15T20:57:31.384414+05:30

The original generator passed source integrity verification.
Independent execution reproduced all eight raw dataset checksums.

Actual generator output:

    orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
    cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
    interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16

| Artifact | SHA-256 |
|---|---|
| data/generate_data.py | `84057653e0b4e86bdf153e13d3be7a55580d44242e2814df267301adfdf9052f` |
| data/restaurants.csv | `f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631` |
| data/customers.csv | `5f9a38f4e2584e21538d8d0b9315e526955c69d899156caf60942144378b50c5` |
| data/orders.csv | `c56bdc1bb5c7bfb83766184598c08e41b4799b5497c4ffdce55bbe743e9ccd65` |
| data/anomaly_truth.csv | `f6220ade8d790b1d7df650a6a2c304a16a567a570eb108e47c6e7ff515b2de9f` |
| data/interactions.csv | `277a9c3b28dece7640d45f5e8243b4ad4b805709c49d9bf84e0f6a689e222fd5` |
| data/tickets.csv | `ca8371669cdc407f30f6e829bd7e7332a3fbb8c3c09b239774764069d91449bc` |
| data/help_center.json | `ec9aad976efa413857577827094680c7c7fd8cddc12810639f8ebf921d9c1720` |
| data/golden_set.json | `412a76dc2c5d4e5bc0f5f53cd1f7c7cacc9325bc823dd6c351a819da7fced189` |

INC-005 through INC-009 were resolved through source restoration,
filename correction, runtime exclusions and experiment schema reconciliation.

Part A cleaning and statistical acceptance checks remain pending.

# Status

**Goal.** A baseline credit-risk pipeline for card line reviews: contract-checked data, a leakage-safe split, a model
that has to beat a delay rule, calibrated PDs, a decision priced in NT$, segment checks and batch monitoring.

**Completed.**
- 3 SQL views over a DuckDB warehouse, 75 contract checks on the full load with 0 blocking failures.
- 4 candidates compared on 6,001 validation accounts; the boosted tree won the one-SE rule (0.785 vs 0.769 logistic).
- 5 calibration maps compared; Platt kept (ECE 0.0115 vs 0.0117 uncalibrated).
- 7 decision policies priced on 6,000 test accounts; the chosen one costs NT$6.28M vs NT$14.63M for doing nothing.
- 18 segment rows checked, 15 with enough accounts for an AUC; 1 flagged.
- 9 monitoring batches replayed: 6 ok, 1 warn, 1 alert, 1 blocked, matching what was planted.
- 43 of 43 tests passing, ruff clean.

**Evidence.** `artifacts/metrics.json`, `reports/`, `assets/`, the README tables.

**In progress.** Nothing open in this release.

**Risks.**
- The model's money edge over the delay rule is not significant (CI -NT$0.17M to NT$0.64M).
- Decline-rate gap by sex of 4.3 points, from exposure rather than PD.
- Economics are assumptions; no randomised holdout has measured the effect of a freeze.

**Next checkpoint.** Turn the scorer into a service with a versioned artifact and request logging, and test it under
heavier class imbalance with label delay.

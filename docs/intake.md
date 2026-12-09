# Intake and acceptance criteria

## Intake

| item | answer |
|---|---|
| business problem | Card accounts that miss next month's payment are found too late. By the time collections sees them, the unused limit has often been drawn. |
| user | a credit-risk analyst who runs the monthly line review, and the collections lead who acts on the list |
| decision supported | for each open account before the next statement: leave the line open, or freeze the unused limit and start early contact |
| impact if it works | fewer losses on limit drawn by accounts that go on to default, at a known cost in wrongly frozen good customers |
| scope | one monthly snapshot, existing accounts only, a baseline scoring pipeline with a data contract, calibration, a priced decision rule, segment checks and batch monitoring |
| owner | me, end to end |
| what happens if nothing is built | the review keeps using a delay rule ("one or more months late") with no price attached to either kind of mistake |

## Acceptance criteria

Each line is checked by a test or by a number in `artifacts/metrics.json`.

| # | condition | how it is checked | result |
|---|---|---|---|
| 1 | every load and every scoring batch passes a written contract; blocking failures stop the batch | `contract.check`, tests in `test_contract.py`, the corrupted batch in the replay | met: corrupted batch blocked |
| 2 | no fitted preprocessing outside training rows; no duplicate account on two sides of a split | `test_preprocessing_learns_from_training_rows_only`, `duplicate_groups_crossing` = 0 | met |
| 3 | a baseline rule and at least two models compared on validation with intervals; the simpler model wins ties | one-SE rule in `pipeline.one_se_choice` | met: boosted chosen, SE 0.0072 |
| 4 | test ROC-AUC, PR-AUC, recall, precision, false-positive rate and calibration error reported with the champion | `metrics.json` -> `test`, `decision.test` | met |
| 5 | the decline rule is chosen from stated costs of false approvals and false declines, on validation only | `costs.choose_threshold`, `costs.choose_ev_k` | met |
| 6 | performance and calibration reported by sex, marital status, education, age band and limit band, with flags | `reports/segments.md` | met: one ranking flag (limit <= 50k) |
| 7 | each decline carries plain-language reasons | `reasons.declined_with_a_reason` | met: 99.85% |
| 8 | a shifted population and corrupted fields are caught by monitoring | replay statuses | met: alert and blocked |
| 9 | lint and tests pass in CI without the real data | `ci.yml`, synthetic book | met locally |

## Edge cases called out up front

- Undocumented education (0, 5, 6) and marriage (0) codes: kept, flagged, tolerated up to 2% of a batch.
- Negative bills (credit balances) and bills above the limit: valid, the features handle them.
- An account with no balance in the previous month: repayment ratio counts as fully paid.
- A scoring request with a missing or non-numeric field: rejected by the contract, never filled in.

## Out of scope

New-account approval, limit increases, collections strategy, reject inference, any time-based back-test (the file is a
single snapshot), and any use of this model on real customers.

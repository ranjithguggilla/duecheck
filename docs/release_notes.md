# Release notes

## 0.1.0

First release.

- Scoring bundle: boosted tree + Platt calibration + account-level decision rule (k = 0.87), version string `0.1.0`
  stored in the bundle and on every monitoring row.
- Input schema: 23 staging fields plus `account_id` (see `docs/data_contract.md`). Output: `pd`, `pd_interval`
  (Venn-ABERS, present only if that calibrator is chosen), `decision`, `unused_limit`, `reasons[]`.
- Alert thresholds: PSI 0.10 warn, 0.25 alert on the score and six watched inputs; contract block on any blocking
  rule; undocumented codes warn above 2% of a batch.

### Rollback

The previous behaviour is the delay lookup table, which is fitted in every run and stored in `metrics.json`. To roll
back: keep the previous `artifacts/scoring_bundle.joblib` (the CI artifact of the last green main run), copy it back
into `artifacts/`, restart the app. The bundle carries its own calibrator, policy and reference values, so nothing else
has to change.

# Runbook

## Daily or per batch

1. `duecheck run` (or the scoring path for a new batch) writes `monitor_batches` in `data/duecheck.duckdb` and
   `reports/monitoring.md`.
2. Read the status column.

| status | meaning | action |
|---|---|---|
| ok | contract passed, PSI below 0.10 | nothing |
| warn | PSI 0.10 to 0.25, or undocumented codes above 2% | check the upstream extract; note it in the incident log |
| alert | PSI at or above 0.25 | hold decisions for the batch, compare the batch's limit, age and delay mix with the reference, decide whether the population changed or the feed broke |
| blocked | a blocking contract rule failed | do not score; send the failing steps (in `reports/monitoring.md`) to the data owner |

## Useful queries

```sql
SELECT batch, status, detail, score_psi, max_feature_psi FROM monitor_batches ORDER BY checked_at DESC;
SELECT sha256, n_rows, loaded_at FROM load_log ORDER BY loaded_at DESC;
SELECT split, count(*) FROM split_assignment GROUP BY split;
```

## Incident log

| batch | status | what happened | resolution |
|---|---|---|---|
| shifted_population (replay) | alert | limit PSI 0.61, score PSI 0.099, default rate 0.288 vs about 0.22 | planted: younger accounts with small limits. Showed the score PSI alone stays under the warning line, so feature PSI stays on the watch list |
| undocumented_codes (replay) | warn | education codes outside 1-4 above 2% | planted; batch scored, warning recorded |
| corrupted_fields (replay) | blocked | 20 missing limits, 30 education code 9, 10 ages of -1 | planted; nothing scored |

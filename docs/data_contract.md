# Data contract

Enforced by `src/duecheck/contract.py` with pointblank on the full load and on every scoring batch. A blocking rule
failure stops the batch; a warning rule lets it through and is reported. The full-load report is
`reports/contract.html`.

| rule | columns | condition | severity |
|---|---|---|---|
| all input columns present | 24 inputs | column exists | block |
| no missing inputs | 24 inputs | not null | block |
| account_id is unique | account_id | distinct | block |
| limit is positive | limit_bal | 1 to 5,000,000 | block |
| adult age | age | 18 to 100 | block |
| sex code known | sex_code | in {1, 2} | block |
| education 0-6 | education_code | in {0..6} | block |
| marriage 0-3 | marriage_code | in {0..3} | block |
| repayment status -2..9 | pay_* | -2 to 9 | block |
| bill range | bill_* | -1,000,000 to 10,000,000 | block |
| payments not negative | paid_* | 0 to 10,000,000 | block |
| label is 0/1 | default_next_month | in {0, 1}; skipped for scoring requests | block |
| documented education code | education_code | in {1..4}, tolerated below 2% of rows | warn |
| documented marriage code | marriage_code | in {1..3}, tolerated below 2% of rows | warn |

Types: every input is coerced to a number before the checks; anything that does not parse becomes null and fails
"no missing inputs". Keys: `account_id` per batch. Freshness: the load log stores the load time and checksum of each
load; the dataset is a fixed snapshot, so a freshness limit would be set when a live feed replaces it.

On the full load: 75 rule-column checks, 0 blocking failures, both warning rules below their limit (education 345 rows,
1.15%; marriage 54 rows, 0.18%).

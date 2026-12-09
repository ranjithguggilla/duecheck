# Data dictionary

Unit of analysis: one credit-card account, observed on its September 2005 statement with six months of history.
Target: `default_next_month` = 1 if the October 2005 payment was missed. All money in NT$.

## Source columns (stg_accounts)

| field | source column | type | meaning | notes |
|---|---|---|---|---|
| account_id | ID | integer | row id | unique |
| limit_bal | LIMIT_BAL | double | credit limit, individual plus family supplementary | 10,000 to 1,000,000 |
| sex_code | SEX | integer | 1 male, 2 female | segment checks only, never a model input |
| education_code | EDUCATION | integer | 1 graduate school, 2 university, 3 high school, 4 other | 0, 5, 6 appear but are undocumented (345 rows) |
| marriage_code | MARRIAGE | integer | 1 married, 2 single, 3 other | 0 appears, undocumented (54 rows); segment checks only |
| age | AGE | integer | years | 21 to 79 |
| pay_sep ... pay_apr | PAY_0, PAY_2 ... PAY_6 | integer | repayment status by month | documented: -1 paid duly, 1..9 months late; observed: -2 and 0 too, and 1 almost only in September |
| bill_sep ... bill_apr | BILL_AMT1 ... BILL_AMT6 | double | statement balance by month | negative = credit balance (590 to 688 rows a month) |
| paid_sep ... paid_apr | PAY_AMT1 ... PAY_AMT6 | double | amount paid in the month | paid_sep is paid against the August bill |
| default_next_month | default payment next month | integer | target | 22.12% positive |

Note the source naming: there is no PAY_1; PAY_0 is September. The staging view renames everything by month so this
cannot be misread later.

## Derived columns (clean_accounts)

| field | rule |
|---|---|
| sex, marriage, education_group | readable labels; education 0/4/5/6 grouped as other_or_unknown |
| age_band | 21-29, 30-39, 40-49, 50+ |
| limit_band | <=50k, 50k-150k, 150k-300k, >300k (fixed bands, nothing fitted) |
| education_undocumented, marriage_undocumented | flags for codes outside the documentation |
| fingerprint | md5 of every input field; identical accounts share it |

## Model features (account_features)

| feature | definition |
|---|---|
| log_limit | ln(limit_bal) |
| age | as given |
| education_group | categorical, one-hot (linear) or native categorical (boosted) |
| delay_sep ... delay_apr | max(status, 0): months late, with -2/-1/0 as 0 |
| months_delayed | months with status >= 1 |
| max_delay | worst status over six months, floored at 0 |
| months_no_use, months_paid_full | months with status -2, months with -1 |
| util_sep, util_avg, util_max | bill / limit for September, the six-month mean and maximum |
| util_trend | (bill_sep - bill_apr) / limit |
| pay_ratio_sep | paid_sep / bill_aug capped at 2; 1 when nothing was owed |
| pay_ratio_avg | mean of the five month-on-month ratios |
| paid_to_limit | six months of payments / limit |
| balance, avg_balance | max(bill_sep, 0) and max(six-month mean bill, 0); used to price decisions, not as inputs |

## Lineage and refresh

UCI workbook -> pinned GitHub commit 974f903 (sha256 c76095b2...) -> `data/raw` -> DuckDB `raw_accounts` (with a
`load_log` row: time, source, checksum, row count) -> views. The data is a fixed 2005 snapshot, so there is no refresh
cadence; `load_log` is where one would be enforced. Privacy: no names or identifiers beyond a row number; sex and
marital status are used only to check the model, and no row-level data is committed.

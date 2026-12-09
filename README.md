# duecheck

[![CI](https://github.com/ranjithguggilla/duecheck/actions/workflows/ci.yml/badge.svg)](https://github.com/ranjithguggilla/duecheck/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Scope:** This is a research and teaching baseline on a historical public dataset. It is not validated for use on
> real customers and must not be used to approve, decline, freeze, or otherwise make decisions about real credit
> accounts.

duecheck is the first pass I would want on any credit-risk question before anyone argues about model choice: load
the data into a small warehouse, write down what each column is allowed to contain and enforce it, find out what is
actually in the file, build a baseline that is hard to beat, and only then put a price on each decision. It works on
the UCI "default of credit card clients" data, 30,000 Taiwanese card accounts with six months of history (April to
September 2005) and a flag for whether the October payment was missed.

The decision I framed it around is a line review on an existing card: leave the line open, or freeze the unused limit
and start early contact before next month's payment. Everything here is a benchmark exercise on a 2005 dataset.
Nothing in this repo should be used to make real credit decisions.

The reported savings below are estimates under explicit, unvalidated cost assumptions. They are not causal evidence
that freezing accounts would reduce losses; measuring that effect would require an appropriately governed experiment.

The short version of what I found:

- The boosted tree ranks best (test ROC-AUC 0.791, PR-AUC 0.559) and wins the one-SE selection rule outright; the
  logistic model is 0.003 to 0.020 AUC behind on paired bootstrap resamples, the lookup-table rule 0.035 to 0.055.
- Most of the money comes from pricing each account, not from the model. On the 6,000 test accounts the
  champion with account-level economics costs NT$6.28M against NT$14.63M for approving everyone, a 57.1% cut. The
  same account-level rule on top of a four-cell-by-four-cell delay lookup table costs NT$6.52M. The champion's edge
  over it (NT$0.24M) has a bootstrap interval that crosses zero.
- A single global cutoff chosen on cost (PD >= 0.27) only gets to NT$12.93M. Declining at 0.5, the default many
  notebooks use, is barely better than doing nothing (NT$14.20M).
- The file has quirks worth knowing before modelling: 345 undocumented education codes, 56 duplicated accounts in 52
  groups (21 of them with conflicting labels), and a repayment status code that almost disappears after September.

## Results

All numbers come from `artifacts/metrics.json` after `duecheck run` (seed 2005, 1,000 bootstrap resamples).

### Ranking and calibration on the test split (6,000 accounts, 22.12% default)

| model | ROC-AUC [95% CI] | PR-AUC | KS | Brier | ECE |
|---|---|---|---|---|---|
| delay rule (lookup table) | 0.746 [0.732, 0.762] | 0.502 | 0.421 | 0.1360 | 0.0108 |
| logistic regression | 0.780 [0.765, 0.794] | 0.554 | 0.435 | 0.1351 | 0.0151 |
| decision tree, depth 4 | 0.752 [0.737, 0.768] | 0.508 | 0.427 | 0.1356 | 0.0071 |
| **gradient boosting (champion)** | **0.791 [0.777, 0.805]** | **0.559** | **0.443** | **0.1330** | 0.0104 |
| champion + Platt calibration | 0.791 | 0.559 | 0.443 | 0.1330 | 0.0105 |
| logistic with balanced class weights | 0.781 | 0.551 | 0.433 | 0.1843 | 0.2186 |

Selection happened on the validation split only: best validation AUC 0.785 (boosted), bootstrap SE 0.0072, and no
simpler model came within one SE, so the boosted model stayed. The balanced-weight row is there on purpose. Reweighting
for the 3.5:1 imbalance bought nothing in ranking (0.781 vs 0.780) and doubled the mean predicted PD to 0.44, which
would wreck any cost calculation built on it. I handle the imbalance in the decision threshold instead.

![ROC and precision-recall](assets/roc_pr.png)

Calibration barely moved anything. Fitted on out-of-fold training scores and compared on validation, Platt, beta,
isotonic and Venn-ABERS all landed between ECE 0.0115 and 0.0128 against 0.0117 uncalibrated. Platt was kept on Brier
(tied with beta). Venn-ABERS bands are narrow at this sample size: median width 0.0013, 95th percentile 0.0103.

![Calibration](assets/calibration.png)

### What each decision policy costs on the test split

| policy | declined | recall | precision | false-positive rate | cost (NT$) |
|---|---|---|---|---|---|
| approve everyone | 0.0% | 0.0% | - | 0.0% | 14,625,218 |
| delay rule, cost-chosen cutoff (0.25) | 26.6% | 58.2% | 48.4% | 17.6% | 13,291,623 |
| champion, decline at PD >= 0.5 | 11.7% | 36.1% | 68.1% | 4.8% | 14,197,392 |
| champion, cost-chosen cutoff (0.27) | 25.2% | 58.6% | 51.5% | 15.7% | 12,925,369 |
| delay rule + account-level economics | 33.2% | 38.4% | 25.6% | 31.7% | 6,520,527 |
| logistic + account-level economics | 28.7% | 35.6% | 27.5% | 26.7% | 6,656,042 |
| **champion + account-level economics (chosen)** | **32.5%** | **42.8%** | **29.2%** | **29.5%** | **6,278,475** |

The chosen policy saves NT$8.35M against approving everyone (95% CI NT$7.16M to NT$9.69M), about US$259k on 6,000
accounts or US$43k per 1,000 accounts at 32.2 NT$ per dollar. Against the delay rule with the same economics it saves
NT$0.24M, CI -NT$0.17M to NT$0.64M, so I would not claim the model beats the rule on money. Against the logistic model
with the same economics the saving is positive (CI NT$0.04M to NT$0.72M).

Recall and precision look worse for the account-level policies, and that is expected. They decline where the most
unused limit is at stake, not where the PD is highest, so they give up some defaulters with little room left on the
card and pick up good accounts with a lot of it.

![Cost by cutoff and policy](assets/cost_curve.png)

### Segment stability

The model never sees sex or marital status; both are kept for checks only. Calibration ratios (mean PD over observed
rate) sit between 0.94 and 1.12 in every segment with at least 200 accounts. One segment is flagged on ranking:
accounts with a limit of NT$50k or less, AUC 0.734 [0.708, 0.757] against 0.791 overall. Part of that is range
restriction, since the limit itself is one of the strongest signals and it barely varies inside that band.

The decline rate does differ by sex: 34.2% of women against 29.9% of men, with nearly identical PD calibration. The gap
comes through the exposure term (unused limit) rather than the PD, and it is exactly the kind of thing that needs a
review before a policy like this goes anywhere near a customer. The full table is in
[reports/segments.md](reports/segments.md).

![Segment AUC](assets/segments.png)

### Data quality

![Data-quality findings](assets/data_quality.png)

| check | result |
|---|---|
| rows x columns | 30,000 x 25, no nulls, no duplicate ids |
| identical accounts under different ids | 56 extra copies in 52 groups, 21 groups disagree on the label |
| undocumented codes | education 0/5/6 in 345 rows (1.15%), marriage 0 in 54 rows |
| September bill above the limit | 2,115 accounts |
| "paid in full" or "no use" status with an unpaid September bill and no payment | 1,298 accounts |
| status code 1 (one month late) | 3,688 in September, 28 in August, 0 in May and April |
| target | 6,636 defaults (22.12%), 3.52 good accounts per default |

The status-code pattern suggests the code book changed between months: "1" is used in September and almost nowhere
else, while "2" carries most early delinquency in the other months. I kept the codes as delay months (negative codes
become 0) and added counts of "no use" and "paid in full" months, rather than trusting the documentation.

### Monitoring replay

Nine scoring batches replayed from the test split go through the contract, then PSI against the validation reference.

| batch | status | what fired | score PSI | max feature PSI | mean PD | observed default rate |
|---|---|---|---|---|---|---|
| clean_1 to clean_6 | ok | nothing | 0.005 to 0.010 | 0.009 to 0.021 | 0.213 to 0.227 | 0.204 to 0.248 |
| shifted_population | alert | PSI log_limit 0.61 | 0.099 | 0.615 | 0.266 | 0.288 |
| undocumented_codes | warn | education codes above 2% | 0.011 | 0.009 | 0.210 | 0.218 |
| corrupted_fields | blocked | missing limit, age -1, education 9 | - | - | - | - |

Worth noticing: the shifted batch moves the score PSI to only 0.099, just under the warning line, while its default
rate jumps from about 0.22 to 0.29. Watching the score alone would have missed it; the feature PSI on the limit did not.

![Monitoring](assets/monitoring.png)

### What the model leans on

Shuffling each evidence group on the test split and measuring the AUC lost: recent late payments (0.061), September
delay (0.055), credit limit (0.032), utilisation (0.032), repayment ratio (0.008); age and education each 0.001.
99.85% of declined accounts get at least one plain-language reason, most often utilisation (1,153), late history (284)
and the September delay (267).

![Importance](assets/importance.png)

## How this work was run

I ran this the way I would run an assigned ticket, and the documents for each stage are in `docs/`:

1. Intake and acceptance criteria: [docs/intake.md](docs/intake.md), the problem, who decides what, and the testable
   conditions for calling this done.
2. Data discovery and contract: [docs/data_dictionary.md](docs/data_dictionary.md) and
   [docs/data_contract.md](docs/data_contract.md); the contract itself is code (`contract.py`) and runs on every load
   and every batch.
3. Baseline and plan: the delay lookup table went in first, and every other model has to beat it on validation.
4. Implementation: SQL views in DuckDB, scikit-learn pipelines, pinned requirements, tests on a synthetic book.
5. Validation: normal, boundary, invalid, missing and shifted inputs, all in `tests/` and the monitoring replay.
6. Release: [docs/release_notes.md](docs/release_notes.md) with rollback steps and alert thresholds.
7. Operate: [docs/runbook.md](docs/runbook.md) with an incident log, plus [STATUS.md](STATUS.md) as the weekly update.
   The model card and the business readout are [docs/model_card.md](docs/model_card.md) and
   [docs/business_readout.md](docs/business_readout.md).

For development setup and contribution checks, see [CONTRIBUTING.md](CONTRIBUTING.md). Citation details are in
[CITATION.cff](CITATION.cff).

## Architecture

```
  pinned GitHub commit (sha256-checked .xls)
            |
            v
  duecheck fetch --> data/raw/*.xls --xlrd--> DuckDB data/duecheck.duckdb
                                                |
            raw_accounts --01_staging.sql--> stg_accounts --02_clean.sql--> clean_accounts
                                                |                              |
                                     pointblank contract              03_features.sql
                                     (block / warn rules)                      |
                                                |                       account_features
                                                v                              |
                                  reports/contract.html,          grouped + stratified split
                                  reports/data_quality.md         (train 60 / valid 20 / test 20)
                                                                               |
            delay rule | logistic | tree | boosted  (all preprocessing inside sklearn pipelines)
                                                |
            one-SE choice on validation --> calibration on out-of-fold train scores
                                                |
            cost model (NT$ per account) --> cutoff vs account-level rule, picked on validation
                                                |
           test scorecard, segment table, reason codes, scoring bundle (joblib)
                                                |
            +-----------------------------------+----------------------------+
            |                                                                |
   monitoring replay (contract + PSI per batch)               FastHTML app: overview, score, monitor
   DuckDB table monitor_batches                               the same SQL views score one account
```

## Installation

Python 3.11 or newer (developed on 3.13).

```bash
git clone https://github.com/ranjithguggilla/duecheck.git
cd duecheck
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

## Usage

```bash
duecheck fetch          # clones the pinned commit into a temp dir, copies the .xls, checks sha256
duecheck run            # about 40 s: load, profile, contract, models, calibration, costs, segments, monitoring, charts
duecheck score --json '{"limit_bal": 50000, "sex_code": 2, "education_code": 2, "marriage_code": 2, "age": 26,
  "pay_sep": 2, "pay_aug": 2, "pay_jul": 0, "pay_jun": 0, "pay_may": 0, "pay_apr": 0,
  "bill_sep": 46800, "bill_aug": 45500, "bill_jul": 44100, "bill_jun": 41200, "bill_may": 39800, "bill_apr": 38000,
  "paid_sep": 0, "paid_aug": 1600, "paid_jul": 1500, "paid_jun": 1500, "paid_may": 1400, "paid_apr": 1400}'
duecheck app            # http://127.0.0.1:5001: overview, a scoring form with reasons, the monitoring table
```

That example account comes back with a 66.8% PD and the decision "approve". It is two months behind, but only NT$3,200
of its limit is left, so a freeze protects almost nothing while still costing the relationship. This is the
account-level pricing doing its job, and it is the first thing I would walk a reviewer through.

`duecheck run --bootstrap 200` gives a quicker pass. If the clone is not possible, download the workbook yourself
and run `duecheck fetch --from-file path/to/default_of_credit_card_clients.xls`; the checksum is still enforced.

## Configuration

`src/duecheck/config.py` holds everything a reviewer might want to change.

| setting | value | meaning |
|---|---|---|
| `Economics.roll_rate` | 0.35 | share of next-month defaults that end in charge-off |
| `Economics.lgd` | 0.75 | loss given charge-off on an unsecured card |
| `Economics.ccf` | 0.50 | share of the unused limit a defaulter draws if the line stays open |
| `Economics.margin_rate` | 0.08 | 12-month net margin on a good account's average balance |
| `Economics.attrition`, `lifetime_years` | 0.25, 3 | wrongly frozen customers who leave, and the years of margin lost |
| `Economics.relationship_value` | NT$1,500 | servicing and goodwill cost of each wrong freeze |
| `SplitConfig` | 60/20/20, seed 2005 | grouped by account fingerprint, stratified by the label |
| `BOOTSTRAP` | 1,000 | resamples for every interval |
| `DUECHECK_HOME` | `.` | where data/, artifacts/, assets/ and reports/ live |

Losses on balances already drawn happen whichever way the review goes, so they are not priced. A missed default costs
roll_rate x LGD x CCF x unused limit; a wrong freeze costs NT$1,500 plus the margin at risk. All of these are my
assumptions for a benchmark, written down so they can be argued with.

## Output structure

```
artifacts/metrics.json             every reported number
artifacts/scoring_bundle.joblib    model, calibrator, policy, reference values (gitignored, rebuilt by run)
assets/*.png                       seven charts used here
reports/data_quality.md            profile tables
reports/contract.html              pointblank validation report for the full load
reports/segments.md                segment table with flags
reports/monitoring.md              batch replay table
data/duecheck.duckdb               raw_accounts, views, split_assignment, monitor_batches, load_log (gitignored)
```

## Project structure

```
src/duecheck/
  config.py        paths, pinned source, economics, split settings
  fetch.py         pinned clone, single-file copy, checksum
  warehouse.py     DuckDB load, load log, SQL views, features for ad-hoc rows
  sql/             01_staging.sql, 02_clean.sql, 03_features.sql
  profile.py       data-quality profile
  contract.py      pointblank contract with block and warn rules
  splits.py        grouped, stratified split and crossing checks
  models.py        delay rule, logistic, tree, boosted; clipper fitted on train only
  calibration.py   out-of-fold scores, Platt / isotonic / beta / Venn-ABERS
  costs.py         per-account prices, cutoff search, account-level rule
  metrics.py       AUC, PR-AUC, KS, Brier, ECE, PSI, paired bootstrap
  segments.py      segment table and flags
  service.py       scoring bundle, reasons, contract-gated scoring
  monitor.py       batch replay and PSI alerts
  charts.py        matplotlib charts
  app.py           FastHTML pages
  pipeline.py      the end-to-end run
  cli.py           duecheck fetch | run | score | app
tests/             43 tests on a synthetic book, about 30 s
docs/              intake, data dictionary, contract, model card, readout, release notes, runbook
STATUS.md          weekly update
```

## Technical details

- **No fitted step outside the training rows.** Feature SQL is row-wise only (ratios, counts, caps), so running it on
  all 30,000 rows leaks nothing. Clipping quantiles, scaling and encoding live inside the scikit-learn pipelines. A
  test perturbs the non-training rows and checks the scaler did not move.
- **Duplicates stay on one side.** A plain random 60/20/20 split would have spread 25 duplicate groups across splits;
  the grouped split leaves 0. Default rates land at 22.12 / 22.13 / 22.12%.
- **Shuffled-label check.** Ten logistic fits on permuted training labels average 0.488 test AUC (range 0.368 to
  0.599). The range is wide because a heavily regularised fit follows whatever correlated direction the noise picks,
  which is why I stopped trusting a single permutation for this check.
- **Model choice.** Simplest model within one bootstrap SE of the best validation AUC, order: delay rule, logistic,
  tree, boosted. Test intervals are paired, so differences reuse the same resamples.
- **Calibration** is fitted on five-fold out-of-fold training scores so validation stays clean for choosing the
  cutoff.
- **Decisions.** The cutoff is the lowest-cost point on a 0.02 to 0.95 grid on validation. The account-level rule
  declines when PD x loss > k x (1 - PD) x cost of a wrong freeze, with k = 0.87 picked on validation to soak up
  leftover miscalibration. It cost NT$6.16M on validation against NT$11.70M for the best cutoff, so it was chosen.
- **Reasons** are model-agnostic: each evidence group (September delay, late history, utilisation, repayment, limit,
  card activity, age, education) is reset to the training median and the drop in PD is the reason's weight. Up to
  four risk-raising reasons are returned.
- **Training and scoring share one feature path.** A scoring request is checked against the contract, then run
  through the same three SQL files in an in-memory DuckDB. A test scores one account alone and compares it with the
  warehouse row.
- **SQL is linted** with sqlfluff (DuckDB dialect) as part of the test suite.

## Testing

```bash
ruff check . && ruff format --check .
pytest -q
```

43 tests run on a synthetic 8,006-account book with planted duplicates and undocumented codes, so CI never needs the
real file. They cover the warehouse views and single-row parity, the profile finding planted quirks, every block and
warn rule of the contract, split grouping and stratification, metric known values, that preprocessing learns from
training rows only, every candidate and calibrator, the cost formulas, the full pipeline outputs, the monitoring
statuses, scoring with missing and garbage inputs, the app routes, and the SQL lint. CI runs lint and tests on every
push and pull request; on `main` it also fetches the data, runs the pipeline and uploads the model bundle and report.

## Dataset

Yeh, I. C., and Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of
probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480. UCI Machine
Learning Repository, [default of credit card clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
CC BY 4.0. The workbook is fetched from a public GitHub copy pinned to commit `974f903`
(github.com/robertofranceschi/Default-Credit-Card-Prediction) and checked against its SHA-256. The data describe one
Taiwanese issuer's cardholders in 2005, after a period of heavy card lending; the 22% default rate is far above a
normal book, so the numbers here do not transfer to any other population.

## License

MIT, see [LICENSE](LICENSE).

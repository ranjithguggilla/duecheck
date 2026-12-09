# Model card: duecheck 0.1.0

## What it is

A gradient-boosted tree (scikit-learn HistGradientBoostingClassifier, early stopping, 15 leaves) with Platt calibration
fitted on out-of-fold training scores, wrapped in an account-level decision rule. It outputs the probability that a
card account misses next month's payment, a decision (leave open / freeze unused limit) and up to four reasons.

## Intended use

A benchmark and a teaching baseline for line-review scoring. Not for decisions about real people. The data are one
issuer's accounts from 2005 with a 22% default rate.

## Data

UCI default of credit card clients, 30,000 accounts. Grouped, stratified split: 17,999 train, 6,001 validation,
6,000 test. Sex and marital status are excluded from the inputs.

## Performance (test)

| measure | value |
|---|---|
| ROC-AUC | 0.791 [0.777, 0.805] |
| PR-AUC | 0.559 (base rate 0.221) |
| KS | 0.443 |
| Brier / ECE | 0.1330 / 0.0105 |
| decline rate / recall / precision / FPR (chosen policy) | 32.5% / 42.8% / 29.2% / 29.5% |
| cost vs approving everyone | NT$6.28M vs NT$14.63M on 6,000 accounts |

## Limits and caveats

- The decision economics are my assumptions (roll rate 0.35, LGD 0.75, CCF 0.5, margin 8%, attrition 25% over three
  years, NT$1,500 per wrong freeze). Change them and the policy changes; the code makes that a one-line edit.
- Against the simple delay lookup table with the same economics the model's saving is NT$0.24M with an interval that
  crosses zero. On money, the model has not been shown to beat the rule.
- Ranking is weaker for limits of NT$50k or less (AUC 0.734).
- Decline rates differ by sex (34.2% women, 29.9% men) through the exposure term, with PD calibration equal across
  both. That gap needs review before any similar policy is used.
- No time-based validation is possible on a single snapshot. Stability over time is untested.
- Undocumented codes are tolerated; a batch with more than 2% of them is flagged.

## Monitoring

Contract on every batch; PSI on the score and six inputs against validation; warn at 0.10, alert at 0.25. See
`docs/runbook.md`.

# Business readout

**Question.** Before next month's statement, which card lines should be frozen and contacted early?

**Answer in one line.** Pricing each account by the limit it could still draw matters more than which model scores it:
with that pricing, freezing about a third of lines cuts the avoidable loss on the test accounts from NT$14.63M to
NT$6.28M, and a simple delay lookup table gets almost all of the way there (NT$6.52M).

**What was measured (6,000 held-out accounts).**

| policy | lines frozen | cost (NT$) | saving vs doing nothing |
|---|---|---|---|
| do nothing | 0% | 14.63M | - |
| freeze when PD >= 0.5 | 11.7% | 14.20M | 0.43M |
| freeze at the cost-chosen cutoff (PD >= 0.27) | 25.2% | 12.93M | 1.70M |
| delay table + per-account pricing | 33.2% | 6.52M | 8.10M |
| model + per-account pricing (recommended) | 32.5% | 6.28M | 8.35M (95% CI 7.16M to 9.69M) |

In dollars at 32.2 NT$ per US$: about US$259k on these 6,000 accounts, or US$43k per 1,000 accounts reviewed.

**Assumptions** (all in `config.py`): 35% of next-month defaults are charged off, 75% of the exposure is lost, a
defaulter draws half of any unused limit left open; a wrongly frozen good customer costs NT$1,500 in servicing and
goodwill plus 8% margin on their balance, with a quarter of them leaving and taking three years of margin with them.
These are benchmark assumptions, not measured values.

**What this is not.** It is a prediction-based estimate. Freezing a line may change how a customer behaves, and only a
randomised holdout (freeze half of the flagged accounts, leave half alone) would measure the real effect.

**Risks.** The decline rate differs by sex by 4.3 points through exposure, not PD. Low-limit accounts are ranked less
well. The data are from 2005.

**Recommendation.** Use the per-account pricing whatever model sits under it. Keep the boosted model as champion for
its better ranking, keep the delay table as the fallback, and run a holdout before trusting the money figure.

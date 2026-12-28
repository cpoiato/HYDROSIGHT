# HYDROSIGHT temporal shift study · 2026-12-28

Keep the incumbent parameters and promotion gates unchanged. Investigate sectors
with sparse break history before launching a wider search. The measured input
shift is credible. Neither concept drift nor a durable change in model quality
is established.

## What changed

The common feature panel has 306,952 sector-months and 22 predictors.
Its MD5 is `5b4a45923e9255f0da076dd48f6fef4e`, matching the DVC lock.
The comparison uses the same Linux x86-64 CPU environment for both windows
(Python 3.12.16, scikit-learn 1.8.0, XGBoost CPU 3.4.1, NumPy 2.3.5,
pandas 2.2.3). These are controlled refits, separate from the original
[notebook and Mac results](operational-metric-audit.md).

Three expanding-window fits per period use a five-month gap before each
12-month validation fold. Each month, 252 of 2,516 sectors are selected.
Recall is the mean of the three fold ratios. Each positive is a sector-month
with a break in the six-month target window. One physical event can contribute
to several labels.

| Metric | Aug 2020 – Jul 2023 | Mar 2023 – Feb 2026 | Change |
| --- | ---: | ---: | ---: |
| XGB E16 recall | 41.228% | 39.741% | −1.487 pp |
| RF E13 recall | 40.296% | 41.184% | +0.888 pp |
| Positive labels | 2,816 / 90,576 | 2,615 / 90,576 | −0.222 pp |
| Mean breaks in prior 60 months | 0.4648 | 0.3975 | −14.5% |
| Mean neighboring breaks in prior 60 months | 3.6386 | 3.1119 | −14.5% |
| Rows with no prior 60-month breaks | 77.06% | 79.69% | +2.63 pp |
| Share of positives in that group | 869 / 2,816 | 950 / 2,615 | +5.47 pp |

The last two percentages pool rows. Paired 2.5 km spatial block bootstrap
95% intervals are +1.67 to +3.70 pp and +0.32 to +10.39 pp respectively.
For prevalence the interval spans −0.56 to +0.12 pp. Diameter distribution
is unchanged. Weather is counted once per month. Mean 30-day precipitation
increased from 29.99 to 37.19 mm. These distribution changes do not establish
a change in the conditional target mechanism. Source coverage is provisional.

## Why the directions differ

Neither incumbent selected a single sector-month with zero breaks in the
preceding five years in either controlled window. Both models lost exposure
to high-recurrence cases. The RF recovered more cases with one prior break.

| Prior 60-month breaks | XGB earlier → current recall | RF earlier → current recall |
| --- | ---: | ---: |
| 0 | 0 → 0% | 0 → 0% |
| 1 | 12.36 → 17.38% | 17.37 → 36.52% |
| 2–3 | 82.19 → 90.63% | 76.84 → 79.52% |
| 4+ | 95.12 → 96.80% | 90.94 → 93.49% |

Weight each positive by the reciprocal of its fold's positive count and
give each fold equal weight. Holding earlier group recall fixed, the new
mix costs XGB 5.21 pp and RF 4.94 pp. At current group weights, better
within-group capture adds 3.72 pp and 5.82 pp respectively. This accounts
for the controlled changes arithmetically. It cannot assign causality.

Removing both neighbor features reduces current RF recall from 41.18% to
38.97%, and its one-break-group recall from 36.52% to 15.38%. Removing
diameter reduces XGB recall from 39.74% to 39.60%. An exploratory swap
of diameter for both neighbor features with XGB parameters fixed gives
40.88% overall and 34.51% for the one-break group. The swap's paired
95% interval is −1.96 to +4.33 pp. This is an exploratory comparison,
not a new approved candidate. Changing columns also changes feature sampling.

## Retuning pilot

The local search includes the incumbent among nine XGB and five RF settings.
Each outer fold chooses the best mean recall on the last two fully mature
12-month inner windows, purging five months before each evaluation. Ties
favor the earliest configuration. The six outer evaluations use refitted
winners. Frozen parameters and feature choices were informed by Notebook 13,
which overlaps part of the first outer fold. Results are retrospective.

| Model | Current settings | Inner-selected settings | Mean change and paired 95% interval |
| --- | ---: | ---: | ---: |
| XGB | 39.741% | 40.090% | +0.350 pp [−0.068, +0.867] |
| RF | 41.184% | 40.520% | −0.665 pp [−2.751, +1.548] |

The XGB winners used reg_lambda=5 then subsample=1.0 twice. Their fold recalls
were 37.71%, 41.50% and 41.06%. The first still fails the 40% stability gate.
RF selected max_features=sqrt three times and lost ground in two folds.
The pilot does not establish that an exhaustive search would fail.

## Uncertainty and reproduction

Two thousand paired sector bootstrap draws retain all months and fixed
rankings per sector. The 95% intervals for temporal recall changes span
−6.70 to +4.08 pp for XGB and −4.70 to +6.80 pp for RF. Using March 2020
through February 2023 instead removes the five shared reference months.
Earlier recalls become 40.50% and 39.72%, preserving both directions.
Adjacent six-month outcome windows can still overlap. Intervals condition
on these months and fits. They exclude future temporal shocks and refit
uncertainty. Evaluate future mature observations before any promotion.

Run from the repository root in the training environment with fresh output
directories outside the repository. The study never writes pipeline artifacts.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=$(mktemp -d)
python scripts/diagnose_temporal_shift.py "$study/run"
python scripts/diagnose_temporal_shift.py "$study/controls" --controls
python scripts/summarize_temporal_shift.py "$study/run" "$study/controls"
```

The run folder contains scores.csv and selection.csv. Trial IDs use the
zero-based order in TRIALS. Saved rankings are local diagnostics only.

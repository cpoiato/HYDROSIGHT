# Operational evidence and Notebook 13 reconciliation

## Decision on 2026-12-28

Keep production approval disabled. Both operational runs rank RF E13 first.
Its paired gain interval crosses zero and observation coverage is provisional.
Do not select a model using the historical holdout or replace any prior result.

All values are Recall@Top10% in percent. The budget is 252 of 2,516 sectors
per reference month. Rank by descending score, then ascending sector ID.
Compute captured positives divided by positives within each fold and take
the unweighted mean of the three fold recalls. The holdout is a single pool.

| Evidence | Reference months inclusive | XGB E16 | RF E13 |
| --- | --- | ---: | ---: |
| Notebook 13 search winners | Aug 2020 – Jul 2023 | 42.0806 | 40.5040 |
| Frozen historical holdout | Jan 2024 – Jul 2025 | 41.9214 | 41.9214 |
| Original operational CV (Mac) | Mar 2023 – Feb 2026 | 39.3874 | 41.4063 |
| Independent operational CV (Linux) | Mar 2023 – Feb 2026 | 39.7406 | 41.1841 |

The search metric is used to choose hyperparameters. It is optimistic as
an estimate of future performance. Operational CV refits on expanding
training histories and overlaps the historical holdout. It is not an
independent second holdout. The six-month horizon and five-month gap remain
unchanged. Each operational fold starts in March, each search fold in August.

| XGB E16 | Fold 1 | Fold 2 | Fold 3 |
| --- | ---: | ---: | ---: |
| Saved search (CUDA) | 40.4995 | 41.1828 | 44.5596 |
| CPU control, search dates | 40.3909 | 39.3548 | 43.9378 |
| Original operational | 36.4496 | 40.2323 | 41.4804 |
| Linux operational | 37.0798 | 41.4995 | 40.6425 |

## Evidence and limits

- The search signature was `b5e19af74c0556260115a4ed2be1954f5cbf8284b7dca2361169bb4eaa067e43`.
  The shared panel and per-fold row hashes passed. Recomputed recalls from
  the cached probabilities matched the search metadata. Both winners'
  searched parameters matched the frozen operational values.
- The hash-verified historical parity files reproduce 576 captured
  positives out of 1,374 for each model. All 47,804 XGB scores matched
  exactly across historical and canonical inputs. No holdout refit was used.
- Original execution `e430459c1a4c41f88297ca25e0b508278dca55d703ba7bb82a936729da07eeb9`
  is represented by the previous execution log and reported selection values.
  The seven original files were local to the Mac. Their per-row scores and
  exact runtime could not be inspected here.
- Independent execution `3ecca901331537346530646f18dabf2fda37c079465ab476275e5487f8a28d57`
  used Linux x86_64, Python 3.12.16, XGBoost 3.4.1 CPU, scikit-learn 1.8.0,
  pandas 2.2.3 and NumPy 2.3.5. The features and monthly history matched
  the DVC lock digests. The model validation report was rebuilt from those
  inputs and acquisition metadata, without unrelated geographic checks.
  All 306,952 targets matched the history after aligning timestamp units.
- On the original search dates the CPU control produced 41.2278% on
  the notebook panel, on the aligned canonical rows and in canonical order.
  Small feature rounding differences had no observed effect on this score.
  Moving to the operational calendar in that environment reduced recall
  by 1.4873 percentage points. The search used CUDA and a different runtime.
  Hardware alone cannot be identified as the cause.
- Switching to scikit-learn 1.10.0 and pandas 3.0.3 reproduced all three
  original RF folds. XGB remained at 39.7406%, including a further control
  with scikit-learn 1.9.1, pandas 3.1.0 and NumPy 2.5.5. The residual XGB difference
  of +0.3532 points versus the Mac remains unresolved. Compare each original
  fold's scores and provenance before claiming cross-platform equivalence.

## Read-only audit

Run from the repository root in the training environment. Supply the
existing shared search directory containing development.parquet, XGB_E16.npz
and RF_E13.npz. The optional historical directory contains validation_manifest.json,
prediction_parity.parquet and both historical_metrics.parquet and canonical_metrics.parquet.

```bash
PYTHONPATH=src python -m hydrosight.modeling.metric_audit \
  --notebook "$NB13_SHARED" --holdout "$HISTORICAL_EVIDENCE"
```

Omit either optional flag to skip that comparison. The default bundle is
data/pipeline/operational_training. The audit verifies its identity,
recalculates ML rankings and fold metrics, and checks the recorded decision.
It does not train, modify the DVC lock or contact MLflow.

## Explicit MLflow publication

Use the isolated tracking environment with MLFLOW_TRACKING_URI configured.
After checking the local report, pass the independently reviewed execution ID.
For the original Mac evidence only:

```bash
.venv-mlflow/bin/python src/hydrosight/modeling/publish_reviewed.py \
  --verified-execution-id e430459c1a4c41f88297ca25e0b508278dca55d703ba7bb82a936729da07eeb9
```

A different local identity fails before publication. The command reuses the
existing publisher, then reads the run, checks metrics and tags, downloads
the seven evidence files temporarily and verifies their content hashes.
A readback failure requires review of the existing run. Never delete or
duplicate it to bypass a failure. Use a single publisher. This command
does not register a model, approve production or generate a forecast.

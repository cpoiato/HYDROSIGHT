# Model evaluation in notebooks 09–13

Use the pinned package after the Colab checkout. Leave estimator definitions,
fit_or_load, predict and predict_proba in the notebook. Keep each probability
vector in the original validation row order. Use the same folds throughout.

## One model

```python
from hydrosight import modeling as model

rfc_ap = model.calculate_average_precision(y_val, rfc_proba)
df_rfc_result = model.prepare_prediction_results(df_val, rfc_proba)
df_top10 = model.select_top_sectors(df_rfc_result)
recall_top10 = model.calculate_recall_top10(df_rfc_result, df_top10)
```

The selection contains the first 252 of 2,516 sectors per month, ordered by
descending score and then ascending cell ID. Recall pools the positive
sector-months across the entire fold. A fold without positives has undefined
recall (NaN). Precision and F1 are available with the same two arguments via
`calculate_precision_top10` and `calculate_f1_top10`. All three return fractions
keyed by fold. Pass `verbose=False` to suppress printing.

## Compare ranking and classification

```python
metrics = model.calculate_ranking_metrics(df_rfc_result, "Initial RF")
display(metrics.round(2))
display(model.calculate_monthly_metrics(df_rfc_result).round(2))
display(model.calculate_classification_metrics(y_val, rfc_pred).round(2))
model.plot_confusion_matrices(metrics, "Initial RF")
model.plot_classification_matrices(y_val, rfc_pred, "Initial RF")
model.plot_precision_recall(df_rfc_result, "Initial RF", metrics)
model.plot_cumulative_gains(df_rfc_result, "Initial RF")
```

Columns ending in `_pct` use 0–100. The ranking table contains AP across all
scores, plus counts and rates for the monthly cutoff. Classification uses
the model's predicted labels. For a comparison of mean fractions use
`summarize_model_metrics(y_val, rfc_pred, rfc_proba, recall_top10)`.

## Inspect model behavior

```python
display(model.probability_diagnostics(y_val, rfc_proba))
display(model.history_diagnostics(df_val))
display(model.tie_diagnostics(df_rfc_result))
gains = model.calculate_cumulative_gains(df_rfc_result[1], [0.05, 0.10, 0.20])
```

For feature experiments use `calculate_selection_overlap(df_top10, other_top10)`
to measure retained sector-months. Use `calculate_permutation_importance(rfc, x_val, y_val)`
to measure validation AP losses without refitting. This can take several minutes.

## Count physical breaks

Load the two versioned inputs before running this section. The raw source
file requires the preprocessed water breaks artifact as well as break history.

```python
pipeline = ROOT_DIR / "data/pipeline"
history = model.load_break_history(pipeline / "break_history/breaks_by_sector_month.csv")
source_dates = model.load_source_dates(pipeline / "preprocessed/water_breaks.jsonl")
annual = model.calculate_annual_capture(df_rfc_result, history, source_dates, "Initial RF")
display(annual)
```

Annual capture uses January and July to avoid double counting. Its denominator
is the observed break count in the grid. Events outside the grid are reported
separately. All official validation months are required.

## Compare against the four baselines

```python
df_scores = model.build_baseline_scores(df_val, history)
validation, scores = model.build_evaluation_inputs(df_val, df_scores, {"Initial RF": rfc_proba})
ranked, monthly, folds_summary, annual = model.evaluate_candidates(
    validation, scores, history, source_dates
)
display(model.build_performance_summary(folds_summary, annual))
display(model.evaluate_acceptance_criteria(annual))
```

Add more named probability dictionaries to the same comparison. Only the
full comparison computes gains against the strongest annual baseline.

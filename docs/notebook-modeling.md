# Calgary development protocol · Notebooks 09–13

The [project specification](https://cpoiato.atlassian.net/wiki/pages/viewpage.action?pageId=9797635) and [validation protocol](https://cpoiato.atlassian.net/wiki/pages/viewpage.action?pageId=5963818) define a development target of **mean Recall@Top10% ≥ 40%**. Use three August–July folds from August 2020 through July 2023. Leave a five-month gap before each validation window. Keep 2024–2025 for final testing and 2026 in reserve.

Use `model.development_comparison(df_universal_fold)` to show each fold, the arithmetic mean and the differences from B02 and the target in percentage points. Rank configurations by the unrounded mean. Keep the first sampled configuration on ties. Annual physical break capture from January and July lists and Average Precision are descriptive. Neither determines acceptance.

Saved outputs in Notebooks 11–13 document earlier experiments. Search results obtained with Average Precision require a new ranking before model selection. Rerun from a fresh runtime after merging the pinned revision. A cache miss during an enabled search can trigger training.

## Notebook 09 setup

Start a clean Colab runtime after the notebook and its pinned modeling revision are on main. Use the GitHub and R2 read secrets requested in the bootstrap. Mount only a trusted Drive account. The first execution trains models. The notebook can reuse matching fits in the dedicated nb09_monthly_recall_v1 subfolder of the V1 model cache. No existing experiment folders need to be deleted.

## Monthly priority lists

Use the same development folds and sector order for B02 (the previous twelve months of breaks), the initial forest and each sampled forest. For each reference month, sort scores in descending order and resolve ties in ascending sector ID order. Keep 252 of the 2,516 sectors. A positive observation is a sector-month with at least one recorded break in its six-month window.

```python
df_rfc_result = model.prepare_prediction_results(df_val, rfc_proba)
df_top10 = model.select_top_sectors(df_rfc_result)
recall_top10 = model.calculate_recall_top10(df_rfc_result, df_top10)
mean_recall = model.mean_recall_top10(recall_top10)
```

Divide selected positives by all positives in each fold. Use the unweighted mean of the three fold fractions to choose the best sampled configuration. The first sampled configuration wins a tie. An undefined fold stops selection. Compare the result with the initial forest, B02 and the experimental 40% target. Inspect each fold before interpreting the mean.

## Class predictions

```python
metrics = model.calculate_classification_metrics(y_val, rfc_pred)
display(metrics.round(2))
model.plot_classification_matrices(y_val, rfc_pred, "Initial Random Forest")
```

Precision, recall and F1 use predicted binary classes. Columns ending in _pct are percentages. B02 supplies a ranking only. The model selection estimates describe development data, not future test performance. Keep 2024–2025 and reserve data out of the search.

## Reproduction

Record the notebook commit, printed data revision, pinned modeling revision, package versions, search seed, sampled parameters and comparison tables with the experiment. The automated test uses a small search on a synthetic fixture. Real results require the versioned Calgary artifacts.

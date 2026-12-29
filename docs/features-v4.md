# V4 break history

The data pipeline runs feature_engineering_v4 after feature_engineering.
Run `dvc repro feature_engineering_v4` with the reviewed inputs available.
The existing publication workflow pushes the new output to R2 and proposes the
generated lock for review. After that review, retrieve it with
`dvc pull data/pipeline/feature_engineering_v4`.

V4 preserves sector-month keys, labels, weather, local counts and neighboring
counts from the original panel. It excludes the inventory diameter and adds
two disjoint local counts, months 61–120 and 121–192 before each forecast.
The earliest permitted break month is January 2000. The first forecast is
January 2016. The forecast month never enters any of these counts.

Use the development loader before tuning. The full artifact also contains
later dates and must not be passed directly to the development search.

```python
from hydrosight.modeling import data_preparation as data

panel = data.load_development_data("data/pipeline/feature_engineering_v4/features.parquet")
folds = data.prepare_temporal_folds(panel, version="V4")
features = data.v4_predictors(panel, "Logistic Regression")
```

Pass the selected list to training as `features=features`. Logistic Regression
uses 22 predictors over ten years. CatBoost and Explainable Boosting Machine
use all 23 over sixteen years. Keep the frozen Random Forest on its original
21 predictors. V4 does not switch the operational model or alter previous
notebook snapshots.

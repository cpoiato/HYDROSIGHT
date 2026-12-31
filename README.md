# HYDROSIGHT
Predictive Insights into Water Infrastructure Risks

The [development protocol](docs/notebook-modeling.md) compares mean Recall@Top10% across three temporal folds with B02 and a 40% target.

## Data sources and licensing

The HYDROSIGHT source code is licensed under the [MIT License](LICENSE).
The datasets collected from the City of Calgary and Environment and Climate Change Canada (ECCC) are **not relicensed under MIT**: their respective source licences and attribution/redistribution conditions continue to apply.

Consult [Data sources, licences and attribution](docs/DATA_LICENSES.md) before distributing raw data, derived datasets or data-bearing exports. The historical ECCC climate archive has source-specific redistribution conditions. HYDROSIGHT is an independent project and is not endorsed by the City of Calgary or ECCC.

The end-to-end course demonstration is documented in
[docs/course-demonstration.md](docs/course-demonstration.md). It covers the
locked Mac/Docker environment, Colab, DVC, the reviewed CatBoost artifact,
disposable MLflow/PostgreSQL, isolated prediction, CI checks and six-month
performance review. Drift measurement is outside this closeout scope.

## Candidate dependency environment

For phase 7.1 development, use the Docker candidate via [the candidate environment guide](docs/candidate-environment.md). PyCharm and notebooks 01–14 use the locked candidate environment; the approved historical image and original notebook backups remain available for historical reproduction.

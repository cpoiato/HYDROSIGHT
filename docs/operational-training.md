# HYDROSIGHT — Step 4.7: operational comparison, selection and tracking

Base: local commit `37a261f`, branch `feature/production-pipeline`.
This change introduces an explicit operational CV entry point, not a DVC
stage, a final holdout experiment, or a deployment. The EDA notebooks and
historical MLflow runs/registered models remain untouched.

The standalone workflow below remains supported. For DVC-managed evidence, see
[Step 4.8](operational-dvc.md).

## Architecture and contracts

1. Read the canonical `features.parquet` and `validation_report.json` from
   feature engineering, and monthly physical break counts from break history.
   Use `data_preparation.load_operational_data` and its existing validated
   observation cutoff, dynamic population and three purged temporal folds.
2. Call `training.compare_operational_candidates` exactly once. It builds
   fresh XGB E16 (20 ordered predictors) and RF E13 (21), uses the frozen
   hyperparameters in `config.py`, and fits six CV estimators via
   `fit_estimator`, with no Colab cache, search or final refit.
3. Reuse the existing eight-candidate evaluation: six statistical rules
   B01–B06, both ML candidates, identical monthly budget and deterministic
   score/sector ranking, mean fold recall and paired sector bootstrap.
   The statistical reference is the best of the six rules, not the best ML
   candidate. The paired confidence interval compares fixed ranked outcomes
   against that observed reference; it is not an independent confirmation
   or uncertainty for a new tuning procedure.
4. Apply the selection policy to existing fold and summary metrics; no second
   evaluation or bootstrap. A malformed/incomplete comparison is rejected.
5. Save the evidence locally, then optionally publish the verified bundle
   with the existing `Tracking` client in a separate explicit command.

## Selection policy

All five conditions are required simultaneously for each ML candidate:

| Gate | Condition |
|---|---|
| Mean recall | Mean of the three Recall@Top10% values >= 40% |
| Positive gain | Mean recall minus observed best statistical reference > 0 percentage points |
| Fold stability | Recall@Top10% >= 40% in every fold |
| Positive paired interval | Lower bound of paired 95% gain CI > 0 percentage points |
| Coverage | Authoritative target observation coverage is confirmed |

Thresholds live in `config.OPERATIONAL_ELIGIBILITY`. Recall is expressed
in percent; gains in percentage points. No rounding is applied before
gate checks. When multiple models pass, choose the highest mean recall,
then candidate name ascending for exact ties, consistent with existing
evaluation ordering. Retain best observed candidate, best observed ML,
best statistical reference, gate decisions and eligible candidate separately.
If no model passes, the eligible candidate is null; the statistical ranking
is still reported. Eligibility never sets production approval to true.

The current authoritative calendar intentionally accepts only provisional
coverage, as the conservative cutoff is not proof of complete observation.
The selection function supports confirmed coverage for a future approved
data contract, but this step cannot create or certify it. Do not edit the
report to bypass this gate.

### Expected interpretation of previously observed results

These are the user's recorded step 4.6.2 results, not newly executed training
or hardcoded production inputs:

| Candidate | Mean recall (%) | Gain vs B01 (pp) | Paired gain 95% CI (pp) |
|---|---:|---:|---:|
| RF E13 | 41.4063 | +1.1556 | [-3.0631, 5.8119] |
| B01 | 40.2507 | 0 | [0, 0] |
| XGB E16 | 39.3874 | -0.8632 | [-5.2454, 3.3964] |

RF E13: mean, point gain and all folds pass; CI and coverage fail.
XGB E16: all five gates fail. No eligible candidate; no production approval.
The previous notebook holdout tied at 41.921397% for both original models.
That is historical evidence, not the above operational CV result. The
operational period overlaps the historical holdout and cannot be presented
as a new independent test. Neither original registered model is overwritten.

## Evidence and reproducibility

Prepare creates a new directory **outside** the Git checkout. It refuses to
overwrite an existing directory and uses a local filesystem lock. It records
the four canonical input SHA-256 digests (including DVC lock), source module
and dependency declaration digests, current Git commit and dirty flag,
runtime Python/platform/package versions, ordered predictors and parameters,
rule definitions, calendar, CV, ranking budget, bootstrap seed/replicates.
Input and source identities are rechecked after comparison. It writes:

- `ranked.parquet`, `monthly.parquet`: ranked outcomes and monthly metrics.
- `folds.json`, `comparison.json`: full unrounded fold and summary metrics.
- `selection.json`: five-gate decisions; production approval is always false.
- `provenance.json`: lineage and execution configuration.
- `manifest.json`: artifact SHA-256 map and content-addressed execution ID.

A staging directory is verified before rename; a failed preparation does not
leave completed evidence. A successful preparation does not save fold models.
The hashes are integrity checks, not digital signatures. Keep the reviewed
bundle and execution ID in controlled storage. Identical transferred bundles
have identical IDs. Different reruns may have different identities due to
runtime, source or evidence differences; there is no promise of bitwise
identical fits on different environments.

## MLflow

The separate client environment can verify and publish using the direct
script without importing the scientific modeling package. Publication requires
the previously reviewed execution ID. It uses existing `tracking.py`:
get/create experiment, find import, run lifecycle, parameters, metrics and
artifacts. One comparison run in `HYDROSIGHT-operational-comparison` holds all
eight candidates, per-fold metrics at fold steps, model hyperparameters,
selection metadata and the verified evidence files. No registration, alias,
stage transition, or historical run alteration is performed.

Sequential re-publication of the same bundle returns the original FINISHED
run. A previous FAILED/RUNNING or inconsistent match stops for manual review.
A local file lock serializes invocations against the same directory. A
distributed atomic uniqueness constraint is not provided by the existing
MLflow client; concurrent publishing from different paths/hosts is unsupported.
The local command validates the bundle before connecting and rechecks it
after upload. An interrupted publish must be investigated, not blindly retried.

## Consolidated local validation — execute now

From the repository root, using the existing training/development environment
and the ZIP in Downloads:

```bash
STEP47_DIR="$(mktemp -d)"

unzip -q "$HOME/Downloads/hydrosight_step_4_7.zip" -d "$STEP47_DIR" &&
test "$(git rev-parse --short=7 HEAD)" = "37a261f" &&
test "$(git branch --show-current)" = "feature/production-pipeline" &&
test -z "$(git status --porcelain)" &&
git apply --check "$STEP47_DIR/step_4_7.patch" &&
git apply "$STEP47_DIR/step_4_7.patch" &&
PYTHONPATH=src python -m pytest -q \
    tests/test_modeling_candidate_selection.py \
    tests/test_modeling_operational_run.py &&
python -m pytest -q &&
PYTHONPATH=src python -m hydrosight.modeling.operational --help &&
.venv-mlflow/bin/python src/hydrosight/modeling/operational.py --help &&
git diff --check &&
git status --short &&
dvc status
```

Tests use synthetic data and test-only mocks; they never fit a real operational
model or contact MLflow. The existing full test suite may fit small synthetic
test estimators. Expect 13 additional tests, with existing result counts
dependent on installed optional dependencies. DVC must remain up to date.
No commit, push or next-step implementation is part of this validation.

## Future operational execution — NOT authorized for this delivery

Only after review and explicit authorization, with a clean committed source
and validated DVC inputs, the operational comparison can be prepared once:

```bash
export HYDROSIGHT_OPERATIONAL_BUNDLE="$HOME/Documents/HYDROSIGHT-operational/$(date +%Y%m%d-%H%M%S)"
PYTHONPATH=src python -m hydrosight.modeling.operational prepare \
    --output-dir "$HYDROSIGHT_OPERATIONAL_BUNDLE" --device cpu
```

Inspect selection/provenance, verify the bundle without training, and record
the displayed execution ID independently:

```bash
.venv-mlflow/bin/python src/hydrosight/modeling/operational.py verify \
    --bundle "$HYDROSIGHT_OPERATIONAL_BUNDLE"
```

Only following explicit publication approval, with the existing local MLflow
service healthy and the reviewed digest supplied:

```bash
export MLFLOW_TRACKING_URI="http://127.0.0.1:5050"
export HYDROSIGHT_REVIEWED_EXECUTION_ID="<reviewed SHA-256 execution ID>"
.venv-mlflow/bin/python src/hydrosight/modeling/operational.py publish \
    --bundle "$HYDROSIGHT_OPERATIONAL_BUNDLE" \
    --verified-execution-id "$HYDROSIGHT_REVIEWED_EXECUTION_ID"
```

Repetition of publish does not fit estimators. The model/forecast DVC stages,
final production fit, registry approval and CI/CD integration are outside
step 4.7. Stop for validation before step 4.8.

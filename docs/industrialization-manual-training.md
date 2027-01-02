# Manual operational CatBoost — native bundle (HYD-28)

This is an implementation checkpoint, not a release instruction. Scientific
experimentation is closed. Do not execute Notebooks 13, 15 or 16, optimize
hyperparameters, or run the historical DVC operational-training stage for this
job. The first real operational fit is initiated **only by Christiano** after the
staging and registry workflow is complete. CI uses synthetic fixtures only.

## Input and output contract

Use a reviewed clean checkout, the locked Python 3.13.18 Docker image, the
approved source snapshots and the corresponding locally materialized data-only
DVC outputs. Missing or inconsistent inputs stop the job before fitting. The
readiness gate checks point-in-time source availability, source and grid identity,
canonical mature labels, the complete sector-month population and predictor
parity. Directly locked file dependencies are checked against DVC MD5 and size.
The native bundle records the Git revision, actual input SHA-256 digests, DVC
lock digest, grid version, source timestamps, environment and ordered feature
names/types. It does not read or write R2 or change the DVC lock or caches.

The fit uses the frozen CPU CatBoost configuration from the canonical model
configuration: 23 inventory-free V4 predictors, seed 42, 500 iterations, depth
5, learning rate 0.01, L2 1, Bayesian bootstrap, bagging temperature 0.5 and no
automatic class weights. One CPU thread is selected for reproducible execution.
No CV, search, experiment cache, reserved evaluation or model selection is used.

The 192-month break-history features and the trailing 192-month training
reference interval are distinct. Select only existing references with labels
mature through the common conservative observation cutoff. The first eligible
V4 reference cannot precede January 2016 because history starts in January
2000. Do not fabricate or pad early references; record the requested and
actual reference coverage. The current source report's coverage is provisional,
not a certification of historical completeness. The fit reports only in-sample
log loss and exact native reload parity, not generalization or release approval.

The native output is an atomic, new directory outside the Git checkout:
- `catboost.cbm`: native binary, original bytes retained;
- `manifest.json`: schema version, run ID, SHA-256, frozen configuration,
  ordered predictors and types, window, cutoff, readiness and environment,
  diagnostic scope and explicit non-approval.

The temporary work is private to the invocation. An incomplete or failed run
does not replace a previous bundle; competing runs cannot share a destination.
If interrupted before cleanup, inspect the reservation before selecting a
fresh destination. The checkout and data fingerprints are checked again after
fit before releasing the directory.

## Manual CLI and registry contract (not yet the final handoff)

The manual Docker entry point now preflights a specifically configured local
MLflow endpoint, prepares the immutable native bundle, registers its exact
version, and performs native readback staging. It stops after assignment of
`challenger`; it never sets `champion`, changes the active version, queues an
activation or generates a production prediction. Do not run it on real input
until the remaining activation, application storage, API and Mac wrapper gates
are complete.

The future wrapper must mount one private, persistent state directory outside
the clean checkout (shared by all invocations of the single local writer),
the reviewed materialized inputs, and a fresh output directory. Use the
explicit local MLflow endpoint reachable from that Docker network, backed by
its server-managed local artifact store. No cloud endpoint or credentials
are inferred. The Python entry point is:

```bash
python -m hydrosight.modeling.manual_training --manual-fit \
  --output /output/<new-run> --tracking-uri "$LOCAL_MLFLOW_URI" \
  --state-dir /operational-state
```

It checks the registry before the fit. The fit and staging commands share the
same frozen inputs, Git revision and DVC lock. After a failed staging call,
preserve the completed `catboost.cbm` and `manifest.json`; resume the same
bundle without fitting again:

```bash
python -m hydrosight.modeling.manual_training --resume-staging \
  --output /output/<same-run> --tracking-uri "$LOCAL_MLFLOW_URI" \
  --state-dir /operational-state
```

Do not delete a partial MLflow run or create a fresh fit to retry registration.
Resume with the same checkout and input bytes. Conflicting or corrupted
existing bytes are rejected rather than overwritten.

The registry name is `hydrosight-operational-catboost`, distinct from research
models. Run identity is derived from the immutable fit run ID. The existing
tracking and idempotent version helpers are reused. Exact CBM bytes, native
MLflow metadata and the manifest are stored under `model/`. Parameters,
training-only log loss, code/data provenance and artifact digests remain
associated with the exact run/version. No CSV, panel or predictions are uploaded.
The staging report is retained as `evidence/staging.json`, pinned by the
`hydrosight.staging` version tag. Staging reload scores are compared to the
verified native artifact on the selected mature training rows, not held-out
or prospective performance. Promotion approval is false throughout.

The returned report identifies the registry/version, fit and MLflow run IDs,
CBM and manifest SHA-256, staging result and current challenger status. A
replayed completed version does not displace a newer challenger. Interrupted
assignment is recoverable if unambiguous; ambiguous alias state fails closed.
The state-directory locks serialize the single configured Mac writer across
processes; multiple independent writer hosts are not supported by this
contract. Disable telemetry for the client and disposable integration.
Registration does not establish approval. Only the separate future detector
may act on a verified new manual `champion` assignment by Christiano; its
access-control, active-state, rollback and application-level checks are still
pending. No live registry operation was performed.

## Validation checkpoint

1 January 2027: previous native-fit hosted CI 53233337439 and push CI
53233332981 succeeded. 57 targeted local tests passed (Python 3.13.5,
CatBoost 1.2.10, MLflow 3.19.0). A disposable local HTTP MLflow server using
a test-only SQLite backend exercised synthetic native bundle registration,
interruption immediately before challenger assignment, recovery of the
same version, replay without duplicates, a later version, preservation
of the test champion, and rejection of changed remote CBM bytes. Exactly
two operational test runs and two versions were created across both fits'
identities. SQLite is only a disposable test backend, not an application
or operational registry recommendation. The test exposed an MLflow
models-URI resolver fallback to process-global registry configuration;
the implementation now resolves the exact version's artifact URI through
the explicit client and verifies it against the run before downloading.
Telemetry is disabled in the isolated test container. Hosted test coverage
has been extended to the existing internal-network disposable PostgreSQL
17 integration. Docker/PostgreSQL results for this revision are pending.
No real model fit, scientific evaluation, true scoring, activation or
production change was executed.

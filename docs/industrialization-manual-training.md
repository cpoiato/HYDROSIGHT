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

## Manual CLI contract (not yet the final handoff)

`python -m hydrosight.modeling.manual_training --manual-fit --output /output/<new-run>`
is the native-fit entry point in the locked Docker container. It rejects CI
and non-container execution, verifies the locked environment, and requires an
existing writable parent outside the checkout. The eventual Mac wrapper will
also prepare reviewed data, register an exact version, run staging, and assign
`challenger` on success. Do not run the native-only command as the first real
operational job before that wrapper is ready.

The registry step must consume the verified bytes and manifest without a refit.
It must not assign `champion`, enqueue production work or select a production
version. The separate deployment detector will observe only a new manual
`champion` alias assignment by Christiano and preserve the last functional
version. Registration, staging, promotion detector, application persistence
and API verification are subsequent packages. No production destination or
credentials are inferred.

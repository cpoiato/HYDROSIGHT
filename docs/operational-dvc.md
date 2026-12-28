# HYDROSIGHT — Step 4.8: operational training in DVC

Base: `195c667c7ab36d6f1e0ea1f59ac050625be64717` (reviewed GitHub main).
Step 4.7's `operational.py`, its five-gate policy, the eight-candidate
comparison and explicit publication interface are the implementation of record.
No notebook, historical model, source snapshot, target rule, calendar or
previous evidence is recreated or modified by this patch.

## Stage and entry point

The additional DVC stage is `operational_training`:

```text
preprocess -> break_history / spatial_relationships -> feature_engineering
break_history + feature_engineering -> operational_training
```

Its command is `PYTHONPATH=src python -m hydrosight.main operational-training`.
The application delegates once to `operational.prepare_operational_run` in
DVC-managed mode. Only the canonical output directory is allowed in that
mode: `data/pipeline/operational_training/`. It is committed to local DVC
cache, not Git, and its output has `push: false`. The sibling process lock is
ignored by Git and is not an evidence artifact. A direct application call
does not overwrite an existing bundle; DVC manages replacement of its output.

The three data dependencies are the features Parquet, validation report with
target observation metadata, and physical monthly break history. The explicit
source/dependency declaration list is checked against the DVC stage in tests.
There is no dependency on the self-updating `dvc.lock`. DVC itself records the
command and data/source dependency hashes in its lock. An input or code change
invalidates the stage; changes in an installed environment alone do not.

No estimator cache, randomized search, final full-data fit, serialized fold
model, network connection, MLflow registration or promotion is part of this
stage. The existing step 4.7 standalone prepare/verify/publish CLI is retained.
Publication, if later approved, remains a separate explicit command using the
reviewed execution ID; the DVC stage never calls it. Nothing here enables
automatic R2 upload of the evidence.

## Approved comparison and decision

The same XGB E16 (20 features), RF E13 (21 features), B01–B06, three purged
temporal folds, monthly selection budget, ordering rules and paired sector
bootstrap are reused, without a second implementation. All five gates are
unchanged:

1. Mean Recall@Top10% >= 40%.
2. Recall@Top10% >= 40% in every fold.
3. Mean gain versus the best statistical baseline > 0 percentage points.
4. Lower bound of paired 95% gain CI > 0 percentage points.
5. Authoritative observation coverage is confirmed.

An ineligible result is valid evidence, not a pipeline error. Even an eligible
candidate does not grant production approval. The current coverage is
provisional and must not be relabeled. The historical Notebook 13 results
are distinct from operational CV and are not overwritten.

## Deterministic evidence

The seven existing evidence files retain their formats and integrity contract:
`ranked.parquet`, `monthly.parquet`, `folds.json`, `comparison.json`,
`selection.json`, `provenance.json`, `manifest.json`.

The DVC path uses the configured seed, 2,000 bootstrap replicates, CPU, a
single estimator job and a single native threadpool limit. The statistical
and model hyperparameters are unchanged; `n_jobs` is an execution setting.
The historical and standalone default job counts are unchanged. The
provenance records the actual job count, native thread limit, calendar,
configuration, exact input and source SHA-256 digests, and environment
versions. In DVC-managed mode, Git HEAD, dirty-worktree flags and the whole
DVC lock are deliberately excluded: they are mutable metadata rather than
computational inputs, and including them would change the execution ID when
DVC records the very output being generated. The reviewed Git revision and
DVC lock provide external lineage; the evidence provides content lineage.
Older external bundles retain their original Git provenance and remain
verifiable and publishable.

The same source bytes, data bytes, runtime, settings and results yield the
same evidence bytes and execution ID (tested using a synthetic fixture).
The stage verifies input/source hashes again after the comparison and
publishes a complete directory only after its manifest is validated. DVC may
delete an old output before a failed reproduction, so archive reviewed
evidence first. DVC run-cache reuse is not estimator caching; use
`--no-run-cache` when actual recomputation is intended. CPU architecture,
library versions, numeric implementations and Parquet writers can change
bytes; cross-environment bitwise identity is not promised. Pin the approved
environment and force a fresh execution after dependency changes before
review. A real-data two-run equivalence check remains pending.

## Existing CI/CD is data-only

`scripts/dvc_data_targets.sh` declares the previous four data stages and
standalone data pointers. Existing data validation, EDA retrieval and R2
publication commands use those explicit targets; reproduction targets
`feature_engineering` and its upstream dependencies. The existing strict
data equivalence and publication gates stay in place. No training image,
credentials, automatic model publication, model registry promotion or
forecast stage is added.

Do not use unqualified `dvc repro` if only data should be rebuilt: DVC now
discovers the new downstream stage. Use `dvc repro feature_engineering`.
Use the scoped data target list for remote data transfers.

## Validation (no training on real data)

Run these checks after applying the patch, from the repository root with the
existing training/development environment:

```bash
python -m pip check
PYTHONPATH=src python -m pytest -q tests/test_modeling_operational_dvc.py \
    tests/test_modeling_operational_run.py tests/test_modeling_candidate_selection.py
python -m pytest -q
PYTHONPATH=src python -m hydrosight.main --help
dvc dag operational_training
git diff --check
git status --short
dvc status
```

The DVC test uses a disposable repository and synthetic dependency files for
a real DAG and dry-run, with no training command executed. The synthetic
evidence fixture bypasses fitting inside tests only and checks repeated
bundle bytes, lock independence, failure behavior, lineage, policy and no
publication. The existing full unit suite can fit tiny synthetic models.

**Expected:** `dvc status` reports the new unrun stage and changed
dependencies on `main.py` for the four existing stages. This is expected
because all four list the entry point as a dependency. No fabricated lock,
real-data reproduction or historical output changes are included. Review
and back up the existing artifacts before any later authorized reproduction.
The old lock still identifies the reviewed data; do not treat the patch as
an already-reproduced pipeline.

## Future real-data acceptance — only after explicit approval

In a clean committed checkout, use the validated training environment and
materialized reviewed data. Back up the feature outputs, DVC lock, and any
existing reviewed operational evidence to a separate directory. First
reproduce the four data stages alone, check existing scientific parity and
validate the feature bytes/targets; investigate discrepancies before moving
on.

```bash
dvc repro --no-run-cache feature_engineering
dvc status feature_engineering
# After reviewing upstream parity:
dvc repro --no-run-cache operational_training
PYTHONPATH=src python -m hydrosight.modeling.operational verify \
    --bundle data/pipeline/operational_training
dvc status operational_training
```

Record the first manifest and artifact hashes outside the repo. Repeat
`dvc repro --single-item --force --no-run-cache operational_training` only
in the same approved environment with unchanged inputs, verify the bundle
and compare every digest with the first manifest. If any difference is
found, investigate; do not publish. No `dvc push`, MLflow publish, model
promotion, forecast, Git push/merge or further stage is authorized by this
step.

# Application forecast persistence (HYD-32 / HYD-29)

This is a storage checkpoint, not an operational scoring or deployment release.
The application database is distinct from MLflow: PostgreSQL 17 with PostGIS
and the explicit database name `hydrosight_application`. No service, role,
volume, secret or production database has been created by this change. The
schema installer is explicit and refuses other database names. Runtime database
credentials and least-privilege writer/reader roles must be provisioned as part
of the subsequent isolated application service and API work.

## Batch contract

- Upstream code must first verify the exact staged/approved model, authorized
  source selection, eligibility and point-in-time features. Persistence itself
  does not approve or load a model. It receives only precomputed scores and the
  canonical grid and pipe-sector summary.
- The identity binds the month (month start), horizon (six months), exact
  registered model name/version and native and manifest SHA-256, source snapshot
  SHA-256, grid version and SHA-256 and Git processing revision. The snapshot
  digest must identify the reviewed input manifest used by the scoring job.
  The payload digest also binds exact score values, rank, selected flag and
  as-issued WGS84 multipolygon geometry.
- The existing positive-pipe-length sector selector and canonical rank order
  are reused. No filtering by pipe installation year. Every eligible key must
  appear exactly once. Scores are finite in [0, 1]; no target, multiple months
  or other columns are accepted. Rank by score descending then cell ID ascending;
  select ceil(10% of the eligible population), currently 252 of 2,516. The score
  is the uncalibrated model probability of a break within six months.
- A month-specific transactional advisory lock serializes workers. Exact
  retries return the same batch; different bytes with the same identity fail.
  Corrections require an explicit expected predecessor, produce a new immutable
  revision, and never supersede the original by deletion or update. A stale
  predecessor fails. The schema enforces unique monthly revision, batch-sector
  and rank. The application inserts rows first using a deferred foreign key,
  then seals the header; the database validates row count, rank, budget and
  predecessor before commit. Failure rolls back the whole batch.
- A sealed batch can be read by exact ID, with the geometry stored at issue
  time. No request triggers inference. The storage code does not expose an
  active version, latest-production pointer or public HTTP endpoint. The
  champion detector, atomic activation state, reader role and API are separate
  pending packages. Do not point a production UI at arbitrary stored batches.

## Validation

On 1 January 2027, 48 targeted tests passed in an isolated Python 3.13.5
environment (locked direct dependencies). They include 2,516 synthetic eligible
sectors, deterministic tie order and exact retry digest across reordered
inputs, malformed scores/geometry/keys/provenance and Docker runner control
and cleanup test doubles. No real scoring or training. The existing candidate
workflow now runs a separate PostgreSQL 17/PostGIS 3.7 fixture against the
locked Docker workspace, with an internal unique network, tmpfs database, random
disposable credentials, no published ports or external registry, and cleanup.
The test covers concurrent exact retry, actual transaction rollback after
sector inserts, successful correction, stale predecessor, unchanged old
geometry/results, database-level incomplete batch refusal and immutability.

The current executor has no Docker or PostgreSQL server, so the hosted integration
result is a prerequisite, not yet evidence of success. No live application
database or real source data has been accessed. HYD-32 is in progress; do not
close HYD-29, HYD-31, HYD-60 or HYD-58 on this checkpoint.

### Historical development-image compatibility

The first hosted general CI run (53245749507, and push 53245743379) failed
during collection because its unchanged approved development image does not
contain psycopg2-binary. Keep that image immutable. Database-driver imports now
occur only at the explicit persistence/connection boundary; the pure ranking
and validation contract remains testable in both environments. All 48 targeted
checks passed with the locked driver installed and again after removing it
from the isolated local environment. The real database fixture still requires
the locked driver and must run; this is not a skipped database check or an
upgrade to the historical image.

# Industrialization — source refresh and change detection (HYD-18, HYD-55)

## Boundary

The scientific candidate and approved DVC selection are frozen. This work uses
the existing Calgary/ECCC acquisition script, with an opt-in isolated mode. It
does not write the repository's raw files, latest manifest, DVC lock/cache,
remote object store, model registry or prediction outputs. Successful
acquisition is not approval. The next work package owns reviewed selection and
impacted DVC stages. No notebook, model, feature or production rule changes.

## One check, two possible outcomes

1. Verify the exact baseline manifest and its primary source file sizes,
   SHA-256 values and record counts. Only dated, successful, comparable
   captures qualify. Historic combined weather captures without an acquisition
   SHA-256 are not silently accepted: use a new verified baseline or separately
   review the existing locked reference. The original approved data remain
   untouched.
2. Query Calgary provider revision/schema metadata. An equal nonempty revision
   hint can defer a full download for at most 24 hours; it is **not** proof of
   unchanged contents. ECCC has no verified source-wide revision token, so a
   check requires a full retrieval. A failed probe is recorded and stops this
   source's check.
3. When due or indicated, reuse the existing downloader with a fresh directory
   outside the checkout. Socrata uses stable pagination, records row IDs, and
   checks count and revision/schema before and after. ArcGIS uses its existing
   object ID pagination and checks count/revision before and after. An invalid
   facility geometry is retained in an isolated partial capture. Neither a
   partial report nor an unsuccessful capture is usable for comparison.
4. Compare verified bytes and normalized record content. Use provider-relative
   Socrata IDs for breaks, pipe global IDs, facility object IDs, and station/date
   for measured weather; weather blank calendar rows are not observations.
   Duplicate stable keys fail; duplicate content counts are reported without
   dropping raw records. A regenerated break row ID alone is not a new event.
   Legacy break rows without IDs use a content multiset; unmatched records or
   ambiguous simultaneous break ID insertions/deletions require review, rather
   than claiming a correction. Schema changes also require review.
5. Persist the dated capture, probe and comparison, including affected dates
   (old and new dates for corrections), provenance and the no-work signal.
   `UNCHANGED` and `DEFERRED_HINT` do not trigger downstream work;
   `REVIEW_REQUIRED` is blocked; `CHANGED` is a request for data review, not
   permission to mutate DVC or train. Source classes without event dates require
   spatial/inventory impact review. The caller selects the next comparison
   baseline; no automatic approved pointer is introduced.

The default full recheck interval is 24 hours; use separate single-source
baselines so an unavailable source does not prevent independent checks.
A scheduler can invoke the command daily (or more often), with unique output
paths and a reviewed local comparison baseline. No scheduler, deployment or
production automation is activated by this work. A later orchestration job
must coordinate locking, approved baseline selection and DVC impact review.

## Run locally (Mac or isolated development workspace)

Use the project environment. The examples use public official endpoints, no
R2 read credentials, and a new directory outside the checkout.

```bash
# From the industrialization checkout, create the initial verified
# monitoring capture (not an approved DVC input).
CAPTURE_ROOT="$HOME/HYDROSIGHT-source-captures"
mkdir -p "$CAPTURE_ROOT"
FIRST="$CAPTURE_ROOT/breaks-$(date -u +%Y%m%dT%H%M%SZ)"
python download_calgary_data.py --capture-dir "$FIRST" --source water_breaks
BASELINE="$(find "$FIRST/reports" -name 'download_manifest_*.json' -type f)"
# On the next check use a fresh review directory, even for a retry.
REVIEW="$CAPTURE_ROOT/check-$(date -u +%Y%m%dT%H%M%SZ)"
PYTHONPATH=src python -m scripts.check_source_update \
  --baseline "$BASELINE" --output-dir "$REVIEW" --max-capture-age-hours 24
cat "$REVIEW/comparison.json"
```

For a deliberate content comparison use two different successfully completed
dated manifests, not `latest_download_manifest.json`:

```bash
PYTHONPATH=src python -m hydrosight.source_changes "$BEFORE" "$AFTER" \
  --output "$CAPTURE_ROOT/comparison-$(date -u +%Y%m%dT%H%M%SZ).json"
```

Other source choices: `pipes`, `hospitals`, `schools`, `weather`. The original
default downloader and explicit local DVC versioning mode remain available,
but are not used by the new isolated check.

## Real evidence — 2027-01-01, UTC

Repository base `cfad7b7e1a2edcd15202aa962a356f155197739a`.
Public City of Calgary Socrata endpoint dpcu-jr23, two full captures:

| Snapshot | Rows | Manifest SHA-256 |
| --- | ---: | --- |
| 20270101T205942Z | 37,582 | d2f9c8b67acc50c5d3f980909184d614ee309f3ac1b6659837d6ca78a40b6ca0 |
| 20270101T210233Z | 37,582 | 328f47462167dd10d101f7e692584870fbdf408409a7f2e7b514342d7ab0f85b |

Both source SHA-256: `3b1a0ff0dadea64e5959afb731787985df3294d6243942f6566602ed026de391`.
37,582 unique provider IDs, 18 duplicate-content excess in each capture,
dates 1956-01-01–2026-11-13. No cut applied at collection. One HTTP 503
recovered through the existing retry policy. Same schema, zero additions,
deletions or corrections, `UNCHANGED`, downstream_required=false.
The subsequent real automated check returned `DEFERRED_HINT` without a
third download. The pinned 2026 manifest reports 37,555 rows; the 27-row
count difference alone does not prove additions, corrections or deletions.
The old snapshot was not retrieved from R2.

ECCC station 50430 first returned a partial report (20270101T210413Z):
no temperature observations in 2010, 2011 or 2027. The prior committed
manifest already records complete 365-day calendars with zero measurements
in 2010 and 2011. The isolated capture now preserves verified blank calendar
rows in those known years and the current year when there are no measurements,
requires the expected measurement headers and calendar coverage, and rejects
unexpected empty previously measured years. No values are imputed or fabricated.
The original acquisition mode still uses its original strict checks.

| Corrected ECCC snapshot | Calendar rows | Manifest SHA-256 |
| --- | ---: | --- |
| 20270101T210604Z | 6,574 | b5b51ea65ce3ef598b26e9424f42b0da88598f85c1214b51cd0323cec78bbb08 |
| 20270101T210724Z | 6,574 | 1ef31770054512d2ba3a06317ac263c1bfe295d24f30161564c1e3f1ed837b4f |

Both combined CSV SHA-256
`848d45c4426201e1ddea3ff0c30dce7af3a7747570722c5d408bc71a0bdc21a9`.
Latest measured day 2026-12-31; 2010, 2011 and 2027 each retained
365 actual blank calendar rows. No weather observations fabricated for 2027.
`UNCHANGED`, zero additions, corrections and deletions. Partial report
preserved and never selected.

ArcGIS retrieved five hospitals with valid geometry. The first combined
facility capture 20270101T210510Z was partial because the school endpoint
returned 526 records including an invalid geometry. The second isolated
school capture 20270101T210651Z retained all 526 records, exactly one with
missing geometry (525 Point), and explicitly quarantined the capture.
Manifest SHA-256 `bae0126df372ed3db6d69e1f67622627f4dd048fc97a0d39468f43cc210a7702`;
source SHA-256 `852593f7dddc934de7808535465d3e2fe9b35765c7216c6b0c60a9d3820c2eca`.
The approved school manifest has 506 records and no invalid geometry.
Do not remove the new malformed record or replace the approved snapshot.
A source-quality decision is required; other independently validated sources
may proceed without activating the quarantined one.

All captures and comparison outputs were kept in a separate local evidence
directory; no raw files or new data artifacts were committed or published.
No DVC commands, notebooks, training, scoring or promotion were executed.

Additional isolated public captures: pipes 20270101T210725Z, 60,740 rows,
60,740 distinct global IDs, no missing/duplicate global IDs; manifest SHA-256
`5e781f4b815dbae04465865cb817f5e2b097f35cd185ff2ac52a766aece895a8`,
source SHA-256 `a9db09861fab55dcc6abac3b1c2e8c49e788767bedc171995bee30ba784d4621`.
Hospitals 20270101T210823Z, five rows, valid geometry; successful standalone
manifest SHA-256 `59e2b41de783582eff675e430add9e02b7d800905121f06fd7ddeb406c545d48`,
source SHA-256 `428023f72528d1c461b70470efe5601eacceace8d2f9f412ca7e47b3ae65c208`.
These are acquisition evidence, not a claim of change detection against a
second complete capture for either source.

## Tests and acceptance checkpoint

- Isolated Python 3.12.16 environment: 49 passed, 3 subtests passed, one existing
  NumPy timedelta deprecation warning, via
  `python -m pytest -q tests/test_source_changes.py tests/test_source_snapshots.py tests/test_dvc_input_versioning.py tests/test_weather.py`.
  The new cases include late corrections, deletions, ambiguous identities,
  duplicate IDs, metadata-only changes, school quarantine, weather blanks,
  failed/missing probes, stale probe fallback and immutable byte checks.
- Python compilation and `git diff --check` passed. Docker was not available
  on this executor; the locked Python 3.13 Docker check remains a hosted CI gate.
- HYD-18/HYD-55 remain in progress until hosted regression and acceptance of
  source review/persistence. Real no-change evidence exists for breaks and
  weather. Real pipe/facility acquisition is documented; school capture is
  quarantined. No observed real update or late correction was exercised;
  the change and correction paths are verified by automated fixtures.
- Next: check hosted results, preserve the last approved school snapshot,
  and explicitly review which new captures may become DVC inputs. Continue
  independent data-readiness checks only; do not turn a quarantined capture
  into an approved input or replay the scientific notebooks.

## Review handoff to HYD-60 · 1 January 2027

[CI 53200291971](https://github.com/cpoiato/HYDROSIGHT/actions/runs/53200291971)
passed for 84d1826. To inspect a pair of complete, dated acquisition manifests
from the repository root, use a new output path in a private review directory.

```bash
PYTHONPATH=src python -m scripts.plan_source_refresh \
  "$BEFORE_MANIFEST" "$AFTER_MANIFEST" --output "$NEW_REVIEW_REPORT"
```

The report verifies both captures, records the DVC lock fingerprint, and
distinguishes changes between captures from byte identity with the current
DVC selection. No source is selected by this command. Review-required comparisons
return exit 2 and no stage candidates. Invalid or partial inputs fail before
writing the report. A no-change pair never requests processing. Differences
from an older pin remain visible for separate reconciliation. A missing
acquisition SHA-256 is reported as UNKNOWN. Do not infer event changes from
a difference in byte hashes or row counts alone.

For changed content, the planner follows the existing preprocessing filenames
and DVC dependency graph. Candidate stages are an upper bound. DVC must still
check actual changed outputs on reviewed inputs. The report never authorizes
execution, training, scoring or a lock update.

- The second standalone hospital capture (20270101T215634Z, manifest SHA-256
  `d5cf5639001322f4639a1c1e556982a0411b2d9806d3539dc2b77c9c67046bc3`)
  matched the five earlier records and approved bytes.
- Prior break and weather pairs yielded zero candidate stages. Break bytes
  differ from the October pin. The combined weather pin lacks an acquisition
  SHA-256. Neither comparison establishes a reviewed replacement.
- The retained school file passed its recorded SHA-256 check. OBJECTID 255
  (SAIT - MAIN CAMPUS - CAMPUS CENTRE) lacks geometry. The partial manifest
  was rejected and the 506-record selection retained. Do not impute a point.
- 51 targeted tests passed locally. The one skipped native check was then
  run successfully in a separate DVC 3.68.0 environment. One additional
  automated test used the repository graph with disposable fixture commands
  and real DVC reproduction. A weather-only correction ran preprocess,
  feature_engineering and feature_engineering_v4. Repeating identical input
  ran zero stages. These 53 distinct checks on Python 3.12.16 do not prove
  real changed-input parity or deployment. No persistent acquisition job
  was installed.
- The second pipe capture (20270101T215653Z, manifest SHA-256
  `0e61a3ad162120db9f958655787b54dc7ab48f9fc5efbc120153cd65117ed5fb`)
  had 60,740 records and zero added, corrected or removed rows. The raw
  SHA-256 differs from the October pin. An independent streaming check removed
  only the acquisition-only Socrata `:id` field in memory, kept row and field
  order and used the downloader's compact UTF-8 JSONL serialization. The
  resulting SHA-256 exactly matched the approved pipe file
  `5811f0c8c308b87a4e1e36bfc170473ab1d62ff37dc16834f0df96fc02a82967`.
  The generic report conservatively records the original byte difference.

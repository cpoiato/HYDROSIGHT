# Docker development and testing

Scope: OPS-02 / HYD-54, development/test foundation, validated strict local Docker DVC reproduction, validated ordinary CI on native AMD64, and validated manual DVC validation in Docker, and validated selective preview/publication without changes, and candidate migration of standalone EDA validation. Production services and MLflow are not included. The four canonical DVC stages, source selection, datasets and notebooks are unchanged. Local strict real-data reproduction is disposable and never publishes.

## Prerequisites

Docker Desktop with the Docker Compose v2 plugin on macOS, or Docker Engine and
Compose v2 on Linux; Git; a committed HYDROSIGHT checkout. Use a non-root host
account and a trusted checkout. Docker Desktop must be running. No Cloudflare
credentials are required for the tests.

The multi-stage dependency image uses Python 3.13 on Debian slim, consistent
with the existing CI Python minor version. The candidate constraints were
derived from actual successful reference CI, DVC and EDA job installation logs.
These are not a fully resolved, hash-locked cross-platform dependency lock;
the base image retains the tag validated in PR #42. The digest copied from the earlier log was malformed; do not guess or truncate it. Obtain and verify the full multi-platform registry digest before pinning the image. Those runs passed 210 tests, 9 subtests and eight notebook structural checks. AMD64 was explicitly requested. PR #43 then demonstrated strict real-data DVC reproduction under local Docker Desktop x86_64 (220 tests, 9 subtests, six parity notebooks, unchanged lock). ARM64 reproduced the model dataset byte-for-byte, with small numeric differences in geographic lengths (maximum 1.47e-8 m). Linux AMD64 is the reference for strict reproduction and future publication. The native AMD64 ordinary CI candidate and full dependency hash lock require validation.
A missing binary scientific wheel is a build failure, not permission to
substitute another scientific dependency or change a dataset.

## Development

From the repository root:

```bash
export HYDROSIGHT_UID="$(id -u)"
export HYDROSIGHT_GID="$(id -g)"
docker compose --env-file /dev/null -p hydrosight-dev -f compose.yaml -f compose.dev.yaml config --quiet
docker compose --env-file /dev/null -p hydrosight-dev -f compose.yaml -f compose.dev.yaml build workspace
docker compose --env-file /dev/null -p hydrosight-dev -f compose.yaml -f compose.dev.yaml run --rm workspace
```

The interactive development shell runs with the host user identity (non-root).
The common Compose configuration supplies USER and LOGNAME as hydrosight so
Python username resolution works even when the host numeric UID (e.g. macOS
501) has no entry in the image passwd database. Filesystem ownership and the
non-root UID/GID remain unchanged.
The actual local checkout is writable, including any files you intentionally
keep there; do not use this shell with untrusted code. No home directory,
Docker socket or external credential files are mounted. The image contains
dependencies only, not source or data. Notebooks remain Colab-based for now;
this step does not promise a JupyterLab or Colab runtime inside Docker.

## Isolated test acceptance

Commit any intended changes before the following command. Untracked files
are not included. Run from the repository root:

```bash
bash scripts/run_docker_tests.sh
```

The wrapper creates a fresh temporary local Git clone at the exact HEAD
revision (real Git metadata is required by existing regression tests), strips
the origin remote, builds from the allowlisted dependency context, validates
Compose and mounts the committed checkout read-only. The test container runs
as non-root, with no network, no forwarded credentials, no persistent writable
volumes, and only temporary writable storage. The test project and temporary
clone are removed on exit. It cannot mutate the developer checkout or publish
to R2. Docker build itself needs access to the base image registry and package
repositories.

Acceptance requires:
- successful build and pip dependency consistency;
- Python 3.13 and DVC executable available;
- successful source syntax validation, the full existing pytest suite and the
  new Docker contract tests, and structural validation of all allowed notebooks;
- no tracked changes in the isolated checkout;
- final PASS message and exit status zero.

The migrated ordinary CI uses the same offline wrapper, on a native Linux AMD64
runner, preserving the required check name. It must pass for the exact candidate
revision. Record Docker and Compose versions, architecture, commit, installed
versions and test summary. This does not replace real-data DVC acceptance.

## Strict real-data DVC acceptance

Use a clean committed checkout and a bucket-scoped **read-only** R2 S3 access
key pair. Do not use the write pair or the Cloudflare API token value.

```bash
DOCKER_DEFAULT_PLATFORM=linux/amd64 bash scripts/run_docker_tests.sh --real-data
```

The script prompts for the two values without echo, or accepts the explicitly
named `HYDROSIGHT_R2_READ_ACCESS_KEY_ID` and
`HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY` environment variables. Do not paste
keys into the shell command, a notebook, GitHub, a log or a shared document.
The pair is forwarded only to the temporary container at runtime; users with
Docker daemon access can inspect runtime environment variables. No secrets are
used as build arguments or stored in image layers. Use a trusted checkout and
trusted local Docker daemon. If supplying variables in a parent shell, unset
them after the run.

The same checkout wrapper and dependency image are used, but the DVC override
allows network access and a writable **temporary** checkout. The container root
remains read-only, with ephemeral writable mounts at /tmp and /var/tmp (DVC
uses /var/tmp/dvc on Linux). The entrypoint checks both mounts before R2 access.
No local DVC cache
or config.local is copied. The test checkout is removed when the wrapper exits.
The actual developer checkout and its datasets are not modified.

Acceptance requires a strict pull of the reviewed data from R2, a clean DVC
status and verified source bytes, and actual execution of all four stages via
`dvc repro --force --no-run-cache`. The recomputed lock and tracked files must
remain identical. The canonical validation script also runs the tests,
history/grid checks and the existing full real-data EDA audit (01–06,
independent spatial and feature equivalence). Notebooks 07–08 remain exploratory.
A different lock hash, missing artifact, failed audit, or changed tracked file
blocks acceptance; investigate rather than publishing or weakening checks.
Before forced execution, the validator preserves temporary independent copies of
the reviewed DVC outputs listed in dvc.lock. If tracked metadata changes, the
failure branch compares file hashes, ordered records, schemas, field types and
numeric differences (including maximum absolute deltas) and reports the
geospatial runtime versions. Diagnostic results never change the failed exit
status or authorize publication. Temporary copies are cleaned up on exit.
The final DVC remote status is diagnostic, not a write operation. Expected
final line: `PASS: strict real-data DVC reproduction and full EDA parity`.
This is not a new DVC stage or data producer.

## Boundaries and next step

No MLflow server, no production Compose, no API or frontend placeholders.
Ordinary CI and manual strict DVC validation passed on native AMD64. Selective
preview/publication now reuse the same DVC Compose service in a disposable
GitHub-hosted job checkout, retaining the cache across steps. The image is built
once; only the conditional upload step receives R2 write credentials. Metadata
and image identity are checked before upload. Local strict validation never
publishes. Validate preview before merge and the unchanged-data publish path
after merge; exercise the changed-data upload path only for a genuine approved
source/pipeline change. The standalone EDA audit uses the same native AMD64 development image and real-data Compose override, preserving full Git history, strict retrieval, automatic deferral, scope selection and the existing notebook-sync step name. R2 read credentials are scoped to retrieval; audit runs without R2 credentials and does not reproduce or publish DVC data. Workflow-only DVC changes do not trigger automatic publication.
The existing DVC publication guardrails remain mandatory. Only tests may use synthetic fixtures; no simulated production data.


## Reproducibility gate — independent temporal audit and dependency evidence

The base image is pinned to the exact digest resolved by the successful AMD64 EDA build 49431205583. The Docker build checks every installed dependency against the existing version constraints (platform-dependent tzdata may be absent), rejects unreviewed versions/packages, and records the installation report SHA-256 for each downloaded artifact. The report is evidence for reviewing a future platform-specific hash lock, not an enforced pre-approved hash lock. OS package versions and source build dependencies are not fully locked. Native ARM64 compatibility must be rechecked after pinning; strict DVC byte reproduction remains AMD64 only.

The existing feature validation executes the independent notebook 08 section 8.7 sector-month lookup against the persisted reviewed features and canonical monthly break history. It checks all four historical windows and the six-month target, reports every comparison and fails on any discrepancy. No production feature or target calculation, dataset, horizon or DVC stage is modified. This check does not establish municipal source completeness or upstream spatial accuracy.


## Opt-in tracking development

See [MLflow development tracking](mlflow-development.md) for the separate candidate training target, PostgreSQL tracking metadata and dedicated R2 artifact bucket. The existing dev/test/DVC image remains unchanged. The actual R2 acceptance and model-specific training dependencies remain separate validation gates.

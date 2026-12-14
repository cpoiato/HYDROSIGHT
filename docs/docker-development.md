# Docker development and testing

Scope: OPS-02 / HYD-54, initial development/test foundation. This does not
containerize the DVC reproduction workflow, production services or MLflow yet.
The four canonical DVC stages, source selection, datasets, notebooks and current
GitHub Actions workflows are unchanged. No new production data is generated.

## Prerequisites

Docker Desktop with the Docker Compose v2 plugin on macOS, or Docker Engine and
Compose v2 on Linux; Git; a committed HYDROSIGHT checkout. Use a non-root host
account and a trusted checkout. Docker Desktop must be running. No Cloudflare
credentials are required for the tests.

The multi-stage dependency image uses Python 3.13 on Debian slim, consistent
with the existing CI Python minor version. The candidate constraints were
derived from actual successful reference CI, DVC and EDA job installation logs.
These are not a fully resolved, hash-locked cross-platform dependency lock;
the base tag is not yet digest-pinned. Validate on both Linux amd64 and arm64;
record resolved versions and image identity before approving the foundation.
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

A passing ordinary GitHub CI check does not prove Docker works. Record Docker
and Compose versions, architecture, commit, installed versions and test
summary. A failure blocks the next step; do not merge the draft PR simply
because ordinary CI passes.

## Boundaries and next step

No DVC pull/reproduction or publication, no MLflow server, no production
Compose, no API or frontend placeholders, no changes to the existing CI
workflows. Real-data equivalence in the container (including the four DVC
stages and the existing validation script) is the next separately reviewed
step. The existing DVC publication guardrails remain mandatory. Only tests
may use synthetic fixtures; no simulated production data.

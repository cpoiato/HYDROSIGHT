# MLflow development tracking (OPS-02 / HYD-54)

Candidate development-only tracking environment. The validated Docker scientific image, DVC remote, four pipeline stages and feature contract are unchanged. MLflow stores run metadata in its own PostgreSQL 17.12 database and artifacts in the private **hydrosight-mlflow-dev** R2 bucket. The tracking client is installed in the opt-in training target; the server uses an independent dependency environment. The server and client use MLflow 3.18.1. These versions are candidates until builds and service tests pass; complete transitive hash locks and the eventual model flavor/registry promotion contract remain pending.

## Configure once

1. In Cloudflare R2 create a private bucket named `hydrosight-mlflow-dev`. Do not enable public access. Create S3 Object Read & Write credentials scoped **only** to this bucket. Never reuse the existing DVC key or DVC bucket.
2. Copy `.env.mlflow.example` to `.env.mlflow`, run `chmod 600 .env.mlflow`, and fill in the endpoint and dedicated key pair locally. Generate the database password with `openssl rand -hex 32`. Keep credentials out of Git, Colab, workflow logs, and screenshots.
3. Use the current reviewed Git commit. The canonical reference environment remains Linux AMD64; on Mac run commands with `DOCKER_DEFAULT_PLATFORM=linux/amd64`.

From the repository root (bash or zsh):

```bash
cp .env.mlflow.example .env.mlflow
chmod 600 .env.mlflow
# Edit .env.mlflow locally. Do not repeat cp after configuring it.
export DOCKER_DEFAULT_PLATFORM=linux/amd64
alias hydrosight_mlflow='docker compose --env-file .env.mlflow -p hydrosight-mlflow-dev -f compose.yaml -f compose.dev.yaml -f compose.mlflow.yaml -f compose.mlflow.dev.yaml'
hydrosight_mlflow config --quiet
hydrosight_mlflow build workspace mlflow
hydrosight_mlflow up -d --wait --wait-timeout 240 mlflow
```

Open http://127.0.0.1:5000 locally. PostgreSQL is not exposed to the host; MLflow binds only to the loopback interface. The trusted local development service is not an authenticated public service. Never bind it to a public interface, use an unauthenticated tunnel, or assume Colab can access localhost. A secure remote-access design would be a separate decision. The workspace uses the internal tracking URI `http://mlflow:5000`; it never receives the artifact bucket's write credentials. A local Docker administrator can inspect container environments; protect host access.

## Validate the real tracking path

Use the approved data already retrieved with the existing read-only DVC procedure in the checkout (not the MLflow R2 key). The following command refuses stale/missing DVC artifacts or a dirty tracked checkout. It records actual Git/DVC hashes, reviewed dataset characteristics and runtime versions, then verifies a downloaded JSON provenance artifact and the stored metadata:

```bash
hydrosight_mlflow run --rm --no-deps -T workspace python scripts/validate_mlflow_tracking.py
```

The run is an infrastructure validation, not a training or evaluation run. It uploads only the provenance JSON, not raw municipal/weather records, feature data or a fabricated model. The separate bucket and its scope must be verified before executing; CI cannot prove actual Cloudflare permissions. Check the run in the MLflow UI and the dedicated R2 bucket. Stop/start or recreate the server and confirm the same run remains visible. No notebook or model pipeline is implemented in this delivery.

```bash
hydrosight_mlflow down
# Do not add --volumes: PostgreSQL metadata must persist.
hydrosight_mlflow up -d --wait --wait-timeout 240 mlflow
```

## Automated service test

`bash scripts/run_mlflow_tests.sh` provisions an isolated Compose project, actual PostgreSQL and MLflow services, and a temporary local artifact volume. The network is internal, no ports are published, and no R2 credentials are passed. Test-only data proves run/metric/artifact persistence after both containers are recreated; test volumes are removed afterwards. Ordinary CI retains its existing required check and adds this separate integration job. It is not a substitute for the actual dedicated R2 acceptance above.

## Follow-up

Before Notebook 09: demonstrate R2 round trip and persistence on the trusted local environment, and settle how to run experiments (local container or secure remote notebook). Before ML-06: define canonical model serialization, registry validation, approval and promotion; no production MLflow deployment is implied. Before production: lock images/dependencies, enforce authenticated access, secret management, backups and restore/rollback. The existing DVC read/write roles are unchanged.

References: https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/ ; https://developers.cloudflare.com/r2/get-started/s3/ .

# HYDROSIGHT — MLflow Infrastructure

## Purpose

MLflow provides experiment tracking, model versioning,
evaluation evidence and model lifecycle traceability.

DVC remains responsible for dataset versioning and data
pipeline execution. Git remains responsible for source
code versioning.

## Validated infrastructure

| Component | Configuration |
|---|---|
| MLflow | 3.8.1 |
| PostgreSQL | 17 |
| SQLAlchemy | 2.0.45 |
| PostgreSQL driver | psycopg2-binary 2.9.11 |
| Host port | 5050 |
| Container port | 5000 |
| Backend store | PostgreSQL |
| Artifact store | Persistent Docker volume |

The MLflow infrastructure is isolated from the existing
EDA, development, testing and DVC environments.

## Local execution

Start the infrastructure:

    docker compose --env-file .env.mlflow -f compose.mlflow.yaml up -d --build --wait

Check service status:

    docker compose --env-file .env.mlflow -f compose.mlflow.yaml ps

Check server health:

    curl --fail http://127.0.0.1:5050/health

Tracking interface:

    http://127.0.0.1:5050

Stop the infrastructure while preserving persistent data:

    docker compose --env-file .env.mlflow -f compose.mlflow.yaml down

## Persistent storage

The following Docker volumes are used:

- hydrosight-mlflow_postgres_data
- hydrosight-mlflow_mlflow_artifacts

Never use `docker compose down -v` during normal maintenance.

Persistent volumes are not a substitute for backups.

## Compatibility decisions

SQLAlchemy 2.0.45 is explicitly pinned because the initially
resolved version was incompatible with MLflow 3.8.1.

The Docker build includes an import check for the MLflow
SQLAlchemy backend.

Host port 5050 avoids conflicts with the macOS AirPlay
Receiver. The internal MLflow port remains 5000.

## Security

The tracking server is bound to the host loopback address.
PostgreSQL is not exposed through a host port.

Database credentials are generated locally and excluded
from Git.

This configuration is intended for trusted local development.

Remote production access requires authentication, TLS,
restricted network access, dependency security review,
immutable image references and a backup strategy.

## Model lifecycle

Historical experiment import is independent of the
operational DVC pipeline.

Historical import must not trigger model training or
hyperparameter optimization.

Original estimators must be loaded using a compatible
Python and scientific dependency environment.

The existing EDA environment must remain unchanged.

Future operational training will register parameters,
metrics, dataset provenance and model artifacts through
a centralized tracking interface.

Model registration does not imply production approval.

Only genuine experimental results and real datasets may
be used outside automated tests.

## Acceptance results

Validated on 2026-12-27:

- Docker image build.
- Python dependency consistency.
- MLflow SQLAlchemy backend initialization.
- PostgreSQL connectivity.
- Tracking API availability.
- Model Registry API availability.
- Artifact directory write permissions.
- Container recreation.
- Persistent volume preservation.
- HTTP health endpoint.

Persistence of actual registered experiments and model
artifacts will be validated during historical import.

Production deployment has not yet been approved.

## Historical experiment import

Notebook 13 development experiments are imported through
src/hydrosight/modeling/import_experiments.py.

The import process has two independent phases:

- prepare: validate historical NPZ artifacts and generate
  a verified import manifest.
- publish: register verified historical results in MLflow
  through the centralized tracking interface.

The prepare phase uses the existing scientific environment.
The publish phase uses the isolated MLOps environment.

### Acceptance results

Validated on 2026-12-27:

- Eight historical development runs imported.
- 400 hyperparameter configurations preserved.
- Three temporal validation folds preserved.
- Repeated import created zero duplicate runs.
- Original run identifiers preserved.
- No model retraining.
- No hyperparameter search execution.
- No notebook modifications.
- 305 main suite tests passed.
- 19 tracking unit tests passed.

Historical development metrics must remain separate from
final holdout evaluation metrics.

Sequential import idempotency has been validated.
Concurrent imports are not part of the supported workflow.

Model registration and production approval remain
independent lifecycle operations.

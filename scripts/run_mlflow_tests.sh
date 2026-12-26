#!/usr/bin/env bash
# Actual MLflow/PostgreSQL integration test, with test-only fixture and volumes.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$(id -u)" != 0 ]] || { echo "Run as non-root." >&2; exit 1; }
export HYDROSIGHT_UID="$(id -u)" HYDROSIGHT_GID="$(id -g)"
export HYDROSIGHT_MLFLOW_DB_PASSWORD="$(openssl rand -hex 32)"
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
project="hydrosight-mlflow-test-$(id -u)-$$"
compose() {
    docker compose --env-file /dev/null --project-name "$project" --project-directory "$root" \
        -f compose.yaml -f compose.mlflow.yaml -f compose.mlflow.test.yaml "$@"
}
cleanup() {
    status=$?
    trap - EXIT
    compose down --remove-orphans --volumes >/dev/null 2>&1 || true
    exit "$status"
}
trap cleanup EXIT
compose config --quiet
compose build workspace mlflow
compose up -d --wait --wait-timeout 240 mlflow
run_id="$(compose run --rm --no-deps -T workspace python tests/integration/mlflow_tracking_probe.py create)"
[[ "$run_id" =~ ^[0-9a-f]{32}$ ]] || { echo "Invalid test run ID." >&2; exit 1; }
# Recreate both services, not just their processes. Keep only test volumes.
compose down --remove-orphans
compose up -d --wait --wait-timeout 240 mlflow
compose run --rm --no-deps -T workspace python tests/integration/mlflow_tracking_probe.py verify "$run_id"

#!/usr/bin/env bash
# Candidate-only local startup. Compatible with macOS Bash 3.2.
set +x
set -euo pipefail
umask 077
fail() { printf 'HYDROSIGHT: %s\n' "$1" >&2; exit 1; }
[[ $# == 0 ]] || fail "Usage: bash scripts/start_hydrosight.sh"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$(id -u)" != 0 ]] || fail "Use a non-root account."
[[ "$(git branch --show-current)" == refactor/course-simplification ]] ||
    fail "Use the isolated refactor/course-simplification checkout."
git diff --quiet HEAD -- compose.candidate.yaml compose.mlflow{,.candidate}.yaml \
    docker/Dockerfile.candidate{,.dockerignore} scripts/verify_environment.py \
    pyproject.toml uv.lock .python-version || fail "Startup inputs differ from HEAD."
revision="$(git rev-parse HEAD)"
lock="$(git rev-parse --git-path hydrosight-start.lock)"
mkdir "$lock" 2>/dev/null || fail "Startup lock exists. Check for another launch before removing a stale lock."
trap 'rmdir "$lock"' EXIT

# Never reuse the historical database password or load a project .env file.
db_password="${HYDROSIGHT_CANDIDATE_DB_PASSWORD:-}"
unset HYDROSIGHT_CANDIDATE_DB_PASSWORD MLFLOW_DB_PASSWORD MLFLOW_TRACKING_URI
unset HYDROSIGHT_R2_READ_ACCESS_KEY_ID HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY
unset COMPOSE_FILE COMPOSE_PROJECT_NAME COMPOSE_ENV_FILES COMPOSE_PROFILES
export COMPOSE_DISABLE_ENV_FILE=1
os="$(uname -s)"
if [[ "$os" == Darwin ]]; then
    PATH="$PATH:/Applications/Docker.app/Contents/Resources/bin"
    if [[ -z "$db_password" ]]; then
        db_password="$(security find-generic-password -s hydrosight-mlflow-candidate -a mlflow -w 2>/dev/null)" ||
            fail "Cannot read the candidate MLflow credential in the unlocked macOS Keychain."
    fi
fi
[[ -n "$db_password" && "$db_password" != *$'\n'* && "$db_password" != *$'\r'* ]] ||
    fail "A single-line candidate database credential is required from Keychain or the secret manager."

command -v docker >/dev/null || fail "Install Docker Desktop with Compose v2."
command -v curl >/dev/null || fail "curl is required for local health checks."
[[ -z "${DOCKER_HOST:-}" ]] || fail "Unset DOCKER_HOST and select the local Docker context."
local_context() {
    [[ "$(docker context inspect --format '{{.Endpoints.docker.Host}}')" == unix:///* ]] ||
        fail "Select a local Unix socket Docker context."
}
local_context
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is unavailable."
if ! docker info >/dev/null 2>&1; then
    [[ "$os" == Darwin ]] || fail "Start the local Docker engine."
    echo "Starting Docker Desktop..."
    open -g -a Docker || fail "Cannot launch Docker Desktop."
    deadline=$((SECONDS + 180))
    until docker info >/dev/null 2>&1; do
        (( SECONDS < deadline )) || fail "Docker Desktop did not become ready within 180 seconds."
        sleep 3
    done
    local_context
fi

workspace() {
    docker compose --env-file /dev/null -p hydrosight-candidate -f compose.candidate.yaml "$@"
}
tracking() {
    MLFLOW_PORT=5051 MLFLOW_DB_PASSWORD="$db_password" docker compose --env-file /dev/null \
        -p hydrosight-mlflow-candidate -f compose.mlflow.yaml -f compose.mlflow.candidate.yaml "$@"
}
for project in workspace tracking; do
    "$project" config --quiet >/dev/null 2>&1 || fail "Invalid $project Compose configuration."
    ids="$("$project" ps -aq 2>/dev/null)" || fail "Cannot inspect $project containers."
    for container in $ids; do
        owner="$(docker inspect --format '{{index .Config.Labels "com.docker.compose.project.working_dir"}}' "$container")"
        [[ "$owner" == "$root" ]] || fail "Another checkout owns the $project project. No containers changed."
    done
done

echo "Starting the locked workspace and checking dependencies..."
workspace up -d --build --no-recreate --wait --wait-timeout 180 workspace >/dev/null 2>&1 ||
    fail "Workspace startup failed. Check Docker resources, build access and port 8888."
workspace exec -T workspace python scripts/verify_environment.py ||
    fail "Workspace dependency check failed. Review the existing image before rebuilding."
[[ "$(workspace exec -T workspace git rev-parse HEAD)" == "$revision" ]] ||
    fail "Workspace checkout changed during startup."
echo "Starting isolated PostgreSQL and MLflow..."
tracking up -d --build --no-recreate --wait --wait-timeout 240 postgres mlflow >/dev/null 2>&1 ||
    fail "Tracking startup failed. Check candidate credentials, volume ownership and port 5051."
printf '%s' "$db_password" | tracking exec -T mlflow python -c '
import sys
from pathlib import Path
import psycopg2
password = sys.stdin.read()
if password != Path("/run/secrets/candidate_db").read_text().rstrip("\n"):
    sys.exit("The running candidate uses a different credential.")
with psycopg2.connect(host="postgres", dbname="mlflow", user="mlflow", connect_timeout=5,
                      password=password) as db:
    with db.cursor() as cursor:
        cursor.execute("SELECT 1")
        assert cursor.fetchone() == (1,)
' >/dev/null 2>&1 || fail "Candidate PostgreSQL authentication or query failed."
unset db_password

probe() {
    local deadline=$((SECONDS + 60))
    until [[ "$(curl --noproxy '*' --max-time 4 -s -o /dev/null -w '%{http_code}' "$1")" == 200 ]]; do
        (( SECONDS < deadline )) || fail "$2 did not return HTTP 200."
        sleep 2
    done
}
probe http://127.0.0.1:8888/login Jupyter
probe http://127.0.0.1:5051/health MLflow
echo "Candidate ready. PostgreSQL is internal to the tracking network."
echo "Jupyter: http://127.0.0.1:8888/ (authentication enabled)"
echo "MLflow:  http://127.0.0.1:5051/"

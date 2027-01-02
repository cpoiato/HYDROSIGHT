#!/usr/bin/env bash
# Run the locked regression and real development exchange in disposable containers.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ci_fixture=0
ci_forecast=0
db_image=postgres:17
db_user=mlflow
db_name=mlflow
workspace_image=hydrosight-candidate-workspace:latest
if [[ "${1:-}" == --ci-fixture || "${1:-}" == --ci-forecast ]]; then
    [[ "$#" == 1 && "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]]
    [[ "$(git -C "$root" rev-parse HEAD)" == "${GITHUB_SHA:-}" ]]
    ci_fixture=1
    workspace_image=hydrosight-candidate:ci
    if [[ "$1" == --ci-forecast ]]; then
        ci_forecast=1
        db_image=postgis/postgis:17-3.7
        db_user=forecast_fixture
        db_name=hydrosight_application
    fi
else
    native=0
    integration_only=0
    if [[ "${1:-}" == --catboost ]]; then
        native=1
        shift
    elif [[ "${1:-}" == --integration-only ]]; then
        integration_only=1
        shift
    fi
    [[ "$#" == 1 && -f "$1" ]] || { echo "Usage: bash scripts/check_candidate_integration.sh [--integration-only] nb14_mlflow_evidence.json OR --catboost catboost.cbm" >&2; exit 2; }
    evidence="$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")"
    digest=7640fc6c74c79a9973b01762313d1dda64b3cd347268d574294d99b73d183723
    if [[ "$native" == 1 ]]; then
        digest=5f7ac88db36e544fbda6dab642399c61a0762f3deb5eb8be700b5c01d40231c2
    fi
    [[ "$(shasum -a 256 "$evidence" | cut -d ' ' -f 1)" == "$digest" ]] || { echo "Wrong evidence file; check the selected mode and pinned input." >&2; exit 1; }
    [[ "$(git -C "$root" branch --show-current)" == main ]]
fi
git -C "$root" diff --quiet HEAD --
commit="$(git -C "$root" rev-parse HEAD)"
command -v docker >/dev/null
[[ -z "${DOCKER_HOST:-}" && "$(docker context inspect --format '{{.Endpoints.docker.Host}}')" == unix:///* ]] || { echo "Select a local Docker context." >&2; exit 1; }
docker info >/dev/null
# Use exact local image IDs. Never pull, retag, publish or mutate an image.
image="$(docker image inspect --format '{{.Id}}' "$workspace_image")"
pg="$(docker image inspect --format '{{.Id}}' "$db_image")"
[[ "$(docker image inspect --format '{{.Architecture}}' "$image")" == amd64 ]]
temp="$(mktemp -d)"
temp="$(cd "$temp" && pwd -P)"
project="hydrosight-integration-$$-$RANDOM-$RANDOM"
network="$project"
db="$project-db"
client="$project-client"
if docker container inspect "$client" >/dev/null 2>&1 || docker container inspect "$db" >/dev/null 2>&1 || docker network inspect "$network" >/dev/null 2>&1; then
    rmdir "$temp"
    echo "Disposable name collision; retry." >&2
    exit 1
fi
network_created=0
db_created=0
cleanup() {
    local status=$? cleanup_failed=0
    trap - EXIT
    # Remove only the explicitly named disposable client, if still present.
    if docker container inspect "$client" >/dev/null 2>&1; then
        docker rm -f -v "$client" >/dev/null || cleanup_failed=1
    fi
    if [[ "$db_created" == 1 ]]; then
        docker rm -f -v "$db" >/dev/null || cleanup_failed=1
    fi
    if [[ "$network_created" == 1 ]]; then
        docker network rm "$network" >/dev/null || cleanup_failed=1
    fi
    rm -rf -- "$temp" || cleanup_failed=1
    if [[ "$cleanup_failed" == 1 ]]; then
        echo "Disposable cleanup failed for $project." >&2
        if [[ "$status" == 0 ]]; then status=1; fi
    fi
    if [[ "$status" == 0 ]]; then
        if [[ "$ci_forecast" == 1 ]]; then
            echo "PASS: disposable Docker application PostgreSQL/PostGIS integration and cleanup."
        else
            echo "PASS: disposable Docker DVC/MLflow/PostgreSQL integration and cleanup."
        fi
    fi
    exit "$status"
}
trap cleanup EXIT
if [[ "$ci_forecast" == 1 ]]; then
    echo "Synthetic application persistence only. No real data or model input."
    checkout="$root"
    exchange=("$image" python -m pytest -q -s -p no:cacheprovider tests/ci_forecast_store.py)
elif [[ "$ci_fixture" == 1 ]]; then
    echo "Synthetic CatBoost integration only. No private model input."
    checkout="$root"
    exchange=("$image" python -m pytest -q -s -p no:cacheprovider tests/ci_native_exchange.py)
else
    git -c core.hooksPath=/dev/null clone --no-local --single-branch --branch main --depth 1 --no-tags "$root" "$temp/checkout"
    git -C "$temp/checkout" remote remove origin
    [[ "$(git -C "$temp/checkout" rev-parse HEAD)" == "$commit" ]]
    [[ ! -e "$temp/checkout/.dvc/config.local" && ! -e "$temp/checkout/.dvc/cache" ]]
    cp "$evidence" "$temp/evidence.json"
    chmod 444 "$temp/evidence.json"
    checkout="$temp/checkout"
    exchange=(-v "$temp/evidence.json:/evidence.json:ro" "$image" python scripts/check_candidate_integration.py /evidence.json)
fi
echo "Candidate integration revision: $commit"
echo "Workspace: $image; PostgreSQL: $pg"
common=(--rm --pull never --platform linux/amd64 --read-only --tmpfs /tmp:rw,exec,nosuid,nodev,mode=1777 --cap-drop ALL --security-opt no-new-privileges
    -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace
    -e HYDROSIGHT_REQUIRE_RESEARCH_MODELS=1 -v "$checkout:/workspace:ro")
if [[ "$ci_fixture" == 1 ]]; then
    echo "Using the candidate image verified by the preceding offline regression."
elif [[ "$native" == 1 ]]; then
    docker run "${common[@]}" --name "$client" --network none "$image" bash -ec 'python scripts/verify_environment.py && python -m pytest -q -p no:cacheprovider tests/test_operational_catboost.py'
elif [[ "$integration_only" == 0 ]]; then
    docker run "${common[@]}" --name "$client" --network none "$image" bash -ec 'python scripts/verify_environment.py && python -m pytest -q -p no:cacheprovider --ignore=tests/test_final_validation.py'
else
    echo "Integration only. Regression was not run in this invocation."
    docker run "${common[@]}" --name "$client" --network none "$image" python scripts/verify_environment.py
fi
# Unique network, no published ports, no persistent volumes, no user credentials.
docker network create --internal "$network" >/dev/null
network_created=1
export PGPASSWORD="$(openssl rand -hex 32)"
export POSTGRES_PASSWORD="$PGPASSWORD"
docker run -d --pull never --name "$db" --network "$network" --network-alias db \
    -e POSTGRES_USER="$db_user" -e POSTGRES_DB="$db_name" -e POSTGRES_PASSWORD \
    --tmpfs /var/lib/postgresql/data "$pg" >/dev/null
db_created=1
unset POSTGRES_PASSWORD
ready=0
for ((i=0; i<120; i++)); do
    if docker exec "$db" pg_isready -h 127.0.0.1 -U "$db_user" -d "$db_name" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
[[ "$ready" == 1 ]] || { echo "Disposable PostgreSQL did not become ready." >&2; exit 1; }
server_version="$(docker exec "$db" psql -X -w -U "$db_user" -d "$db_name" -Atqc 'SHOW server_version_num')"
[[ "$server_version" =~ ^17[0-9]{4}$ ]] || { echo "Expected PostgreSQL 17 server." >&2; exit 1; }
echo "PostgreSQL server_version_num: $server_version"
docker run "${common[@]}" --name "$client" --network "$network" \
    -e MLFLOW_DISABLE_TELEMETRY=true -e _MLFLOW_TELEMETRY_PRE_WARM_DATABRICKS_SDK=false \
    -e DVC_SITE_CACHE_DIR=/tmp/dvc-site-cache \
    -e PGHOST=db -e PGUSER="$db_user" -e PGDATABASE="$db_name" -e PGPASSWORD \
    -e HYDROSIGHT_FORECAST_FIXTURE="$ci_forecast" \
    "${exchange[@]}"
unset PGPASSWORD
if [[ "$ci_fixture" == 0 ]]; then
    [[ "$(shasum -a 256 "$evidence" | cut -d ' ' -f 1)" == "$digest" ]]
fi

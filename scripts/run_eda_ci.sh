#!/usr/bin/env bash
# Standalone EDA audit, on the disposable full-history Actions checkout.
# Use the same development image and real-data Compose override as DVC.
set -euo pipefail
fail() { echo "$1" >&2; exit 1; }
[[ "$#" == 1 ]] || fail "Usage: run_eda_ci.sh build|retrieve|audit|cleanup"
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]] || fail "Expected a GitHub-hosted Actions job."
[[ "${GITHUB_RUN_ID:-}" =~ ^[0-9]+$ && "${GITHUB_RUN_ATTEMPT:-}" =~ ^[0-9]+$ ]] || fail "Missing run identity."
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$root" == "$(cd "$GITHUB_WORKSPACE" && pwd -P)" ]] || fail "Expected the disposable Actions checkout."
[[ "$(id -u)" != 0 && "$(uname -m)" == x86_64 && "${DOCKER_DEFAULT_PLATFORM:-}" == linux/amd64 ]] || fail "Expected native AMD64, non-root runner."
export HYDROSIGHT_UID="$(id -u)" HYDROSIGHT_GID="$(id -g)"
project="hydrosight-eda-ci-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
image="$project-workspace"
state=".git/hydrosight-eda-ci"
compose() {
    docker compose --env-file /dev/null --project-name "$project" \
        --project-directory "$root" -f compose.yaml -f compose.dvc.yaml "$@"
}
image_id() { docker image inspect --format '{{.Id}}' "$image"; }
check_image() {
    [[ -f "$state/image-id" && "$(image_id)" == "$(cat "$state/image-id")" ]] || fail "Built image identity changed."
    [[ "$(docker image inspect --format '{{.Architecture}}' "$image")" == amd64 ]] || fail "Expected AMD64 image."
}
check_checkout() {
    [[ "$(git rev-parse HEAD)" == "$GITHUB_SHA" ]] || fail "Checkout revision changed."
    [[ "$(git rev-parse --is-shallow-repository)" == false ]] || fail "Full Git history required."
    [[ ! -e .dvc/config.local ]] || fail "Local DVC configuration forbidden."
    git diff --quiet HEAD -- || fail "Tracked checkout changed."
}
run_built() {
    check_image
    local status=0
    compose run --rm --no-deps --pull never -T "$@" || status=$?
    check_image
    return "$status"
}
run_with_summary() {
    local status=0
    : > "$state/summary.md"
    run_built -e GITHUB_STEP_SUMMARY="/workspace/$state/summary.md" "$@" || status=$?
    cat "$state/summary.md" >> "$GITHUB_STEP_SUMMARY"
    return "$status"
}
source "$root/scripts/workspace_image.sh"
case "$1" in
    build)
        check_checkout
        [[ ! -e .dvc/cache ]] || fail "Unexpected pre-existing DVC cache."
        mkdir -m 700 "$state"
        docker version
        docker compose version
        [[ "$(docker info --format '{{.Architecture}}')" == x86_64 ]] || fail "Expected native AMD64 Docker engine."
        compose config --quiet
        prepare_workspace_image "$root" "$image"
        image_id > "$state/image-id"
        run_built workspace bash -euc 'test "$(uname -m)" = x86_64; test "$(id -u)" != 0; python -m pip check; echo "PASS: prebuilt AMD64 EDA container"'
        ;;
    retrieve)
        check_checkout
        : > "$state/ready"
        run_with_summary -e GITHUB_EVENT_NAME -e GITHUB_OUTPUT="/workspace/$state/ready" \
            workspace bash scripts/retrieve_reviewed_eda_data.sh
        result="$(cat "$state/ready")"
        [[ "$result" == ready=true || "$result" == ready=false ]] || fail "Invalid reviewed-data gate."
        printf '%s\n' "$result" >> "$GITHUB_OUTPUT"
        check_checkout
        ;;
    audit)
        check_checkout
        [[ "$(cat "$state/ready")" == ready=true ]] || fail "Reviewed data not ready."
        [[ "${VALIDATION_SCOPE:-}" == all || "${VALIDATION_SCOPE:-}" == features || "${VALIDATION_SCOPE:-}" == auto ]] || fail "Invalid audit scope."
        # No R2 or GitHub credentials are required after retrieval.
        unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
        run_with_summary -e PUSH_BEFORE -e GITHUB_REF \
            workspace python scripts/verify_eda_parity.py --scope "$VALIDATION_SCOPE"
        check_checkout
        ;;
    cleanup)
        compose down --remove-orphans --volumes
        rm -rf -- "$state"
        ;;
    *) fail "Unknown EDA CI action." ;;
esac

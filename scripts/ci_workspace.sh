#!/usr/bin/env bash
# Sourced by the DVC and EDA jobs after validating the requested action.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$(pwd -P)" == "$(cd "$GITHUB_WORKSPACE" && pwd -P)" ]] || fail "Expected the disposable Actions checkout."
[[ "$(id -u)" != 0 && "$(uname -m)" == x86_64 ]] || fail "Expected non-root native AMD64 runner."
[[ "${DOCKER_DEFAULT_PLATFORM:-}" == linux/amd64 ]] || fail "AMD64 platform is required."
export HYDROSIGHT_UID="$(id -u)" HYDROSIGHT_GID="$(id -g)"
source "$root/scripts/workspace_image.sh"
compose() {
    docker compose --env-file /dev/null --project-name "$project" \
        --project-directory "$root" -f compose.yaml -f compose.dvc.yaml "$@"
}
image_id() { workspace_image_id "$image"; }
check_image() {
    [[ -f "$state/image-id" ]] || fail "Missing built image record."
    [[ "$(image_id)" == "$(cat "$state/image-id")" ]] || fail "Docker image changed after build."
    [[ "$(docker image inspect --format '{{.Architecture}}' "$image")" == amd64 ]] || fail "Expected AMD64 image."
}
run_built() {
    check_image
    local status=0
    compose run --rm --no-deps --pull never -T "$@" || status=$?
    check_image
    return "$status"
}
check_revision() {
    [[ "$(git rev-parse HEAD)" == "$GITHUB_SHA" ]] || fail "Checkout revision changed."
    [[ ! -e .dvc/config.local ]] || fail "Local DVC configuration is forbidden."
}
build_workspace() {
    [[ ! -e .dvc/cache ]] || fail "Unexpected pre-existing DVC cache."
    mkdir -m 700 "$state"
    docker version
    docker compose version
    [[ "$(docker info --format '{{.Architecture}}')" == x86_64 ]] || fail "Expected native AMD64 Docker engine."
    compose config --quiet
    prepare_workspace_image "$root" "$image"
    image_id > "$state/image-id"
    run_built workspace bash -euc 'test "$(uname -m)" = x86_64; test "$(id -u)" != 0; python -m pip check; echo "PASS: prebuilt AMD64 container starts without R2 credentials"'
}

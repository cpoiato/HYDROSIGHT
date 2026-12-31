#!/usr/bin/env bash
# Validate an exact commit in a disposable checkout. Default: offline tests.
set -euo pipefail

mode="${1:-}"
if [[ "$#" -gt 1 || ( -n "$mode" && "$mode" != "--real-data" ) ]]; then
    echo "Usage: bash scripts/run_docker_tests.sh [--real-data]" >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
docker compose version >/dev/null
docker info >/dev/null
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
    [[ "$(uname -m)" == x86_64 && "$(docker info --format '{{.Architecture}}')" == x86_64 ]] ||
        { echo "Native AMD64 Docker required." >&2; exit 1; }
fi
if [[ "$(id -u)" == "0" ]]; then
    echo "Run this script as a non-root developer." >&2
    exit 1
fi
if ! git -C "$root" diff --quiet HEAD --; then
    echo "Commit tracked changes before testing; this command validates an exact Git revision." >&2
    exit 1
fi
commit="$(git -C "$root" rev-parse HEAD)"
temporary="$(mktemp -d "${TMPDIR:-/tmp}/hydrosight-test.XXXXXXXX")"
temporary="$(cd "$temporary" && pwd -P)"
checkout="$temporary/checkout"
project_prefix="hydrosight-test"
override="compose.test.yaml"
if [[ "$mode" == "--real-data" ]]; then
    project_prefix="hydrosight-dvc"
    override="compose.dvc.yaml"
fi
project="${project_prefix}-$(id -u)-$$"
if [[ ! "$project" =~ ^[a-z0-9][a-z0-9_-]*$ ]]; then
    echo "Invalid generated Compose project name." >&2
    rm -rf -- "$temporary"
    exit 1
fi
export HYDROSIGHT_UID="$(id -u)" HYDROSIGHT_GID="$(id -g)"

compose() {
    docker compose --env-file /dev/null --project-name "$project" \
        --project-directory "$checkout" \
        -f "$checkout/compose.yaml" -f "$checkout/$override" "$@"
}

cleanup() {
    local status=$? cleanup_status
    trap - EXIT
    if [[ -f "$checkout/compose.yaml" ]]; then
        compose down --remove-orphans --volumes >/dev/null 2>&1 || {
            cleanup_status=$?
            echo "Compose cleanup failed for $project (exit $cleanup_status)." >&2
            # Keep the initial failure when both validation and teardown fail.
            if [[ "$status" == 0 ]]; then
                status=$cleanup_status
            fi
        }
    fi
    rm -rf -- "$temporary"
    exit "$status"
}
trap cleanup EXIT

# Clone committed files and real Git metadata, not untracked files, local DVC
# configuration, credentials, caches, or the developer's mutable worktree.
git -c protocol.file.allow=always -c core.hooksPath=/dev/null clone \
    --no-local --no-checkout --depth 1 --no-tags "$root" "$checkout"
git -C "$checkout" -c core.hooksPath=/dev/null checkout --detach "$commit"
git -C "$checkout" remote remove origin
[[ "$(git -C "$checkout" rev-parse HEAD)" == "$commit" ]]
[[ ! -e "$checkout/.dvc/config.local" && ! -e "$checkout/.dvc/cache" ]]
echo "Validating Git commit: $commit"
compose config --quiet
source "$checkout/scripts/workspace_image.sh"
prepare_workspace_image "$checkout" "$project-workspace"
image_id="$(workspace_image_id "$project-workspace")"
[[ -n "$image_id" ]]

if [[ "$mode" == "--real-data" ]]; then
    # Only the designated read-only R2 credential pair is passed at runtime.
    # No local DVC config, AWS profile, or write credentials are copied.
    if [[ -z "${HYDROSIGHT_R2_READ_ACCESS_KEY_ID:-}" && -z "${HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY:-}" ]]; then
        if [[ ! -t 0 ]]; then
            echo "Set the two HYDROSIGHT_R2_READ_* variables or run interactively." >&2
            exit 1
        fi
        echo "Use a bucket-scoped READ-ONLY Cloudflare R2 S3 credential pair."
        read -r -s -p "R2 read Access Key ID: " HYDROSIGHT_R2_READ_ACCESS_KEY_ID
        echo
        read -r -s -p "R2 read Secret Access Key: " HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY
        echo
    fi
    if [[ ! "${HYDROSIGHT_R2_READ_ACCESS_KEY_ID:-}" =~ ^[[:xdigit:]]{32}$ || ! "${HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY:-}" =~ ^[[:xdigit:]]{64}$ ]]; then
        echo "Invalid R2 S3 read credential format or incomplete pair." >&2
        exit 1
    fi
fi
(
    if [[ "$mode" == "--real-data" ]]; then
        export AWS_ACCESS_KEY_ID="$HYDROSIGHT_R2_READ_ACCESS_KEY_ID"
        export AWS_SECRET_ACCESS_KEY="$HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY"
    fi
    compose run --rm --no-deps --pull never -T workspace
)
[[ "$(workspace_image_id "$project-workspace")" == "$image_id" ]] || { echo "Workspace image changed during validation." >&2; exit 1; }

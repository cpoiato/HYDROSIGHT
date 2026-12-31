#!/usr/bin/env bash
# Daily development uses the locked candidate; historical reproduction is opt-in.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$(id -u)" != 0 ]] || { echo "Run Docker as a non-root developer." >&2; exit 1; }
export HYDROSIGHT_UID="$(id -u)" HYDROSIGHT_GID="$(id -g)"
export DOCKER_DEFAULT_PLATFORM=linux/amd64

if [[ "${1:-}" != "--historical" ]]; then
    if [[ "$#" == 0 ]]; then
        set -- bash
    fi
    docker compose --env-file /dev/null -f compose.candidate.yaml run --rm --no-deps --build workspace "$@"
    exit
fi
shift

# The reviewed historical image path is unchanged and never rebuilt.
project=hydrosight-dev
compose() {
    docker compose --env-file /dev/null -p "$project" -f compose.yaml -f compose.dev.yaml "$@"
}
source scripts/workspace_image.sh
prepare_workspace_image "$root" "$project-workspace" approved-only
image_id="$(workspace_image_id "$project-workspace")"
if [[ "$#" == 0 ]]; then
    compose run --rm --no-deps --pull never workspace
else
    compose run --rm --no-deps --pull never workspace "$@"
fi
[[ "$(workspace_image_id "$project-workspace")" == "$image_id" ]]

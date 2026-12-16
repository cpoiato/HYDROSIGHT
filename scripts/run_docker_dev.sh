#!/usr/bin/env bash
# Daily development: use the reviewed immutable AMD64 image, never rebuild.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$(id -u)" != 0 ]] || { echo "Run Docker as a non-root developer." >&2; exit 1; }
export HYDROSIGHT_UID="$(id -u)" HYDROSIGHT_GID="$(id -g)"
export DOCKER_DEFAULT_PLATFORM=linux/amd64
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

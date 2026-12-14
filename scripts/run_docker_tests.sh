#!/usr/bin/env bash
# Test an exact commit in a disposable checkout. No R2 credentials are needed.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
docker compose version >/dev/null
docker info >/dev/null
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
project="hydrosight-test-$(id -u)-$$"
export HYDROSIGHT_UID="$(id -u)" HYDROSIGHT_GID="$(id -g)"

compose() {
    docker compose --env-file /dev/null --project-name "$project" \
        --project-directory "$checkout" \
        -f "$checkout/compose.yaml" -f "$checkout/compose.test.yaml" "$@"
}

cleanup() {
    status=$?
    trap - EXIT
    if [[ -f "$checkout/compose.yaml" ]]; then
        compose down --remove-orphans --volumes >/dev/null 2>&1 || true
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
compose build workspace
compose run --rm --no-deps workspace

#!/usr/bin/env bash
# Main-only, validate the exact candidate before publishing it to GHCR.
set -euo pipefail
fail() { echo "$1" >&2; exit 1; }
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted && "${GITHUB_REF:-}" == refs/heads/main && "${GITHUB_REPOSITORY:-}" == cpoiato/HYDROSIGHT ]] || fail "Only trusted main Actions releases may publish images."
[[ "${GITHUB_EVENT_NAME:-}" == workflow_dispatch ]] || fail "Image publication requires manual dispatch."
[[ "${GITHUB_SHA:-}" =~ ^[0-9a-f]{40}$ && "${GITHUB_RUN_ID:-}" =~ ^[0-9]+$ && "${GITHUB_RUN_ATTEMPT:-}" =~ ^[0-9]+$ ]] || fail "Invalid release identity."
[[ "$(uname -m)" == x86_64 && "$(id -u)" != 0 && "${DOCKER_DEFAULT_PLATFORM:-}" == linux/amd64 ]] || fail "Native AMD64 required."
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
[[ "$(git rev-parse HEAD)" == "$GITHUB_SHA" ]] || fail "Unexpected checkout."
git diff --quiet HEAD -- || fail "Dirty checkout."
source scripts/workspace_image.sh
registry=ghcr.io/cpoiato/hydrosight-dev
tag="$registry:sha-${GITHUB_SHA}-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
state="$RUNNER_TEMP/hydrosight-image-release"
recipe="$(workspace_recipe "$root")"
check_main() {
    [[ "$(git ls-remote origin refs/heads/main | cut -f1)" == "$GITHUB_SHA" ]] || fail "Main advanced; rerun on the current commit."
}
check_candidate() {
    [[ "$(workspace_image_id "$tag")" == "$(cat "$state/image-id")" ]] || fail "Candidate image changed."
    [[ "$(docker image inspect --format '{{.Architecture}}' "$tag")" == amd64 ]] || fail "Wrong architecture."
    [[ "$(docker image inspect --format '{{index .Config.Labels "io.hydrosight.recipe-sha256"}}' "$tag")" == "$recipe" ]] || fail "Wrong recipe."
}
case "${1:-}" in
    build)
        check_main
        mkdir -m 700 "$state"
        result=0
        reference="$(python3 scripts/docker_image.py resolve)" || result=$?
        if [[ "$result" == 0 ]]; then
            echo "Recipe already approved: $reference"
            echo "needed=false" >> "$GITHUB_OUTPUT"
            exit 0
        fi
        [[ "$result" == 3 ]] || fail "Invalid image lock."
        [[ "$(docker info --format '{{.Architecture}}')" == x86_64 ]] || fail "Native AMD64 engine required."
        docker build --platform linux/amd64 --target development \
            --label "org.opencontainers.image.source=https://github.com/cpoiato/HYDROSIGHT" \
            --label "org.opencontainers.image.revision=$GITHUB_SHA" \
            --label "io.hydrosight.recipe-sha256=$recipe" -t "$tag" .
        workspace_image_id "$tag" > "$state/image-id"
        check_candidate
        echo "needed=true" >> "$GITHUB_OUTPUT"
        ;;
    validate)
        check_candidate
        export HYDROSIGHT_RELEASE_CANDIDATE="$tag"
        bash scripts/run_docker_tests.sh --real-data
        check_candidate
        printf '%s\n' "$(workspace_image_id "$tag")" > "$state/validated-id"
        ;;
    publish)
        check_main
        check_candidate
        [[ -f "$state/validated-id" && "$(cat "$state/validated-id")" == "$(workspace_image_id "$tag")" ]] || fail "No successful strict validation for this exact image."
        [[ -n "${HYDROSIGHT_GHCR_TOKEN:-}" ]] || fail "Registry publishing token missing."
        config="$(mktemp -d)"
        trap 'rm -rf -- "$config"' EXIT
        export DOCKER_CONFIG="$config"
        printf '%s' "$HYDROSIGHT_GHCR_TOKEN" | docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin
        docker push "$tag"
        reference="$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$tag" | grep -E "^$registry@sha256:[0-9a-f]{64}$")"
        [[ "$reference" =~ ^ghcr\.io/cpoiato/hydrosight-dev@sha256:[0-9a-f]{64}$ ]] || fail "Expected one canonical registry digest."
        docker pull --platform linux/amd64 "$reference"
        check_approved_workspace "$reference" "$recipe" || fail "Published image verification failed."
        [[ "$(workspace_image_id "$reference")" == "$(cat "$state/validated-id")" ]] || fail "Published image differs from tested candidate."
        record="$(python3 scripts/docker_image.py record "$reference" "$GITHUB_SHA" "$GITHUB_RUN_ID")"
        echo "APPROVED_IMAGE_RECORD $(printf '%s' "$record" | tr '\n' ' ')"
        printf '### Published development image — review required\n\n```json\n%s\n```\n' "$record" >> "$GITHUB_STEP_SUMMARY"
        echo "PASS: the exact tested image is available by immutable registry digest."
        ;;
    *) fail "Usage: release_docker_image.sh build|validate|publish" ;;
esac

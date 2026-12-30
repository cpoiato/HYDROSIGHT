#!/usr/bin/env bash
# Shared image selection for all existing consumers. Source this file.
# A matching reviewed digest is mandatory when available; never fall back
# to a local rebuild after a pull or integrity failure.
workspace_image_fail() { echo "$1" >&2; return 1; }
workspace_image_id() { docker image inspect --format '{{.Id}}' "$1"; }
workspace_recipe() { python3 "$1/scripts/docker_image.py" recipe; }

pull_approved_workspace() {
    local reference="$1" config
    if [[ -n "${HYDROSIGHT_GHCR_TOKEN:-}" ]]; then
        [[ "${GITHUB_ACTIONS:-}" == true ]] || { workspace_image_fail "CI registry token outside Actions."; return 1; }
        config="$(mktemp -d)" || return 1
        (
            trap 'rm -rf -- "$config"' EXIT
            export DOCKER_CONFIG="$config"
            # This function runs in an OR list, where Bash suppresses errexit.
            printf '%s' "$HYDROSIGHT_GHCR_TOKEN" | docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin >&2 || exit 1
            docker pull --platform linux/amd64 "$reference" >&2
        ) || return 1
    else
        docker pull --platform linux/amd64 "$reference" >&2 || return 1
    fi
}

check_approved_workspace() {
    local reference="$1" recipe="$2"
    [[ "$(docker image inspect --format '{{.Architecture}}' "$reference")" == amd64 ]] || return 1
    [[ "$(docker image inspect --format '{{index .Config.Labels "io.hydrosight.recipe-sha256"}}' "$reference")" == "$recipe" ]] || return 1
    docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$reference" | grep -Fxq "$reference" || return 1
}

prepare_workspace_image() {
    local checkout="$1" local_image="$2" mode="${3:-candidate-ok}"
    local reference result=0 recipe
    recipe="$(workspace_recipe "$checkout")" || return 1
    # Release validation alone may supply the exact candidate already built
    # by the main-only release job. The label and ID are checked again there.
    if [[ -n "${HYDROSIGHT_RELEASE_CANDIDATE:-}" ]]; then
        [[ "${GITHUB_ACTIONS:-}" == true && "${GITHUB_WORKFLOW:-}" == "HYDROSIGHT Development Image" && "${GITHUB_REF:-}" == refs/heads/main ]] || return 1
        [[ "$HYDROSIGHT_RELEASE_CANDIDATE" == "ghcr.io/cpoiato/hydrosight-dev:sha-${GITHUB_SHA}-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}" ]] || return 1
        [[ "$(docker image inspect --format '{{index .Config.Labels "io.hydrosight.recipe-sha256"}}' "$HYDROSIGHT_RELEASE_CANDIDATE")" == "$recipe" ]] || return 1
        reference="$HYDROSIGHT_RELEASE_CANDIDATE"
        docker tag "$reference" "$local_image" || return 1
        echo "Validating exact release candidate: $(workspace_image_id "$local_image")"
        return 0
    fi
    reference="$(python3 "$checkout/scripts/docker_image.py" resolve)" || result=$?
    if [[ "$result" == 0 ]]; then
        pull_approved_workspace "$reference" || return 1
        check_approved_workspace "$reference" "$recipe" || { workspace_image_fail "Approved registry image identity mismatch."; return 1; }
        docker tag "$reference" "$local_image" || return 1
        [[ "$(workspace_image_id "$local_image")" == "$(workspace_image_id "$reference")" ]] || return 1
        echo "Using approved workspace image: $reference"
    elif [[ "$result" == 3 && "$mode" == candidate-ok ]]; then
        echo "CANDIDATE ONLY: no matching approved digest; build locally for validation."
        compose build workspace || return 1
    else
        workspace_image_fail "No usable approved workspace image; publish and review the matching digest first."
        return 1
    fi
}

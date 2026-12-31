#!/usr/bin/env bash
# Reuse the shared DVC service in a disposable GitHub-hosted job checkout.
# Keep one image and cache across separate read/authorized write steps.
set -euo pipefail

fail() { echo "$1" >&2; exit 1; }
[[ "$#" == 1 ]] || fail "Usage: run_dvc_ci.sh build|reproduce|push|cleanup"
action="$1"
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]] || fail "Only a GitHub-hosted Actions job may use this runner."
[[ "${GITHUB_RUN_ID:-}" =~ ^[0-9]+$ && "${GITHUB_RUN_ATTEMPT:-}" =~ ^[0-9]+$ ]] || fail "Missing run identity."
[[ "${HYDROSIGHT_DVC_OPERATION:-}" == preview || "${HYDROSIGHT_DVC_OPERATION:-}" == publish ]] || fail "Invalid DVC operation."
if [[ "$HYDROSIGHT_DVC_OPERATION" == publish ]]; then
    [[ "${GITHUB_REF:-}" == refs/heads/main ]] || fail "Publication is restricted to main."
    [[ "${GITHUB_EVENT_NAME:-}" == workflow_dispatch ]] || fail "Publication requires manual dispatch."
elif [[ "${GITHUB_EVENT_NAME:-}" != workflow_dispatch ]]; then
    [[ "${GITHUB_EVENT_NAME:-}" == push && "${GITHUB_REF:-}" == refs/heads/main ]] || fail "Unexpected preview event."
fi
source "$(dirname "${BASH_SOURCE[0]}")/ci_workspace.sh"
project="hydrosight-dvc-ci-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
image="$project-workspace"
state="$RUNNER_TEMP/$project"
check_metadata() {
    local path
    while IFS= read -r path; do
        case "$path" in
            dvc.lock|data/pipeline/.gitignore|"") ;;
            *) fail "Unexpected tracked change: $path" ;;
        esac
    done < <(git diff --name-only HEAD --)
}
metadata_hash() {
    git diff --binary HEAD -- | git hash-object --stdin
}
check_pair() {
    [[ "${AWS_ACCESS_KEY_ID:-}" =~ ^[[:xdigit:]]{32}$ && "${AWS_SECRET_ACCESS_KEY:-}" =~ ^[[:xdigit:]]{64}$ ]] || fail "Missing or invalid Cloudflare R2 credentials."
}
case "$action" in
    build)
        check_revision
        git diff --quiet HEAD -- || fail "Build requires a clean committed checkout."
        build_workspace
        ;;
    reproduce)
        check_revision
        check_image
        git diff --quiet HEAD -- || fail "Reproduction requires a clean committed checkout."
        [[ ! -e .dvc/cache ]] || fail "Unexpected pre-existing DVC cache."
        check_pair
        # The canonical script writes the existing quality summary; no token or
        # write credential is forwarded. Preserve cache/metadata in this job.
        run_built \
            -e GITHUB_STEP_SUMMARY=/workspace/.git/hydrosight-ci-summary.md \
            workspace bash scripts/validate_docker_dvc.sh --selective
        check_metadata
        metadata_hash > "$state/validated-metadata"
        cat .git/hydrosight-ci-summary.md >> "$GITHUB_STEP_SUMMARY"
        echo "PASS: selective reproduction validated with read-only credentials."
        ;;
    push)
        [[ "$HYDROSIGHT_DVC_OPERATION" == publish && "$GITHUB_REF" == refs/heads/main ]] || fail "R2 writes require publish on main."
        check_revision
        check_image
        check_metadata
        [[ -f "$state/validated-metadata" && "$(metadata_hash)" == "$(cat "$state/validated-metadata")" ]] || fail "No matching validated metadata."
        if git diff --quiet -- dvc.lock data/pipeline/.gitignore; then
            fail "No changed DVC metadata; publication forbidden."
        fi
        [[ "$(git ls-remote origin refs/heads/main | cut -f1)" == "$GITHUB_SHA" ]] || fail "Main advanced; rerun publication on the current revision."
        # Actual writes require the reviewed image, not an unapproved dependency build.
        reference="$(python3 scripts/docker_image.py resolve)" || fail "Approve the matching GHCR image before writing DVC artifacts."
        check_approved_workspace "$reference" "$(workspace_recipe "$root")" || fail "Approved image not available."
        [[ "$(workspace_image_id "$reference")" == "$(image_id)" ]] || fail "DVC write requires the exact approved image."
        check_pair
        # DVC itself verifies the local pipeline state before writing. The
        # same built image is used, without rebuilding or pulling a new tag.
        run_built workspace \
            bash -euo pipefail -c '
                test "$(uname -m)" = x86_64
                source scripts/dvc_data_targets.sh
                dvc status --quiet "${DATA_TARGETS[@]}"
                dvc push -r r2 "${DATA_TARGETS[@]}"
                dvc status -c -r r2 "${DATA_TARGETS[@]}"
            '
        ;;
    cleanup)
        compose down --remove-orphans --volumes
        rm -rf -- "$state"
        ;;
    *) fail "Invalid DVC CI action." ;;
esac

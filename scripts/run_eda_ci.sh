#!/usr/bin/env bash
# Standalone EDA audit, on the disposable full-history Actions checkout.
# Use the same development image and real-data Compose override as DVC.
set -euo pipefail
fail() { echo "$1" >&2; exit 1; }
[[ "$#" == 1 ]] || fail "Usage: run_eda_ci.sh build|retrieve|audit|cleanup"
[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted ]] || fail "Expected a GitHub-hosted Actions job."
[[ "${GITHUB_RUN_ID:-}" =~ ^[0-9]+$ && "${GITHUB_RUN_ATTEMPT:-}" =~ ^[0-9]+$ ]] || fail "Missing run identity."
source "$(dirname "${BASH_SOURCE[0]}")/ci_workspace.sh"
project="hydrosight-eda-ci-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
image="$project-workspace"
state=".git/hydrosight-eda-ci"
check_checkout() {
    check_revision
    [[ "$(git rev-parse --is-shallow-repository)" == false ]] || fail "Full Git history required."
    git diff --quiet HEAD -- || fail "Tracked checkout changed."
}
run_with_summary() {
    local status=0
    : > "$state/summary.md"
    run_built -e GITHUB_STEP_SUMMARY="/workspace/$state/summary.md" "$@" || status=$?
    cat "$state/summary.md" >> "$GITHUB_STEP_SUMMARY"
    return "$status"
}
case "$1" in
    build)
        check_checkout
        build_workspace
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

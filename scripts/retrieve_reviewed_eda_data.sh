#!/usr/bin/env bash
# Retrieve reviewed data only; preserve the existing automatic deferral policy.
set -euo pipefail
# Only remote DVC commands need to inherit the read credentials.
export -n AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
source scripts/dvc_data_targets.sh
[[ "$(uname -m)" == x86_64 && "$(id -u)" != 0 ]] || { echo "Expected non-root AMD64 container." >&2; exit 1; }
[[ ! -e .dvc/config.local && ! -e .dvc/cache ]] || { echo "Expected a fresh reviewed checkout." >&2; exit 1; }
git diff --quiet HEAD --
[[ "${AWS_ACCESS_KEY_ID:-}" =~ ^[[:xdigit:]]{32}$ && "${AWS_SECRET_ACCESS_KEY:-}" =~ ^[[:xdigit:]]{64}$ ]] || { echo "Read-only R2 credentials required." >&2; exit 1; }

defer_audit() {
  echo "::notice::DEFERRED: $1"
  echo "### Real-data EDA validation — DEFERRED" >> "$GITHUB_STEP_SUMMARY"
  echo "$1 The audit has not run. Review and merge the generated DVC lock update, then validate." >> "$GITHUB_STEP_SUMMARY"
  echo "ready=false" >> "$GITHUB_OUTPUT"
}
if [[ "$GITHUB_EVENT_NAME" == "push" ]] && python -c 'import sys,yaml; sys.exit(0 if "feature_engineering_v4" not in yaml.safe_load(open("dvc.lock"))["stages"] else 1)'; then
  defer_audit "The feature stage has no reviewed DVC lock entry yet."
  exit 0
fi
(export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; dvc pull -r r2 "${DATA_TARGETS[@]}")
if [[ "$GITHUB_EVENT_NAME" == "push" ]]; then
  status="$(dvc status --json "${DATA_TARGETS[@]}")"
  if python -c 'import json,sys; from scripts.verify_eda_parity import publication_pending; sys.exit(0 if publication_pending(json.load(sys.stdin)) else 1)' <<< "$status"; then
    defer_audit "Pipeline dependencies have changed since the reviewed lock."
    exit 0
  fi
fi
echo "ready=true" >> "$GITHUB_OUTPUT"

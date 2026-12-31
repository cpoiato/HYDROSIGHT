#!/usr/bin/env bash
# Exercise real Compose recovery without restarting the candidate workspace.
set -euo pipefail
unset COMPOSE_FILE COMPOSE_ENV_FILES COMPOSE_PROFILES
export COMPOSE_DISABLE_ENV_FILE=1
command -v docker >/dev/null || { echo "Docker Desktop is required." >&2; exit 1; }
[[ -z "${DOCKER_HOST:-}" && "$(docker context inspect --format '{{.Endpoints.docker.Host}}')" == unix:///* ]] ||
    { echo "Select a local Docker context." >&2; exit 1; }
docker compose version
image=hydrosight-candidate-workspace:latest
workspace=hydrosight-candidate-workspace-1
running_id() {
    docker inspect --type container --format '{{.Id}} {{.State.StartedAt}} {{.State.Running}}' "$workspace"
}
before="$(running_id)"
[[ "$before" == *" true" ]] || { echo "Start the candidate workspace first." >&2; exit 1; }
docker inspect --type container --format 'Workspace image: {{.Image}}' "$workspace"
image_id="$(docker image inspect --format '{{.Id}}' "$image")"
echo "Local candidate image: $image_id"

tmp="$(mktemp -d)"
project="hydrosight-recovery-$$-$RANDOM-$RANDOM"
compose() {
    docker compose --env-file /dev/null -p "$project" -f "$tmp/compose.yaml" "$@"
}
cleanup() {
    local status=$?
    trap - EXIT
    if [[ -f "$tmp/compose.yaml" ]]; then
        compose down --remove-orphans || status=1
    fi
    rm -f "$tmp/compose.yaml"
    rmdir "$tmp"
    exit "$status"
}
trap cleanup EXIT
cat > "$tmp/compose.yaml" <<'YAML'
services:
  probe:
    image: hydrosight-candidate-workspace:latest
    platform: linux/amd64
    command: ["python", "-c", "import sys; print(sys.version.split()[0]); sys.exit(int(sys.argv[1]))", "${PROBE_EXIT:-0}"]
    pull_policy: never
    network_mode: none
    read_only: true
    cap_drop: [ALL]
    security_opt: ["no-new-privileges:true"]
YAML
echo "Disposable project: $project"
for expected in 23 0; do
    export PROBE_EXIT="$expected"
    compose up -d --no-build --pull never probe
    cid="$(compose ps -aq probe)"
    [[ -n "$cid" ]] || { echo "Probe container missing." >&2; exit 1; }
    status="$(docker wait "$cid")"
    observed="$(docker inspect --type container --format '{{.State.Status}} {{.State.ExitCode}}' "$cid")"
    [[ "$status" == "$expected" && "$observed" == "exited $expected" ]] ||
        { echo "Unexpected probe result: $status / $observed" >&2; exit 1; }
    compose down --remove-orphans
    remaining="$(docker ps -aq --filter "label=com.docker.compose.project=$project")"
    [[ -z "$remaining" ]] || { echo "Probe container remains." >&2; exit 1; }
    echo "PASS: exit $expected confirmed and project containers removed."
done
[[ "$(running_id)" == "$before" ]] || { echo "Workspace changed during probe." >&2; exit 1; }
[[ "$(docker image inspect --format '{{.Id}}' "$image")" == "$image_id" ]] ||
    { echo "Candidate image changed during probe." >&2; exit 1; }
rm "$tmp/compose.yaml"
echo "PASS: recovery verified with uninterrupted candidate workspace."

"""Exercise the Mac launcher without accessing a real Keychain or Docker daemon."""
import os
from pathlib import Path
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
START = ROOT / "scripts/start_hydrosight.sh"

# Simulate only external commands. The actual script controls the order and exits.
COMMAND = r'''#!/bin/bash
set -eu
cmd="${0##*/}"
printf '%s %s\n' "$cmd" "$*" >> "$LOG"
case "$cmd" in
  git)
    case "$1" in
      branch) if [[ "$FAIL" == branch ]]; then echo other; else echo main; fi ;;
      rev-parse) if [[ "$2" == --git-path ]]; then echo "$LOG.lock"; else echo fixture-revision; fi ;;
      diff) exit 0 ;;
      *) exit 91 ;;
    esac ;;
  id) echo 501 ;;
  uname) echo Darwin ;;
  security)
    [[ "$*" == "find-generic-password -s hydrosight-mlflow-candidate -a mlflow -w" ]]
    [[ "$FAIL" != keychain ]] || exit 1
    printf '%s' 'fixture-only@marker' ;;
  open) touch "$LOG.running" ;;
  sleep) exit 0 ;;
  curl)
    if [[ ! -f "$LOG.retry" ]]; then touch "$LOG.retry"; echo 503; else echo 200; fi ;;
  docker)
    case "$1" in
      context) if [[ "$FAIL" == remote ]]; then echo ssh://remote; else echo unix:///local; fi ;;
      info) test -f "$LOG.running" ;;
      inspect) echo /other/checkout ;;
      compose)
        shift
        [[ "$1" != version ]] || exit 0
        [[ "$1 $2 $3" == "--env-file /dev/null -p" ]]
        case "$4" in
          hydrosight-candidate)
            [[ -z "${MLFLOW_DB_PASSWORD:-}" && -z "${HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY:-}" ]]
            [[ "$5 $6" == "-f compose.candidate.yaml" ]] ;;
          hydrosight-mlflow-candidate)
            [[ "$MLFLOW_DB_PASSWORD" == 'fixture-only@marker' && "$MLFLOW_PORT" == 5051 ]]
            [[ "$5 $6 $7 $8" == "-f compose.mlflow.yaml -f compose.mlflow.candidate.yaml" ]] ;;
          *) exit 92 ;;
        esac
        case "$*" in
          *"ps -aq") if [[ "$FAIL" == foreign ]]; then echo other; fi ;;
          *"up -d"*) [[ "$*" == *"--no-recreate --wait"* && "$FAIL" != build ]] ;;
          *verify_environment*) [[ "$FAIL" != lock ]] ;;
          *"git rev-parse HEAD") echo fixture-revision ;;
          *"SELECT 1"*) [[ "$(cat)" == 'fixture-only@marker' && "$FAIL" != database ]] ;;
          *"config --quiet") exit 0 ;;
          *) exit 93 ;;
        esac ;;
      *) exit 94 ;;
    esac ;;
esac
'''


@pytest.fixture
def launch(tmp_path):
    tools = tmp_path / "Mac tools"
    tools.mkdir()
    # Run doubles through Bash even on noexec temporary mounts.
    commands = "git id uname security open sleep curl docker".split()
    startup = tmp_path / "fixtures.bash"
    startup.write_text("".join(
        f'{name}() {{ bash "$TOOLS/{name}" "$@"; }}\n' for name in commands
    ))
    for name in commands:
        path = tools / name
        path.write_text(COMMAND)
    log = tmp_path / "calls"

    def run(failure=""):
        env = dict(PATH="/usr/bin:/bin", BASH_ENV=str(startup), TOOLS=str(tools),
                   LOG=str(log), FAIL=failure,
                   MLFLOW_DB_PASSWORD="historical-marker", HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY="unused")
        result = subprocess.run(["bash", str(START)], cwd=tmp_path, env=env, text=True,
                                capture_output=True, timeout=10)
        trace = log.read_text()
        for marker in ("fixture-only@marker", "historical-marker"):
            assert marker not in trace + result.stdout + result.stderr
        assert not Path(str(log) + ".lock").exists()
        return result, trace
    return run


def test_cold_and_warm_launch(launch):
    for _ in range(2):
        result, trace = launch()
        assert result.returncode == 0, result.stderr
        assert "http://127.0.0.1:5051/" in result.stdout
        assert "http://127.0.0.1:8888/" in result.stdout
    assert trace.count("open -g -a Docker") == 1
    assert trace.count("SELECT 1") == 2
    assert trace.count("/login") == 3 and trace.count("/health") == 2
    assert " down " not in trace and " prune " not in trace


@pytest.mark.parametrize("failure,message", [
    ("remote", "local Unix socket"), ("keychain", "Keychain"),
    ("foreign", "Another checkout"), ("build", "Workspace startup"),
    ("lock", "dependency check"), ("database", "PostgreSQL authentication"),
])
def test_failure_and_retry(launch, failure, message):
    result, trace = launch(failure)
    assert result.returncode and message in result.stderr
    assert "Candidate ready" not in result.stdout
    if failure in ("remote", "keychain", "foreign"):
        assert "up -d" not in trace
    assert launch()[0].returncode == 0


def test_candidate_secret_contract():
    override = yaml.safe_load((ROOT / "compose.mlflow.candidate.yaml").read_text())
    db = override["services"]["postgres"]
    tracking = override["services"]["mlflow"]
    assert db["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/candidate_db"
    assert db["environment"]["POSTGRES_PASSWORD"] == ""
    assert tracking["secrets"] == db["secrets"] == ["candidate_db"]
    assert "postgresql+psycopg2://mlflow@postgres:5432/mlflow" in tracking["command"]
    assert "MLFLOW_DB_PASSWORD" not in str(tracking)
    compile(tracking["entrypoint"][-1], "mlflow-entrypoint", "exec")


def test_wrong_branch_stops_before_credentials_and_docker(launch):
    result, trace = launch("branch")
    assert result.returncode and "from main" in result.stderr
    assert "security " not in trace and "docker " not in trace

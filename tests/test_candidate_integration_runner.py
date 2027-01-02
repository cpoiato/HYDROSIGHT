"""Exercise the integration runner's exit status without Docker or private inputs."""
import os
from pathlib import Path
import subprocess

import pytest


RUNNER = Path(__file__).resolve().parents[1] / "scripts/check_candidate_integration.sh"
COMMANDS = r"""
git() {
    case "$*" in
        *branch\ --show-current) echo main ;;
        *rev-parse\ HEAD) echo fixture ;;
        *clone*) mkdir "${!#}" ;;
        *diff*|*remote\ remove\ origin) return 0 ;;
        *) return 90 ;;
    esac
}
shasum() { echo "$digest  fixture"; }
openssl() { echo fixture; }
docker() {
    case "$*" in
        'context inspect '*) echo unix:///fixture ;;
        info) return 0 ;;
        'image inspect '*Architecture*) echo amd64 ;;
        'image inspect '*) echo fixture ;;
        'container inspect '*|'network inspect '*) return 1 ;;
        'network create '*|'run -d '*|'exec '*pg_isready*) return 0 ;;
        'exec '*server_version_num*) echo "${MAJOR}0001" ;;
        'run '*tests/ci_forecast_store.py*)
            [[ "$*" == *"PGDATABASE=hydrosight_application"* && "$*" == *"PGUSER=forecast_fixture"* ]] || return 92
            echo forecast >> "$LOG"; return "$EXCHANGE" ;;
        'run '*check_candidate_integration.py*)
            echo exchange >> "$LOG"
            return "$EXCHANGE" ;;
        'run '*verify_environment.py*) return 0 ;;
        'rm -f -v '*-db) echo database >> "$LOG"; return "$REMOVE" ;;
        'network rm '*) echo network >> "$LOG"; return "$NETWORK" ;;
        *) return 91 ;;
    esac
}
"""


@pytest.mark.parametrize("mode", [[], ["--integration-only"], ["--catboost"]])
@pytest.mark.parametrize("major,exchange,remove,network,expected", [
    (17, 0, 0, 0, 0),
    (16, 0, 0, 0, 1),
    (17, 0, 9, 0, 1),
    (17, 0, 0, 9, 1),
    (17, 23, 9, 9, 23),
])
def test_exchange_and_cleanup(tmp_path, mode, major, exchange, remove, network, expected):
    startup = tmp_path / "commands.bash"
    startup.write_text(COMMANDS)
    evidence = tmp_path / "fixture.cbm"
    evidence.write_bytes(b"fixture")
    log = tmp_path / "calls"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    result = subprocess.run(
        ["bash", str(RUNNER), *mode, str(evidence)],
        env=dict(PATH=os.environ["PATH"], BASH_ENV=str(startup), TMPDIR=str(scratch),
                 LOG=str(log), MAJOR=str(major), EXCHANGE=str(exchange),
                 REMOVE=str(remove), NETWORK=str(network)),
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == expected, result.stderr
    assert ("PASS: disposable Docker" in result.stdout) == (expected == 0)
    assert ("Disposable cleanup failed" in result.stderr) == bool(remove or network)
    assert ("Expected PostgreSQL 17 server" in result.stderr) == (major != 17)
    assert log.read_text().splitlines() == (["exchange"] if major == 17 else []) + ["database", "network"]
    assert not list(scratch.iterdir())
    assert evidence.read_bytes() == b"fixture"


@pytest.mark.parametrize("mode", ["--ci-fixture", "--ci-forecast"])
@pytest.mark.parametrize("extra,sha,host", [
    (["private.cbm"], "fixture", "github-hosted"),
    ([], "other", "github-hosted"),
    ([], "fixture", "self-hosted"),
])
def test_ci_fixture_rejects_files_wrong_revision_or_runner(tmp_path, mode, extra, sha, host):
    startup = tmp_path / "commands.bash"
    startup.write_text(COMMANDS + '\ndocker() { touch "$LOG"; return 99; }\n')
    log = tmp_path / "docker"
    result = subprocess.run(
        ["bash", str(RUNNER), mode, *extra],
        env=dict(PATH=os.environ["PATH"], BASH_ENV=str(startup), LOG=str(log),
                 GITHUB_ACTIONS="true", GITHUB_SHA=sha, RUNNER_ENVIRONMENT=host),
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0 and not log.exists()

def test_forecast_fixture_uses_separate_disposable_database(tmp_path):
    startup = tmp_path / "commands.bash"
    startup.write_text(COMMANDS)
    log = tmp_path / "calls"
    result = subprocess.run(
        ["bash", str(RUNNER), "--ci-forecast"],
        env=dict(PATH=os.environ["PATH"], BASH_ENV=str(startup), LOG=str(log),
                 MAJOR="17", EXCHANGE="0", REMOVE="0", NETWORK="0",
                 GITHUB_ACTIONS="true", GITHUB_SHA="fixture", RUNNER_ENVIRONMENT="github-hosted"),
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "application PostgreSQL/PostGIS integration and cleanup" in result.stdout
    assert log.read_text().splitlines() == ["forecast", "database", "network"]

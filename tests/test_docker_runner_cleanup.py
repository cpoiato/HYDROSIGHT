"""Exercise the actual test runner and Git isolation without a Docker daemon."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("run_status,down_status,expected", [
    (0, 19, 19), (17, 19, 17), (17, 0, 17), (0, 0, 0),
])
def test_runner_cleanup(tmp_path, run_status, down_status, expected):
    repo = tmp_path / "fixture"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    runner = scripts / "run_docker_tests.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / runner.name, runner)
    (scripts / "workspace_image.sh").write_text(
        "prepare_workspace_image() { :; }\nworkspace_image_id() { echo fixture; }\n"
    )
    for name in ("compose.yaml", "compose.test.yaml"):
        (repo / name).write_text("services: {}\n")
    docker = tmp_path / "docker"
    docker.write_text("""#!/usr/bin/env bash
set -eu
case "$*" in
    'compose version'|info|*' config --quiet') exit 0 ;;
    *' run --rm '*) echo run >> "$LOG"; exit "$RUN_STATUS" ;;
    *' down --remove-orphans --volumes') echo down >> "$LOG"; echo fixture-diagnostic >&2; exit "$DOWN_STATUS" ;;
    *) exit 99 ;;
esac
""")
    # Bash can read fixture files on noexec temporary mounts.
    startup = tmp_path / "fixtures.bash"
    startup.write_text('docker() { bash "$DOCKER_FIXTURE" "$@"; }\n')
    log = tmp_path / "calls"
    env = dict(PATH=os.environ["PATH"], HOME=str(tmp_path),
               BASH_ENV=str(startup), DOCKER_FIXTURE=str(docker),
               TMPDIR=str(scratch), LOG=str(log), GIT_CONFIG_NOSYSTEM="1",
               RUN_STATUS=str(run_status), DOWN_STATUS=str(down_status))
    for args in (["init", "-b", "fixture"], ["add", "."],
                 ["-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                  "commit", "-m", "Fixture"]):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)
    result = subprocess.run(["bash", str(runner)], cwd=repo, env=env,
                            text=True, capture_output=True)
    assert log.read_text().splitlines() == ["run", "down"]
    assert not list(scratch.iterdir())
    assert result.returncode == expected, result.stderr
    assert ("Compose cleanup failed" in result.stderr) == bool(down_status)
    assert "fixture-diagnostic" not in result.stderr
    if down_status:
        retry = subprocess.run(["bash", str(runner)], cwd=repo, text=True, capture_output=True,
                               env=dict(env, RUN_STATUS="0", DOWN_STATUS="0"))
        assert retry.returncode == 0, retry.stderr
        assert "Compose cleanup failed" not in retry.stderr
        assert log.read_text().splitlines() == ["run", "down", "run", "down"]
        assert not list(scratch.iterdir())

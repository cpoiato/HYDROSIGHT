"""Registry release and consumer contracts; no network or actual registry writes."""
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("docker_image", ROOT / "scripts/docker_image.py")
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


def test_approved_digest_matches_recipe_and_never_accepts_tags(tmp_path):
    for name in policy.RECIPE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    assert policy.approved_reference(tmp_path) is None
    record = {"image": policy.REGISTRY + "@sha256:" + "a" * 64,
              "recipe_sha256": policy.recipe_digest(tmp_path),
              "source_commit": "b" * 40, "validation_run": 1}
    path = tmp_path / policy.LOCK
    path.write_text(json.dumps(record))
    assert policy.approved_reference(tmp_path) == record["image"]
    (tmp_path / "requirements-dev.txt").write_text("test-only changed recipe")
    assert policy.approved_reference(tmp_path) is None
    record["image"] = policy.REGISTRY + ":latest"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="canonical GHCR digest"):
        policy.approved_reference(tmp_path)


def test_all_consumers_share_one_image_policy():
    for name in ("run_docker_tests.sh", "run_docker_dev.sh", "run_dvc_ci.sh", "run_eda_ci.sh"):
        source = (ROOT / "scripts" / name).read_text()
        if name in ("run_dvc_ci.sh", "run_eda_ci.sh"):
            assert 'source ' in source and '/ci_workspace.sh"' in source
            assert "build_workspace" in source.split()
            source += (ROOT / "scripts/ci_workspace.sh").read_text()
        assert "workspace_image.sh" in source and "prepare_workspace_image" in source
        assert "--pull never" in source
        subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)], check=True)
    helper = (ROOT / "scripts/workspace_image.sh").read_text()
    assert 'pull_approved_workspace "$reference" || return 1' in helper
    assert 'result" == 3 && "$mode" == candidate-ok' in helper
    assert 'approved-only' in (ROOT / "scripts/run_docker_dev.sh").read_text()
    assert "latest" not in helper


def test_release_requires_strict_validation_before_registry_write():
    source = (ROOT / ".github/workflows/docker-image.yaml").read_text()
    workflow = yaml.safe_load(source)
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}
    job = workflow["jobs"]["release"]
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert job["permissions"] == {"contents": "read", "packages": "write"}
    steps = job["steps"]
    assert steps[1]["id"] == "candidate"
    assert steps[2]["run"] == "bash scripts/release_docker_image.sh validate"
    assert steps[3]["run"] == "bash scripts/release_docker_image.sh publish"
    assert "HYDROSIGHT_GHCR_TOKEN" not in steps[2]["env"]
    assert set(steps[3]["env"]) == {"HYDROSIGHT_GHCR_TOKEN"}
    assert "HYDROSIGHT_R2_WRITE_" not in source
    script = (ROOT / "scripts/release_docker_image.sh").read_text()
    assert script.index("No successful strict validation") < script.index('docker push "$tag"')
    assert 'bash scripts/run_docker_tests.sh --real-data' in script
    assert "Published image differs from tested candidate" in script
    subprocess.run(["bash", "-n", str(ROOT / "scripts/release_docker_image.sh")], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "scripts/workspace_image.sh")], check=True)


@pytest.mark.parametrize("failure,expected", [
    ("mktemp", []), ("login", ["login"]), ("pull", ["login", "pull"]), ("", ["login", "pull"]),
])
def test_registry_failure_cleanup_and_retry(tmp_path, failure, expected):
    """Exercise Bash failure propagation with no engine or registry contact."""
    script = r"""
        set -euo pipefail
        source scripts/workspace_image.sh
        mktemp() {
            [[ "$FAILURE" != mktemp ]] || return 1
            command mktemp "$@"
        }
        docker() {
            echo "$1" >> "$TMPDIR/calls"
            [[ "$DOCKER_CONFIG" == "$TMPDIR/"* && -d "$DOCKER_CONFIG" ]] || exit 10
            if [[ "$1" == login ]]; then
                [[ "$*" == "login ghcr.io -u fixture --password-stdin" ]] || exit 11
                [[ "$(cat)" == "$HYDROSIGHT_GHCR_TOKEN" ]] || exit 12
                touch "$DOCKER_CONFIG/config.json"
            fi
            [[ "$1" != "$FAILURE" ]]
        }
        pull_approved_workspace example.invalid/test || exit 1
    """
    env = dict(PATH="/usr/bin:/bin", TMPDIR=str(tmp_path), GITHUB_ACTIONS="true",
               GITHUB_ACTOR="fixture", HYDROSIGHT_GHCR_TOKEN="offline-test-marker")
    calls = tmp_path / "calls"
    for attempt in ([failure, ""] if failure else [""]):
        calls.write_text("")
        result = subprocess.run(["bash", "-c", script], cwd=ROOT, env=dict(env, FAILURE=attempt),
                                capture_output=True, text=True, check=False)
        assert result.returncode == int(bool(attempt))
        assert "offline-test-marker" not in result.stdout + result.stderr
        assert calls.read_text().splitlines() == (expected if attempt else ["login", "pull"])
        assert list(tmp_path.iterdir()) == [calls]

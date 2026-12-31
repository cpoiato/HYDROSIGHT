"""Regression contracts for selective, reviewed DVC automation.

These checks have no remote access and use only committed workflow sources.
Real-data integration is validated separately by the DVC Actions workflow.
"""

from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "dvc-pipeline.yaml"
SCRIPT = ROOT / "scripts" / "verify_dvc_pipeline.sh"


def _workflow() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _script() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def test_dvc_pipeline_has_no_schedule_or_unfiltered_push():
    workflow = _workflow()
    assert not re.search(r"(?m)^  schedule:\s*$", workflow)
    assert re.search(r"(?m)^  push:\s*\n    branches: \[main\]\s*\n    paths:", workflow)
    assert "src/hydrosight/eda/" not in workflow
    assert "src/hydrosight/features/**" in workflow
    assert "requirements-eda.txt" in workflow


def test_automatic_dvc_runs_only_when_enabled():
    workflow = _workflow()
    assert "github.event_name == 'push' && vars.HYDROSIGHT_DVC_ENABLED == 'true'" in workflow
    assert "github.ref == 'refs/heads/main'" in workflow
    assert "github.event_name == 'workflow_dispatch' && inputs.operation == 'validate'" in workflow


def test_dvc_publishing_requires_changed_metadata():
    workflow = _workflow()
    assert 'if git diff --quiet -- dvc.lock data/pipeline/.gitignore; then' in workflow
    assert 'echo "changed=false" >> "$GITHUB_OUTPUT"' in workflow
    assert 'echo "changed=true" >> "$GITHUB_OUTPUT"' in workflow
    config = yaml.safe_load(workflow)
    jobs = config["jobs"]
    assert set(jobs) == {"validate", "preview", "publish"}
    for name in ("validate", "preview"):
        job = jobs[name]
        assert job.get("permissions", config["permissions"]) == {"contents": "read", "packages": "read"}
        assert "R2_WRITE" not in str(job) and "GH_TOKEN" not in str(job)
        assert "run_dvc_ci.sh push" not in str(job)
    preview, publish = jobs["preview"], jobs["publish"]
    assert preview["env"]["HYDROSIGHT_DVC_OPERATION"] == "preview"
    assert "inputs.operation == 'preview'" in preview["if"]
    assert publish["if"] == ("github.event_name == 'workflow_dispatch' && "
                             "inputs.operation == 'publish' && github.ref == 'refs/heads/main'")
    assert publish["env"]["HYDROSIGHT_DVC_OPERATION"] == "publish"
    assert publish["permissions"] == {"contents": "write", "pull-requests": "write", "packages": "read"}
    steps = publish["steps"]
    assert preview["steps"] == steps[:4] + steps[-1:]
    assert steps[0]["with"]["persist-credentials"] is False
    assert steps[1]["run"] == "bash scripts/run_dvc_ci.sh build"
    assert steps[2]["run"] == "bash scripts/run_dvc_ci.sh reproduce"
    assert steps[3]["id"] == "dvc_changes"
    assert steps[4]["run"] == "bash scripts/run_dvc_ci.sh push"
    assert steps[4]["if"] == steps[5]["if"] == "steps.dvc_changes.outputs.changed == 'true'"
    assert "gh pr create" in steps[5]["run"]
    assert steps[6]["if"] == "always()"
    assert steps[6]["run"] == "bash scripts/run_dvc_ci.sh cleanup"
    assert 'dvc push -r r2 "${DATA_TARGETS[@]}"' in (ROOT / "scripts/run_dvc_ci.sh").read_text()
    assert "gh pr create" in workflow
    assert "gh pr merge" not in workflow


def test_validation_is_read_only_and_detects_dirty_lock():
    workflow = _workflow()
    validation = workflow.split("\n  validate:", 1)[1].split("\n  publish:", 1)[0]
    assert "bash scripts/run_docker_tests.sh --real-data" in validation
    assert 'DOCKER_DEFAULT_PLATFORM: linux/amd64' in validation
    assert "persist-credentials: false" in validation
    assert "setup-python" not in validation and "pip install" not in validation
    assert "git diff --quiet HEAD --" in _script()
    assert "dvc push" not in validation
    assert "gh pr create" not in validation
    assert "dvc status -c -r r2" in _script()


def test_pipeline_recovers_missing_new_stage_outputs():
    script = _script()
    assert "dvc pull --allow-missing" in script
    assert script.index("dvc pull --allow-missing") < script.index("\ndvc repro")
    assert script.index("\ndvc repro") < script.index("PYTHONPATH=src python -m pytest -q")


def test_r2_credentials_are_scoped_to_workflow_operations():
    workflow = _workflow()
    script = _script()
    validation, publication = workflow.split("\n  publish:", 1)
    write_step = publication.split("      - name: Publish new versioned data to Cloudflare R2", 1)[1].split("\n      - name:", 1)[0]
    read_id = "AWS_ACCESS_KEY_ID: ${{ secrets.HYDROSIGHT_R2_READ_ACCESS_KEY_ID }}"
    read_secret = "AWS_SECRET_ACCESS_KEY: ${{ secrets.HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY }}"
    write_id = "AWS_ACCESS_KEY_ID: ${{ secrets.HYDROSIGHT_R2_WRITE_ACCESS_KEY_ID }}"
    write_secret = "AWS_SECRET_ACCESS_KEY: ${{ secrets.HYDROSIGHT_R2_WRITE_SECRET_ACCESS_KEY }}"
    for binding in (read_id, read_secret):
        assert binding.replace("AWS_", "HYDROSIGHT_R2_READ_", 1) in validation
        assert binding in validation.split("      - &reproduce", 1)[1].split("      - &changes", 1)[0]
        assert workflow.count(binding) == 1
        assert binding not in write_step
    for binding in (write_id, write_secret):
        assert binding in write_step
        assert workflow.count(binding) == 1
        assert binding not in validation
    assert "steps.dvc_changes.outputs.changed == 'true'" in write_step
    assert "bash scripts/run_dvc_ci.sh push" in write_step
    assert '${AWS_ACCESS_KEY_ID:-}' in script
    assert '${AWS_SECRET_ACCESS_KEY:-}' in script
    assert script.index("Missing GitHub secrets") < script.index("dvc pull --allow-missing")
    assert "setup-python" not in workflow and "pip install" not in workflow
    secrets = set(re.findall(r"secrets\.([A-Z0-9_]+)", workflow))
    assert secrets == {
        "HYDROSIGHT_R2_READ_ACCESS_KEY_ID",
        "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY",
        "HYDROSIGHT_R2_WRITE_ACCESS_KEY_ID",
        "HYDROSIGHT_R2_WRITE_SECRET_ACCESS_KEY",
    }
    bindings = re.findall(r"(?m)^\s+AWS_(?:ACCESS_KEY_ID|SECRET_ACCESS_KEY): (.+)$", workflow)
    assert len(bindings) == 4
    assert all(re.fullmatch(r"\$\{\{ secrets\.HYDROSIGHT_R2_(?:READ|WRITE)_(?:ACCESS_KEY_ID|SECRET_ACCESS_KEY) \}\}", binding) for binding in bindings)
    assert not re.search(r"(?m)^\s*(?:echo|printf|print)\b.*\$(?:\{)?AWS_(?:ACCESS_KEY_ID|SECRET_ACCESS_KEY)", script + workflow)


def test_r2_default_remote_has_no_embedded_credentials():
    import configparser

    config = configparser.ConfigParser()
    config.read(ROOT / ".dvc" / "config", encoding="utf-8")
    assert set(config.sections()) == {"core", '\'remote "r2"\''}
    assert config["core"]["remote"] == "r2"
    r2 = config['\'remote "r2"\'']
    assert r2["url"] == "s3://hydrosight/dvc"
    assert re.fullmatch(r"https://[0-9a-f]{32}\.r2\.cloudflarestorage\.com", r2["endpointurl"])
    assert r2["region"] == "auto"
    for section in config.sections():
        assert not {"access_key_id", "secret_access_key", "session_token"} & set(config[section])


def test_docker_validation_keeps_read_diagnostics_and_strict_gate():
    workflow = _workflow()
    validation = workflow.split("\n  validate:\n", 1)[1].split("\n  publish:\n", 1)[0]
    assert "github.event_name == 'workflow_dispatch'" in validation
    assert "HYDROSIGHT_R2_WRITE_" not in validation
    assert "permissions:\n  contents: read" in workflow
    assert "actions: write" not in validation
    assert "      - .github/workflows/dvc-pipeline.yaml" not in workflow
    entry = (ROOT / "scripts/validate_docker_dvc.sh").read_text()
    assert entry.index("python scripts/diagnose_r2_read.py") < entry.index(
        "bash scripts/verify_dvc_pipeline.sh validate --force-reproduce"
    )
    diagnostic = (ROOT / "scripts/diagnose_r2_read.py").read_text()
    for operation in ("list_objects_v2", "head_object", "get_object"):
        assert operation in diagnostic
    for operation in ("put_object", "delete_object", "upload_file", "dvc push"):
        assert operation not in diagnostic
    compile(diagnostic, "diagnose_r2_read.py", "exec")


def test_publication_reuses_one_image_and_scopes_credentials():
    workflow = _workflow()
    publication = workflow.split("\n  publish:\n", 1)[1]
    helper = (ROOT / "scripts/run_dvc_ci.sh").read_text()
    assert "DOCKER_DEFAULT_PLATFORM: linux/amd64" in publication
    assert "ci_workspace.sh" in helper and "build_workspace" in helper
    helper += (ROOT / "scripts/ci_workspace.sh").read_text()
    assert "compose.dvc.yaml" in helper
    assert 'prepare_workspace_image "$root" "$image"' in helper
    assert "compose build workspace" not in helper
    assert "DVC write requires the exact approved image" in helper
    assert helper.count("compose run --rm --no-deps --pull never -T") == 1
    assert "--no-build --pull" not in helper
    assert helper.count("run_built workspace") == 2  # smoke and upload
    assert "run_built \\" in helper  # reproduction with summary path
    assert "PASS: prebuilt AMD64 container starts without R2 credentials" in helper
    run = helper.split("run_built() {", 1)[1].split("\n}", 1)[0]
    assert run.count("check_image") == 2
    assert 'metadata_hash > "$state/validated-metadata"' in helper
    assert '$(metadata_hash)" == "$(cat "$state/validated-metadata")' in helper
    assert "dvc push -r r2" in helper
    assert helper.index("No changed DVC metadata; publication forbidden.") < helper.index("dvc push -r r2")
    assert "R2 writes require publish on main." in helper
    assert "Main advanced; rerun publication" in helper
    assert "GH_TOKEN" not in helper
    assert "GH_TOKEN" not in publication.split("      - name: Open PR", 1)[0]
    assert "gh auth setup-git" in publication
    assert "bash scripts/verify_dvc_pipeline.sh publish" in (ROOT / "scripts/validate_docker_dvc.sh").read_text()


def test_publication_runner_rejects_local_execution():
    import os
    import subprocess

    env = dict(os.environ, GITHUB_ACTIONS="false")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run_dvc_ci.sh"), "push"],
        env=env, text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Only a GitHub-hosted Actions job" in result.stderr


def test_publication_runner_rejects_non_main_before_docker():
    import os
    import subprocess

    env = dict(os.environ, GITHUB_ACTIONS="true", RUNNER_ENVIRONMENT="github-hosted",
               GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="1", HYDROSIGHT_DVC_OPERATION="publish",
               GITHUB_REF="refs/heads/review")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/run_dvc_ci.sh"), "push"],
        env=env, text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Publication is restricted to main" in result.stderr


def test_native_dvc_data_reproduction_and_status(tmp_path):
    """Use a disposable local DVC project, without credentials or a remote."""
    import os
    import subprocess
    import sys

    import pytest

    pytest.importorskip("dvc")
    env = dict(os.environ, DVC_NO_ANALYTICS="1", HOME=str(tmp_path),
               DVC_SITE_CACHE_DIR=str(tmp_path / "site-cache"))

    def dvc(*args, expected=0):
        result = subprocess.run([sys.executable, "-m", "dvc", *args], cwd=tmp_path,
                                env=env, capture_output=True, text=True)
        assert result.returncode == expected, result.stdout + result.stderr
        return result.stdout

    dvc("init", "--no-scm")
    sample = tmp_path / "input.txt"
    sample.write_text("original")
    dvc("add", sample.name)
    dvc("status", "--quiet", "input.txt.dvc")
    sample.write_text("changed content")
    dvc("status", "--quiet", "input.txt.dvc", expected=1)
    (tmp_path / "dvc.yaml").write_bytes((ROOT / "dvc.yaml").read_bytes())
    terminal = subprocess.check_output(
        ["bash", "-c", 'source scripts/dvc_data_targets.sh; echo "$DATA_TERMINAL_STAGE"'],
        cwd=ROOT, text=True).strip()
    plan = dvc("repro", "--dry", "--force", "--no-run-cache", terminal)
    assert re.findall(r"Running stage '([^']+)'", plan) == [
        "preprocess", "break_history", "spatial_relationships",
        "feature_engineering", "feature_engineering_v4",
    ]
    assert "operational-training" not in plan
    assert not (tmp_path / "dvc.lock").exists()


def test_native_status_blocks_dirty_data_before_upload():
    helper = (ROOT / "scripts/run_dvc_ci.sh").read_text()
    gate = 'dvc status --quiet "${DATA_TARGETS[@]}"'
    assert helper.index("bash -euo pipefail -c") < helper.index(gate) < helper.index("dvc push -r r2")
    assert _script().index(gate) < _script().index("\ndvc repro")
    assert _script().count(gate) == 2


def test_push_cannot_publish_even_on_main():
    import subprocess

    env = dict(GITHUB_ACTIONS="true", RUNNER_ENVIRONMENT="github-hosted",
               GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="1", HYDROSIGHT_DVC_OPERATION="publish",
               GITHUB_REF="refs/heads/main", GITHUB_EVENT_NAME="push")
    result = subprocess.run(["bash", str(ROOT / "scripts/run_dvc_ci.sh"), "push"],
                            env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "requires manual dispatch" in result.stderr


def test_metadata_gate_distinguishes_changes_from_git_errors(tmp_path):
    import os
    import subprocess

    gate = yaml.safe_load(_workflow())["jobs"]["preview"]["steps"][3]["run"]
    output = tmp_path / "output"
    env = dict(os.environ, GITHUB_OUTPUT=str(output))

    def evaluate():
        output.write_text("")
        result = subprocess.run(["bash", "-euc", gate], cwd=tmp_path, env=env,
                                text=True, capture_output=True)
        return result.returncode, output.read_text().strip()

    assert evaluate()[0] != 0
    assert not output.read_text()
    subprocess.run(["git", "init", "-q", "-b", "test"], cwd=tmp_path, check=True)
    lock = tmp_path / "dvc.lock"
    lock.write_text("baseline")
    subprocess.run(["git", "add", "dvc.lock"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "baseline"], cwd=tmp_path, check=True)
    assert evaluate() == (0, "changed=false")
    lock.write_text("new")
    assert evaluate() == (0, "changed=true")


def test_dvc_local_children_do_not_inherit_r2_credentials(tmp_path):
    """Run DVC and EDA shell paths with dummy credentials and no external data commands."""
    import os
    import shutil
    import subprocess

    (tmp_path / "dvc.yaml").touch()
    (tmp_path / ".dvc").mkdir()
    (tmp_path / ".dvc/config").touch()
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/dvc_data_targets.sh", tmp_path / "scripts")
    fixture = tmp_path / "commands.bash"
    fixture.write_text(r"""
git() { return 0; }
uname() { echo x86_64; }
id() { echo 1000; }
probe() {
    bash -c '
        count=0
        for key in AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; do
            if [[ -n "${!key:-}" ]]; then count=$((count+1)); fi
        done
        echo "$1 $count"
    ' _ "$1"
}
python() {
    probe local
    if [[ "$GITHUB_EVENT_NAME" == push ]]; then return 1; fi
}
dvc() {
    case "$1 ${2:-}" in
        "pull "*|"status -c") probe remote ;;
        "status --json") probe local >&2; echo '{}' ;;
        "repro "*|"status --quiet") probe local ;;
        *) return 99 ;;
    esac
}
""")
    for script, args, remote_count, local_count in [
        (SCRIPT, ["validate", "--force-reproduce"], 2, 7),
        (SCRIPT, ["publish"], 1, 6),
        (ROOT / "scripts/retrieve_reviewed_eda_data.sh", [], 1, 3),
    ]:
        output = tmp_path / "output"
        result = subprocess.run(
            ["bash", str(script), *args], cwd=tmp_path, check=True,
            env=dict(PATH=os.environ["PATH"], BASH_ENV=str(fixture), TMPDIR=str(tmp_path),
                     GITHUB_ACTIONS="true", GITHUB_OUTPUT=str(output),
                     GITHUB_EVENT_NAME="push" if not args else "workflow_dispatch",
                     AWS_ACCESS_KEY_ID="a" * 32, AWS_SECRET_ACCESS_KEY="b" * 64,
                     AWS_SESSION_TOKEN="fixture"),
            capture_output=True, text=True, timeout=15,
        )
        lines = result.stdout.splitlines() + result.stderr.splitlines()
        assert [s for s in lines if s.startswith("remote ")] == ["remote 3"] * remote_count
        assert [s for s in lines if s.startswith("local ")] == ["local 0"] * local_count
        if not args:
            assert output.read_text().strip() == "ready=true"

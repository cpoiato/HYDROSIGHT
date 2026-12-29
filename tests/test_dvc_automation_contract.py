"""Regression contracts for selective, reviewed DVC automation.

These checks have no remote access and use only committed workflow sources.
Real-data integration is validated separately by the DVC Actions workflow.
"""

from pathlib import Path
import re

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
    publish_step = workflow.split("      - name: Publish new versioned data to Cloudflare R2", 1)[1].split("\n      - name:", 1)[0]
    pr_step = workflow.split("      - name: Open PR for changed DVC metadata", 1)[1]
    assert "if: github.ref == 'refs/heads/main' && steps.dvc_changes.outputs.changed == 'true' && inputs.operation != 'preview'" in publish_step
    assert "if: github.ref == 'refs/heads/main' && steps.dvc_changes.outputs.changed == 'true' && inputs.operation != 'preview'" in pr_step
    assert "bash scripts/run_dvc_ci.sh push" in publish_step
    assert "gh pr create" in pr_step
    assert "if: inputs.operation == 'preview'" in workflow
    assert "PREVIEW: No changes; real publication would skip dvc push and PR." in workflow
    assert "dvc push" in workflow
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
        assert binding in publication.split("      - name: Reproduce and validate before publishing", 1)[1].split("      - name:", 1)[0]
        assert workflow.count(binding) == 1
        assert binding not in write_step
    for binding in (write_id, write_secret):
        assert binding in write_step
        assert workflow.count(binding) == 1
        assert binding not in validation
    assert "github.ref == 'refs/heads/main'" in write_step
    assert "inputs.operation != 'preview'" in write_step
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
    assert "persist-credentials: false" in publication
    assert "bash scripts/run_dvc_ci.sh build" in publication
    assert "bash scripts/run_dvc_ci.sh reproduce" in publication
    assert "bash scripts/run_dvc_ci.sh push" in publication
    assert "if: always()" in publication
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

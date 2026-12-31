"""Offline checks only. Never access a real bucket in this suite."""
import hashlib
from io import BytesIO
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ClientError

from scripts import read_r2_references as reader
from hydrosight.eda.candidate_notebook import NB14_REVISION

CONFIG = """['remote "r2"']
url = s3://example-test/dvc
endpointurl = https://0123456789abcdef0123456789abcdef.r2.cloudflarestorage.com
region = auto
"""
IDENTITY = {"AWS_ACCESS_KEY_ID": "offline", "AWS_SECRET_ACCESS_KEY": "offline"}


def test_lock_allows_only_three_dvc_targets():
    lock = subprocess.check_output(
        ["git", "show", f"{NB14_REVISION}^:dvc.lock"],
        cwd=reader.ROOT,
        text=True,
    )
    items = tuple(reader.references(lock))
    assert items == (
        ("sector_diameter.parquet", "7c39f48d527b771724c47b30475209b5", 45386),
        ("features.parquet", "5b4a45923e9255f0da076dd48f6fef4e", 457338),
        ("validation_report.json", "dce232309787713e20bb120b960d4dee", 1450),
    )
    with pytest.raises(ValueError):
        tuple(reader.references(lock.replace("sector_diameter.parquet", "other.parquet")))


def test_sdk_scope_and_repeat(tmp_path, monkeypatch):
    data = b"offline"
    digest = hashlib.md5(data, usedforsecurity=False).hexdigest()
    items = [("fixture", digest, len(data))]
    client, bucket, prefix = reader.connect(CONFIG, IDENTITY, items)
    sent = []

    def send(request):
        sent.append((request.method, request.url))
        return AWSResponse(request.url, 200, {"content-length": str(len(data))}, BytesIO(data))

    monkeypatch.setattr(client._endpoint.http_session, "send", send)
    reader.retrieve(tmp_path, items, lambda: (client, bucket, prefix))
    reader.retrieve(tmp_path, items, lambda: pytest.fail("unexpected second download"))
    assert (tmp_path / "fixture").read_bytes() == data
    with pytest.raises(PermissionError):
        client.get_object(Bucket=bucket, Key="other")
    with pytest.raises(PermissionError):
        client.list_objects_v2(Bucket=bucket)
    with pytest.raises(PermissionError):
        client.head_object(Bucket=bucket, Key=reader.object_key(prefix, digest))
    assert sent == [("GET", f"{client.meta.endpoint_url}/{bucket}/dvc/files/md5/{digest[:2]}/{digest[2:]}")]


@pytest.mark.parametrize("content", [b"x", b"bad", b"more"])
def test_mismatch_preserves_files(tmp_path, content):
    old = tmp_path / "existing"
    old.write_bytes(content)
    digest = hashlib.md5(b"abc", usedforsecurity=False).hexdigest()
    client = Mock()
    client.get_object.return_value = {"Body": BytesIO(b"abc")}
    items = [("new", digest, 3), ("existing", digest, 3)]
    with pytest.raises(ValueError, match="mismatch"):
        reader.retrieve(tmp_path, items, lambda: (client, "test", "dvc"))
    assert old.read_bytes() == content
    assert not (tmp_path / "new").exists()


def test_denied_and_bad_endpoint(tmp_path):
    with pytest.raises(ValueError):
        reader.connect(CONFIG.replace("https://", "http://"), IDENTITY, ())
    client = Mock()
    client.get_object.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
    with pytest.raises(ClientError):
        reader.retrieve(tmp_path, [("fixture", "a" * 32, 1)], lambda: (client, "test", "dvc"))
    assert not list(tmp_path.iterdir())


def test_controller_reuses_worker_without_inheriting_host_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "ROOT", tmp_path / "revision")
    python = tmp_path / "gpu/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("AWS_SESSION_TOKEN", "ignore")
    run = Mock()
    monkeypatch.setattr(reader, "subprocess", SimpleNamespace(run=run))
    reader.colab(lambda key: "test-only", True)
    args, kwargs = run.call_args
    assert args[0] == [str(python), "-I", reader.__file__]
    assert set(kwargs["env"]) == {"HOME", "PATH", "HYDROSIGHT_CANDIDATE_WORKSPACE",
                                  "HYDROSIGHT_R2_READ_ACCESS_KEY_ID",
                                  "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY"}
    assert "test-only" not in str(args)


def test_new_runtime_prepares_only_locked_wheels_before_reading_secrets(tmp_path, monkeypatch):
    project = tmp_path / "revision"
    project.mkdir()
    (project / "uv.lock").write_bytes((reader.ROOT / "uv.lock").read_bytes())
    monkeypatch.setattr(reader, "ROOT", project)
    events = []

    def run(cmd, *, env, check, **kwargs):
        if "pip" in cmd:
            assert set(env) == {"HOME", "PATH"}
            assert "--require-hashes" in cmd and "--no-deps" in cmd and "--target" in cmd
            lines = reader.Path(cmd[-1]).read_text().splitlines()
            assert len(lines) == 6 and all("--hash=sha256:" in line for line in lines)
            events.append("install")
        else:
            assert cmd == [reader.sys.executable, "-S", reader.__file__]
            assert env["HYDROSIGHT_CANDIDATE_WORKSPACE"] == str(tmp_path / "hydrosight-candidate")
            assert env["HYDROSIGHT_R2_READ_ACCESS_KEY_ID"] == "test-only"
            events.append("read")

    monkeypatch.setattr(reader, "subprocess", SimpleNamespace(run=run))
    reader.colab(lambda key: events.append("credential") or "test-only", False)
    assert events == ["install", "credential", "credential", "read"]

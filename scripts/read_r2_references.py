"""Read only the three phase 7.2 DVC objects from the Notebook 14 snapshot."""
import configparser
from contextlib import closing
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (
    "data/pipeline/spatial_relationships/sector_diameter.parquet",
    "data/pipeline/feature_engineering/features.parquet",
    "data/pipeline/feature_engineering/validation_report.json",
)


def temporary_reader(folder, env):
    """Install only the locked reader dependencies in a fresh Colab session."""
    packages = {"botocore", "jmespath", "python-dateutil", "six", "urllib3", "pyyaml"}
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    selected = [p for p in lock["package"] if p["name"] in packages]
    if len(selected) != len(packages) or {p["name"] for p in selected} != packages:
        raise ValueError("Unexpected reader dependency selection.")
    requirements = folder / "requirements.txt"
    requirements.write_text("\n".join(
        f"{p['name']}=={p['version']} " + " ".join("--hash=" + w["hash"] for w in p["wheels"])
        for p in selected
    ))
    deps = folder / "deps"
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--no-cache-dir", "--no-deps", "--only-binary=:all:", "--require-hashes",
                    "--target", str(deps), "-r", str(requirements)], env=dict(env), check=True)
    env["PYTHONPATH"] = str(deps)
    return [sys.executable, "-S"]


def colab(secret, gpu):
    """Use the idle course worker or an isolated reader. No Drive mount required."""
    python = ROOT.parent / ("gpu" if gpu else "cpu") / "bin/python"
    names = ("HYDROSIGHT_R2_READ_ACCESS_KEY_ID", "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY")
    env = {key: os.environ[key] for key in ("PATH", "HOME")}
    with TemporaryDirectory() as folder:
        cmd = [str(python), "-I"] if python.is_file() else temporary_reader(Path(folder), env)
        env["HYDROSIGHT_CANDIDATE_WORKSPACE"] = str(ROOT.parent / "hydrosight-candidate")
        env.update({name: secret(name) for name in names})
        subprocess.run([*cmd, __file__], check=True, cwd=ROOT, env=env)


def references(lock):
    import yaml

    stages = yaml.safe_load(lock)["stages"]
    entries = [dep for stage in stages.values() for dep in stage.get("deps", [])]
    for target in TARGETS:
        matches = {(dep["md5"], dep["size"]) for dep in entries if dep["path"] == target}
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous DVC reference for {target}")
        digest, size = matches.pop()
        if not re.fullmatch("[0-9a-f]{32}", digest) or not 0 < size < 1_000_000:
            raise ValueError(f"Invalid DVC reference for {target}")
        yield Path(target).name, digest, size


def object_key(prefix, digest):
    return f"{prefix}/files/md5/{digest[:2]}/{digest[2:]}".lstrip("/")


def connect(config, identity, items):
    from botocore.config import Config
    from botocore.session import get_session

    parser = configparser.ConfigParser(interpolation=None)
    parser.read_string(config)
    remote = parser['\'remote "r2"\'']
    location = urlsplit(remote["url"])
    endpoint = remote["endpointurl"]
    if (not re.fullmatch(r"https://[a-f0-9]{32}\.r2\.cloudflarestorage\.com", endpoint)
            or location.scheme != "s3" or not location.netloc):
        raise ValueError("Unexpected R2 configuration.")
    client = get_session().create_client(
        "s3", endpoint_url=endpoint, region_name=remote["region"],
        aws_access_key_id=identity["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=identity["AWS_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                      retries={"total_max_attempts": 1}, connect_timeout=10, read_timeout=30),
    )
    prefix = location.path.strip("/")
    allowed = {f"{endpoint}/{location.netloc}/{object_key(prefix, md5)}"
               for _, md5, _ in items}

    def check_request(request, **kwargs):
        # This also rejects implicit SDK discovery requests and redirects.
        if request.method != "GET" or request.url not in allowed:
            raise PermissionError("Request outside the reference set.")

    client.meta.events.register_first("before-send.s3", check_request)
    return client, location.netloc, prefix


def retrieve(folder, items, open_remote):
    """Stage verified bytes in memory. Never replace an existing reference."""
    pending = {}
    remote = None
    for name, digest, size in items:
        path = folder / name
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink for {name}")
        if path.exists():
            with path.open("rb") as stream:
                data = stream.read(size + 1)
        else:
            if remote is None:
                remote = open_remote()
            client, bucket, prefix = remote
            key = object_key(prefix, digest)
            response = client.get_object(Bucket=bucket, Key=key)
            with closing(response["Body"]) as body:
                data = body.read(size + 1)
            pending[path] = data
        if len(data) != size or hashlib.md5(data, usedforsecurity=False).hexdigest() != digest:
            raise ValueError(f"Size or MD5 mismatch for {name}")
        print("Verified", "R2" if path in pending else "local", name, size, digest)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    for path, data in pending.items():
        with path.open("xb") as stream:
            stream.write(data)
    print("Verified reference directory:", folder)


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from hydrosight.eda.candidate_notebook import BRANCH, NB14_REVISION, credentials, git

    if git(ROOT, "branch", "--show-current") != BRANCH:
        raise ValueError("Use the candidate branch.")
    git(ROOT, "diff", "--quiet", "HEAD", "--")
    git(ROOT, "merge-base", "--is-ancestor", NB14_REVISION, "HEAD")
    # Read the committed lock from the pinned checkout. Never parse the
    # working-tree lock because dvc repro may rewrite it before this reader
    # runs. The committed lock is the verified equivalent snapshot for this
    # branch revision.
    items = tuple(references(git(ROOT, "show", "HEAD:dvc.lock")))
    config = git(ROOT, "show", f"{NB14_REVISION}:.dvc/config")
    if sys.argv[1:]:
        raise ValueError("No command-line arguments accepted.")
    base = Path(os.environ.get("HYDROSIGHT_CANDIDATE_WORKSPACE",
                               Path.home() / ".cache/hydrosight-candidate"))
    folder = base / "phase-7.2" / NB14_REVISION
    if ("hydrosight-candidate" not in base.resolve().parts
            or folder.resolve() != folder or folder.is_relative_to(ROOT)):
        raise ValueError("Use an isolated private candidate directory.")
    retrieve(folder, items, lambda: connect(config, credentials(), items))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Never log service messages, request headers or credential material.
        status = getattr(error, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
        detail = f"HTTP {status}" if isinstance(status, int) else type(error).__name__
        if str(error) == "Missing read-only R2 credentials.":
            detail = str(error)
        raise SystemExit(f"Reference retrieval stopped ({detail}).") from None

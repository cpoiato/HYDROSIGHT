"""Check the installed Docker dependency set and record artifact hashes.

The constraints remain the single version authority. A pip installation report
is evidence, not a pre-approved hash lock. Do not change operational datasets.
"""
import importlib.metadata
import json
from pathlib import Path
import re
import sys


def canonical_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def verify(constraints, report, installed):
    expected = {}
    for line in constraints.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==", 1)
        key = canonical_name(name)
        if key in expected:
            raise ValueError(f"Duplicate constraint: {key}")
        expected[key] = version
    actual = {canonical_name(name): version for name, version in installed.items()
              if canonical_name(name) != "pip"}
    # tzdata is a platform-dependent dependency; the reviewed Linux image
    # can use the operating system's time zone data instead.
    missing = set(expected) - set(actual) - {"tzdata"}
    unexpected = set(actual) - set(expected)
    mismatched = {name: (expected[name], actual[name]) for name in set(actual) & set(expected)
                  if expected[name] != actual[name]}
    if missing or unexpected or mismatched:
        raise ValueError(f"Dependency drift: missing={sorted(missing)}, unexpected={sorted(unexpected)}, mismatched={mismatched}")
    artifacts = {}
    for item in report["install"]:
        name = canonical_name(item["metadata"]["name"])
        version = item["metadata"]["version"]
        digest = item["download_info"]["archive_info"]["hashes"]["sha256"]
        if name in artifacts or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid artifact evidence: {name}")
        if actual.get(name) != version:
            raise ValueError(f"Installation report mismatch: {name}")
        artifacts[name] = {"version": version, "sha256": digest}
    if set(artifacts) != set(actual):
        raise ValueError("Installation report does not cover all installed dependencies")
    return artifacts


def main():
    constraints_path, report_path = map(Path, sys.argv[1:])
    installed = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
    artifacts = verify(constraints_path.read_text(), json.loads(report_path.read_text()), installed)
    print("DOCKER_DEPENDENCY_ARTIFACTS", json.dumps(artifacts, sort_keys=True))
    print(f"PASS: {len(artifacts)} installed dependencies match reviewed version constraints and have SHA-256 artifact evidence")


if __name__ == "__main__":
    main()

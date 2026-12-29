"""Verify the candidate interpreter and every dependency selected from uv.lock."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import argparse
import subprocess
import sys

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def verify(*, gpu_detection=False):
    expected_python = (ROOT / ".python-version").read_text().strip()
    actual_python = ".".join(map(str, sys.version_info[:3]))
    if actual_python != expected_python:
        raise RuntimeError(f"Expected Python {expected_python}; found {actual_python}")
    command = ["uv", "export", "--locked", "--offline", "--no-hashes",
               "--no-emit-project", "--format", "requirements-txt",
               "--python", sys.executable]
    if gpu_detection:
        command += ["--extra", "gpu-detection"]
    requirements = subprocess.check_output(command, cwd=ROOT, text=True)
    count = verify_requirements(requirements)
    print(f"Python {actual_python}; {count} locked distributions verified.")


def verify_requirements(requirements):
    mismatches = []
    count = 0
    for line in requirements.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        count += 1
        try:
            installed = version(requirement.name)
        except PackageNotFoundError:
            installed = None
        if installed is None or not requirement.specifier.contains(installed, prereleases=True):
            mismatches.append(f"{requirement.name}: {installed} (expected {requirement.specifier})")
    if mismatches:
        raise RuntimeError("Candidate environment mismatch:\n" + "\n".join(mismatches))
    if not count:
        raise RuntimeError("No locked dependencies for this platform.")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-detection", action="store_true")
    verify(gpu_detection=parser.parse_args().gpu_detection)

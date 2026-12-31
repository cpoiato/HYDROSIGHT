"""Prepare the active Colab interpreter from the shared lock, only if needed."""
import argparse
import importlib
import os
import signal
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
import tempfile

from verify_environment import ROOT, verify_requirements

UV_VERSION = "0.13.15"
RESTART_REQUIRED = 10


def prepare(*, gpu_detection=False):
    expected = (ROOT / ".python-version").read_text().strip()
    if ".".join(map(str, sys.version_info[:3])) != expected:
        raise RuntimeError(f"Select a Colab runtime with Python {expected}.")

    try:
        installed_uv = version("uv")
    except PackageNotFoundError:
        installed_uv = None
    if installed_uv != UV_VERSION:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", f"uv=={UV_VERSION}"],
            check=True,
        )

    export = [sys.executable, "-m", "uv", "export", "--locked",
              "--no-emit-project", "--format", "requirements-txt",
              "--python", sys.executable]
    if gpu_detection:
        export.extend(["--extra", "gpu-detection"])
    requirements = subprocess.check_output(
        [*export, "--no-hashes"], cwd=ROOT, text=True,
    )
    changed = False
    try:
        verify_requirements(requirements)
    except RuntimeError:
        # pip keeps already-satisfied versions; hashes come from the same lock.
        with tempfile.TemporaryDirectory() as temporary:
            locked = Path(temporary) / "requirements.txt"
            subprocess.run([*export, "--output-file", str(locked)], cwd=ROOT, check=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--require-hashes",
                 "-r", str(locked)], check=True,
            )
        verify_requirements(requirements)
        changed = True

    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    print(f"Python {expected}; {verify_requirements(requirements)} locked distributions verified.")
    return RESTART_REQUIRED if changed else 0


def prepare_kernel():
    """Restart hosted Colab only if installation replaced an imported file."""
    def loaded_files():
        files = {}
        for module in tuple(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if isinstance(path, str) and os.path.isfile(path):
                stat = os.stat(path)
                files[path] = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        return files

    before = loaded_files()
    command = [sys.executable, str(ROOT / "scripts/prepare_colab.py")]
    if os.environ.get("HYDROSIGHT_GPU_DETECTION") == "1":
        command.append("--gpu-detection")
    result = subprocess.run(command)
    if result.returncode == RESTART_REQUIRED:
        after = loaded_files()
        if any(after.get(path) != state for path, state in before.items()):
            if "google.colab" not in sys.modules or "hydrosight" in sys.modules:
                raise RuntimeError("Save your work, restart the session and run all cells again.")
            print("Loaded dependencies changed. Reconnect and run all cells again.", flush=True)
            os.kill(os.getpid(), signal.SIGTERM)
            raise RuntimeError("Restart the Colab session before continuing.")
    else:
        result.check_returncode()
    importlib.invalidate_caches()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-detection", action="store_true")
    sys.exit(prepare(gpu_detection=parser.parse_args().gpu_detection))

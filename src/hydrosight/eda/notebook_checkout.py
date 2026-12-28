"""Resolve a research notebook to its approved Git/DVC snapshot before imports.

Loaded directly from the fetched main revision by Colab, using only the
standard library. Only hydrosight.modeling has a separate pinned revision.
All other modules, requirements and DVC metadata come from the snapshot.
"""
from __future__ import annotations

import subprocess
import sys
from importlib.machinery import PathFinder
from pathlib import Path
from tempfile import TemporaryDirectory

# A Git revision identifies the exact dvc.lock and code together.
V1 = "342a67f485ed892ccedc032af83fdeab627ebb88"
V2 = "32ec38edf411ceee5e3d137d19060d3baaca8e69"
V3 = "46bf83746be1646b2e00bef26f6d6ecc9a0d6c4f"
NOTEBOOK_REVISIONS = {**dict.fromkeys(range(1, 11), V1), 11: V2, 12: V2, 13: V3, 14: V3}

# Pinned modeling package for notebook evaluation. Never resolve modeling from a moving main branch.
MODELING_REVISION = "40628c0c36dddd133bd45b6ea0c5fda54c16ab76"
# New notebooks have independent pins. Fill the Notebook 14 entry in a
# subsequent approval commit, after the refactored package has a real SHA.
NOTEBOOK_MODELING_REVISIONS = {14: "4713c2d9b2afd902db1a97bb723dfcae711294eb"}


def modeling_revision(notebook_id: int) -> str:
    """Resolve a notebook's immutable modeling commit, without a moving fallback."""
    if notebook_id not in NOTEBOOK_REVISIONS:
        raise ValueError(f"No approved snapshot for notebook {notebook_id}")
    revision = NOTEBOOK_MODELING_REVISIONS.get(
        notebook_id, MODELING_REVISION if notebook_id <= 13 else None,
    )
    if revision is None:
        raise RuntimeError(f"Notebook {notebook_id} modeling revision is not approved yet.")
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("Expected a full modeling commit SHA.")
    return revision


class _ModelingFinder:
    """Expose only the pinned package after Colab adds the snapshot's src path."""

    package = "hydrosight.modeling"

    def __init__(self, root: Path, revision: str):
        self.root = root
        self.revision = revision
        self.directory = None

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.package:
            return None
        if not path or Path(path[0]).resolve() != self.root / "src/hydrosight":
            raise ImportError("Unexpected HYDROSIGHT checkout. Restart the Colab runtime.")

        # Defer all work until the first modeling import, after dependency setup.
        if self.directory is None:
            git_options = {"cwd": self.root, "check": True}
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", self.revision, "refs/remotes/origin/main"],
                **git_options,
            )
            directory = TemporaryDirectory(prefix="hydrosight-modeling-")
            archive = Path(directory.name) / "modeling.zip"
            subprocess.run(
                ["git", "archive", "--format=zip", "-o", str(archive),
                 self.revision, "src/hydrosight/modeling"],
                **git_options,
            )
            self.directory = directory

        package_root = Path(self.directory.name) / "modeling.zip/src/hydrosight"
        spec = PathFinder.find_spec(fullname, [str(package_root)])
        if spec is None:
            raise ImportError("The approved modeling package is unavailable.")
        return spec


def _enable_modeling(root: Path, revision: str) -> None:
    # Colab executes this file again on each initialization, creating a new class.
    for finder in sys.meta_path:
        if getattr(finder, "package", None) != _ModelingFinder.package:
            continue
        if finder.root == root and finder.revision == revision:
            return
        raise RuntimeError("Restart the Colab runtime before changing the modeling revision.")
    if _ModelingFinder.package in sys.modules:
        raise RuntimeError("Restart the Colab runtime before loading pinned modeling code.")
    sys.meta_path.insert(0, _ModelingFinder(root, revision))


def select_notebook_revision(root: Path, notebook_id: int) -> str:
    """Select the recorded snapshot, without modifying tracked local work."""
    if notebook_id not in NOTEBOOK_REVISIONS:
        raise ValueError(f"No approved snapshot for notebook {notebook_id}")
    expected = NOTEBOOK_REVISIONS[notebook_id]
    revision = modeling_revision(notebook_id)
    root = root.resolve()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    actual = git("rev-parse", "HEAD")
    branch = git("branch", "--show-current")
    if branch not in ("main", ""):
        raise RuntimeError("Use the dedicated Colab checkout or a fresh runtime.")
    if not branch and actual not in NOTEBOOK_REVISIONS.values():
        raise RuntimeError("Unrecognized detached checkout; use a fresh Colab runtime.")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)
    # Do not switch code underneath modules already imported into the kernel.
    if actual != expected and any(
        name == "hydrosight" or name.startswith("hydrosight.")
        for name in sys.modules
    ):
        raise RuntimeError("Restart the Colab runtime before switching snapshots.")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", expected, "refs/remotes/origin/main"],
        cwd=root, check=True,
    )
    if actual != expected or branch:
        subprocess.run(["git", "switch", "--detach", expected], cwd=root, check=True)
    if git("rev-parse", "HEAD") != expected:
        raise RuntimeError("Notebook checkout differs from its approved revision.")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)
    # The Git tree must contain the exact versioned DVC lock, not a fallback.
    git("rev-parse", "HEAD:dvc.lock")
    _enable_modeling(root, revision)
    return expected

"""Resolve a research notebook to its approved Git/DVC snapshot before imports.

Loaded directly from the fetched main revision by Colab, using only the
standard library. The historical checkout supplies all scientific modules,
requirements and DVC metadata. Never called by the operational parity audit.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# A Git revision identifies the exact dvc.lock and code together.
V1 = "342a67f485ed892ccedc032af83fdeab627ebb88"
V2 = "32ec38edf411ceee5e3d137d19060d3baaca8e69"
V3 = "46bf83746be1646b2e00bef26f6d6ecc9a0d6c4f"
NOTEBOOK_REVISIONS = {**dict.fromkeys(range(1, 11), V1), 11: V2, 12: V2, 13: V3}


def select_notebook_revision(root: Path, notebook_id: int) -> str:
    """Select the recorded snapshot, without modifying tracked local work."""
    if notebook_id not in NOTEBOOK_REVISIONS:
        raise ValueError(f"No approved snapshot for notebook {notebook_id}")
    expected = NOTEBOOK_REVISIONS[notebook_id]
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
    return expected

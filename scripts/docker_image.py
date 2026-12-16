"""Single source of truth for the reviewed development image reference.

The lock is added only after a real successful GHCR publication.
No mutable tag or guessed digest may substitute for a matching lock.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "ghcr.io/cpoiato/hydrosight-dev"
LOCK = "docker/approved-image.json"
# Exact build inputs of the development target; the lock itself is excluded.
RECIPE_FILES = (
    ".dockerignore", "Dockerfile", "requirements-eda.txt", "requirements-dev.txt",
    "docker/constraints-py313.txt", "docker/verify_dependencies.py",
)


def recipe_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for name in sorted(RECIPE_FILES):
        content = (root / name).read_bytes()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def approved_reference(root: Path) -> str | None:
    path = root / LOCK
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if set(record) != {"image", "recipe_sha256", "source_commit", "validation_run"}:
        raise ValueError("Invalid approved image record fields")
    if not re.fullmatch(re.escape(REGISTRY) + r"@sha256:[0-9a-f]{64}", record["image"]):
        raise ValueError("Approved image must be the canonical GHCR digest")
    if not re.fullmatch(r"[0-9a-f]{64}", record["recipe_sha256"]):
        raise ValueError("Invalid recipe fingerprint")
    if not re.fullmatch(r"[0-9a-f]{40}", record["source_commit"]):
        raise ValueError("Invalid publication commit")
    if type(record["validation_run"]) is not int or record["validation_run"] <= 0:
        raise ValueError("Invalid publication run")
    if record["recipe_sha256"] != recipe_digest(root):
        return None
    return record["image"]


def main():
    if sys.argv[1:] == ["recipe"]:
        print(recipe_digest(ROOT))
    elif sys.argv[1:] == ["resolve"]:
        reference = approved_reference(ROOT)
        if reference is None:
            print("No approved image for this recipe.", file=sys.stderr)
            return 3
        print(reference)
    elif len(sys.argv) == 5 and sys.argv[1] == "record":
        reference, commit, run = sys.argv[2:]
        if not re.fullmatch(re.escape(REGISTRY) + r"@sha256:[0-9a-f]{64}", reference):
            raise ValueError("Invalid published digest")
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or not run.isdecimal() or int(run) <= 0:
            raise ValueError("Invalid publication provenance")
        print(json.dumps({"image": reference, "recipe_sha256": recipe_digest(ROOT),
                          "source_commit": commit, "validation_run": int(run)}, indent=2))
    else:
        raise SystemExit("Usage: docker_image.py recipe|resolve|record IMAGE COMMIT RUN")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Candidate Python environment (phase 7.1)

This is the dependency modernization candidate, not a scientific or operational
release. `.python-version` specifies the common interpreter. `pyproject.toml`
declares dependencies and `uv.lock` is the only resolved dependency source for
the candidate. The optional `gpu-detection` extra is for Notebook 11 / CUDA
inspection and uses the same lock. Do not install or upgrade individual research
packages separately.

The original requirements files, Docker image recipe, approved-image record,
historical notebook checkout pins and results are retained **only for historical
reproduction and the approved delivery path**. They must not be combined with
the candidate lock. Do not reuse historical model caches, pickle/joblib artifacts,
MLflow stores or DVC output paths for candidate execution. In particular, the
approved XGBoost artifact remains tied to its original environment.

## PyCharm on macOS

From a separate checkout of the refactoring branch, install uv 0.13.15 using your
normal package installation process. Install Apple's Command Line Tools and
Homebrew `libomp` if required by the native estimators.

```sh
uv python install 3.13.18
UV_PROJECT_ENVIRONMENT=.venv-candidate uv sync --locked --python 3.13.18
.venv-candidate/bin/python scripts/verify_environment.py
uv pip check --python .venv-candidate/bin/python
```

Select `.venv-candidate/bin/python` as the local PyCharm interpreter. This
uses macOS/ARM64, not Docker. Install the optional GPU detection extra only if
needed (append `--extra gpu-detection` to the sync command and
`--gpu-detection` to the verification command). Do not overwrite the old venv.
For Notebook 11 on macOS, CUDA is not available.

## Google Colab

Use a disposable runtime, a separate checkout of this branch, and the actual
notebook kernel. Do not run these commands in the original Drive notebooks.
Run the following setup before importing scientific libraries. Use the
repository directory containing this lock, not a historical detached snapshot.
The branch checkout must already exist; do not put credentials in a cell.

```python
import subprocess
import sys
from pathlib import Path

candidate_root = Path("/content/HYDROSIGHT-candidate")
expected = (candidate_root / ".python-version").read_text().strip()
if ".".join(map(str, sys.version_info[:3])) != expected:
    raise RuntimeError(f"Select a Colab runtime with Python {expected} first.")

subprocess.run([sys.executable, "-m", "pip", "install", "uv==0.13.15"], check=True)
lock_export = "/tmp/hydrosight-candidate-requirements.txt"
subprocess.run(
    ["uv", "export", "--locked", "--no-emit-project",
     "--format", "requirements-txt", "--output-file", lock_export,
     "--python", sys.executable],
    cwd=candidate_root, check=True,
)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--require-hashes", "-r", lock_export],
    check=True,
)
```

For the optional GPU profile add `--extra gpu-detection` to the export.
Restart the runtime session (not a factory reset) after installation. Then,
before any data loading, run:

```python
import subprocess
import sys
from pathlib import Path

candidate_root = Path("/content/HYDROSIGHT-candidate")
subprocess.run(
    [sys.executable, str(candidate_root / "scripts/verify_environment.py")],
    check=True,
)
subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
```

Add `--gpu-detection` to the verifier when the extra is installed. A conflict
with an unrelated Colab preinstalled package is still a failed preflight; do
not ignore it or proceed with mixed imported versions. Colab controls the
interpreter patch, CUDA driver and notebook transport packages. No automatic
runtime downgrade or global environment replacement is performed.

The numbered notebooks' existing setup cells intentionally retain historical
pins. In particular, 01–08 install historical requirements; 09–13 call the
historical Drive bootstrap; 14 uses a fixed Git commit and installs its old
requirements. These setup cells must **not** be run after the candidate
installation. The candidate preflight is a separate entry point; use the
existing offline EDA and development-only replay procedures on verified
snapshot inputs. Do not substitute a current DVC lock for the V1–V3 snapshot
locks. A complete candidate notebook bootstrap and real-input replay remain
gated by the phase 7 evidence gaps. No archived output is presented as a
candidate result. Notebook 15 and the reserved evaluation are out of scope.

## Docker (Linux)

Build a candidate-only image. The existing Dockerfile and approved image
record remain unchanged; the candidate uses the same lock as PyCharm and
Colab. No registry push or deployment is part of this procedure.

```sh
docker build -f docker/Dockerfile.candidate -t hydrosight-candidate:local .
docker run --rm --network none --read-only --tmpfs /tmp:mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges \
  -e HYDROSIGHT_REQUIRE_RESEARCH_MODELS=1 \
  -v "$PWD:/workspace:ro" hydrosight-candidate:local \
  bash -ec 'python scripts/verify_environment.py && python -m pytest -q -p no:cacheprovider --ignore=tests/test_final_validation.py'
```

The candidate CI check builds and runs the same offline image without
credentials or publication. The historical approved CI/delivery path is not
repointed. The Python base tag must be resolved and the exact image digest
recorded during candidate validation; do not reuse the previously approved
digest or publish it as a new approval.

For a separate disposable MLflow/PostgreSQL review only, use an independent
password and the candidate project/volumes. Do not use the historical
`.env.mlflow`, existing database, or production tracking URI.

```sh
MLFLOW_PORT=5051 docker compose -p hydrosight-mlflow-candidate \
  -f compose.mlflow.yaml -f compose.mlflow.candidate.yaml up --build
```

The caller must supply `MLFLOW_DB_PASSWORD` for this new database. The
candidate image uses MLflow from `uv.lock`, not the historical Docker build
argument. Stop the isolated project after review. Do not promote or migrate
historical models or runs.

## Acceptance gates

- Verify the complete resolved environments and interpreter patch on all three
  platforms; record architecture, GEOS, GDAL/PROJ, BLAS and CUDA details.
- Run the regression suite excluding the reserved evaluation. Real inputs
  must be independently verified against the locked snapshots. Do not
  overwrite any archived results or reuse incompatible serialized models.
- Compare the six DVC output identifiers, the V1–V4 development protocol,
  monthly ranking and subgroup metrics, and the 64 archived Notebook 14
  rows against new evidence. Preserve the rupture cutoff of 2000.
- Verify an isolated MLflow import twice with the same reviewed payload and
  verify operational behavior without publication or production access.
- Report numerical differences rather than changing thresholds or model
  settings to manufacture parity. New library versions do not establish
  scientific equivalence or approval for delivery.

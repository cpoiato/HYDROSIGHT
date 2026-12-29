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

## PyCharm on macOS: Docker is the development interpreter

Keep the historical local venv untouched. Use a separate, **full-history**
checkout of `refactor/course-simplification` (not a shallow clone; the
notebooks require the immutable ancestor commits). Docker Desktop must be running.

```sh
git clone --single-branch --branch refactor/course-simplification \
  https://github.com/cpoiato/HYDROSIGHT.git HYDROSIGHT-candidate
cd HYDROSIGHT-candidate
docker compose --env-file /dev/null -f compose.candidate.yaml up -d --build
docker compose --env-file /dev/null -f compose.candidate.yaml exec workspace python scripts/verify_environment.py
```

The service is Linux AMD64 to match the Colab CPU architecture and candidate
CI image. Apple Silicon may emulate AMD64, which is slower than native ARM64.
No local Python or Homebrew packages are needed for candidate execution.
For terminal-based development, `bash scripts/run_docker_dev.sh` now opens
the same candidate service. The explicit `--historical` option retains the
previous approved image path without rebuilding it.

In PyCharm select the Docker Compose Python interpreter using
`compose.candidate.yaml`, service `workspace`, and interpreter
`/opt/hydrosight/venv/bin/python`. Map the checkout to `/workspace`.
For notebooks, connect to the existing Jupyter server in that same service.
Get its local authenticated URL from:

```sh
docker compose --env-file /dev/null -f compose.candidate.yaml logs workspace
```

Use the localhost URL and token in PyCharm's existing Jupyter server
configuration. Do not share the token. The server is bound to host loopback
only and uses the Python 3 kernel from the locked container. If the IDE
cannot configure a Docker Compose interpreter, the authenticated Jupyter
server still provides the container notebook kernel. Check a notebook cell:

```python
import sys, platform
print(sys.executable, sys.version, platform.system(), platform.machine())
```

Expected: `/opt/hydrosight/venv/bin/python`, Python 3.13.18, Linux, x86_64.
The candidate helper rejects an ordinary macOS/local Python kernel.

To avoid saving execution outputs into tracked notebook files, run a disposable
copy of the chosen notebook in `.candidate-notebooks/` (Git-ignored). For example:

```sh
mkdir -p .candidate-notebooks
cp src/hydrosight/eda/notebooks/01_eda_water_breaks.ipynb .candidate-notebooks/
```

Open the copied notebook in PyCharm with the container kernel. Keep the
tracked branch checkout clean; use a separate copy in Colab as well.

Provide only the reviewed R2 read credentials through
`HYDROSIGHT_R2_READ_ACCESS_KEY_ID` and
`HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY` in the host shell before starting the
workspace, if a notebook needs locked inputs. No credentials are needed
for offline tests. Do not mount the old venv, historical model cache,
Docker socket, or historical MLflow database.

Stop the workspace with `docker compose --env-file /dev/null -f compose.candidate.yaml down`.
The separate candidate volume is retained for safe resumption.

If an existing candidate image reports `Permission denied` for
`/tmp/.cache/uv`, update the refactor checkout and rebuild it. The Dockerfile
now places the uv cache directly under the writable `/tmp` directory and
removes the build-time cache before switching to the non-root user.
For a one-off check on the old image, use:

```sh
docker compose --env-file /dev/null -f compose.candidate.yaml exec \
  -e UV_CACHE_DIR=/tmp/hydrosight-uv-cache \
  workspace python scripts/verify_environment.py
```

## Google Colab

Use a disposable runtime, a separate checkout of this branch, and the actual
notebook kernel. Do not run these commands in the original Drive notebooks.
Run the following setup before importing scientific libraries. Use the
repository directory containing this lock, not a historical detached snapshot.
Clone the full branch into `/content/HYDROSIGHT-candidate` using the existing read-only GitHub authorization mechanism. Do not put the token into a cell or URL, and do not use a shallow clone.

```python
import base64
import os
import subprocess
import sys
from pathlib import Path
from google.colab import userdata

candidate_root = Path("/content/HYDROSIGHT-candidate")
if not candidate_root.exists():
    token = userdata.get("HYDROSIGHT_GITHUB_TOKEN")
    if not token:
        raise RuntimeError("Missing read-only GitHub token.")
    authorization = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    git_env = {**os.environ, "GIT_CONFIG_COUNT": "1",
               "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
               "GIT_CONFIG_VALUE_0": f"Authorization: Basic {authorization}",
               "GIT_TERMINAL_PROMPT": "0"}
    try:
        subprocess.run(
            ["git", "clone", "--single-branch", "--branch",
             "refactor/course-simplification",
             "https://github.com/cpoiato/HYDROSIGHT.git", str(candidate_root)],
            env=git_env, check=True,
        )
    finally:
        del token, authorization, git_env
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

The numbered branch notebooks 01–14 now use the shared
`hydrosight.eda.candidate_notebook` setup. Every notebook verifies the exact
Python and lock in the executing kernel before pulling data or importing
estimators. Notebook 11 uses CPU by default; to use the optional locked
GPU-detection extra, export it as described above, verify it, then set
`os.environ["HYDROSIGHT_GPU_DETECTION"] = "1"` in the kernel before setup.
The local Docker workspace is CPU-only.

The setup uses branch source code and separate local Git clones at the
original V1, V2, V3 and Notebook 14 data revisions. It never switches the
code checkout or reads the original Drive bootstrap. Historical data
targets, DVC lock checks, model configurations and scientific cells are
retained. Only the numbered branch copies are changed; use the verified
historical backups for exact original-runtime reproduction.

Candidate data and caches are isolated by the full code commit and lock
SHA-256. By default the Docker service persists its dedicated volume;
Colab uses a disposable local candidate directory. For explicitly reviewed
parallel/resume work across runtimes, manually mount a separate candidate
cache directory named `hydrosight-candidate` (never the historical
`HYDROSIGHT` Drive directory) and set
`HYDROSIGHT_CANDIDATE_CACHE_DIR` to that directory before setup.
Use the same code revision and lock and avoid running the same job
concurrently. A local Notebook 13 worker may now prepare its pinned panel
directly rather than depending on an old Mac/Drive cache.

No archived output is presented as a candidate result. Full real-input
replay still requires the missing locked artifacts and scientific review.
Notebook 15 and the reserved evaluation remain out of scope.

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

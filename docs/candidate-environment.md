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

Use a disposable **clean** Colab runtime and a separate checkout. The
previous candidate lock passed the project version check but caused 21
reported global dependency conflicts. The common lock now constrains the
packages required by the observed Colab runtime (including its notebook
transport and native pandas version) and the other reported constraints.
The next Colab pilot exposed one additional MoviePy requirement; the lock
now selects decorator 4.4.2 without changing the scientific stack.
Docker uses the same lock. This is a compatibility candidate, not evidence
of scientific equivalence or of every possible Colab runtime.

For the first Notebook 01 pilot, run this cell before importing any project
or scientific modules. Keep the existing GitHub secret; do not put it in
notebook source or a URL.

```python
import base64
import os
import subprocess
import sys
from pathlib import Path
from google.colab import userdata

root = Path("/content/HYDROSIGHT-candidate")
if not root.exists():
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
             "https://github.com/cpoiato/HYDROSIGHT.git", str(root)],
            env=git_env, check=True,
        )
    finally:
        del token, authorization, git_env

result = subprocess.run([sys.executable, str(root / "scripts/prepare_colab.py")])
if result.returncode == 10:
    raise RuntimeError("Dependencies changed. Restart the session, then rerun this cell.")
result.check_returncode()
```

The helper installs the pinned uv tool only if required, exports the shared
lock, installs hashed requirements only when versions differ, and checks the
complete active environment with `pip check`. It does not uninstall unrelated
Colab packages to hide conflicts. A return code of 10 means dependencies
changed: restart the kernel (not the VM), rerun the same cell, and proceed only
when it exits successfully. If a runtime is replaced, rerun setup in the new
VM; setup cannot preserve an expired Colab instance. If the candidate checkout
already exists but does not contain this helper, start a clean disposable
runtime or explicitly fast-forward a clean checkout on the refactor branch.
Do not proceed on any remaining conflict. A different Colab runtime version
may have a different set of native dependencies.

For the optional GPU profile, add `--gpu-detection` to the helper command;
verify the GPU profile before opting in to Notebook 11. No GPU is required
for the initial Notebook 01 smoke check. Stop after setup and report the
actual Colab output before updating any other notebooks.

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

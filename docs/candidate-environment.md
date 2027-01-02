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

Keep the historical local venv untouched. Use a full-history checkout of `main`.
The notebooks require the immutable ancestor commits. Save Jupyter work before
changing the mounted checkout. Stop and remove only the previous candidate
containers, retaining the named volumes and Keychain entry. Keep the historical
tracking services separate. Start Docker Desktop and run the following commands.

```sh
cd ~/Documents/GitHub/HYDROSIGHT
git switch main
git pull --ff-only origin main
bash scripts/start_hydrosight.sh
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

### Course demonstration

Open `colab/00_HYDROSIGHT.ipynb` in hosted Colab. Give only this controller
access to your own read-only GitHub and R2 secrets listed below. Select
**Runtime → Run all** and authorize the private Drive mount. The controller
uses the numbered sources from the refactor branch. Each menu startup checks
the remote revision. It selects a clean checkout under
`/content/hydrosight/<commit>` and prints the verified commit.
An unchanged branch reuses the checkout. A newer commit gets a separate
directory without modifying older checkouts. Rerun the menu to refresh
the branch after an update. An open menu stays pinned to its revision.

Click **Executer** beside a notebook (01–16). Start with 01. All buttons
are disabled while the selected button reads **En execution**. Expand a
panel to revisit the latest attempt. HTML tables scroll within the panel.

#### Resume or rebuild

Leave **Forcer le réentraînement** unchecked to resume. Check it on a
training row and click **Executer** to rebuild that notebook. The option
resets after the attempt. Exploratory notebooks 01–08 have no retraining
option and simply recompute their analysis. Notebook 12 includes model
fitting, so it retains the training option.
The pinned DVC inputs and environment are still reusable.

Each notebook owns a directory under `training/<number>` in the current
revision and runtime profile. A forced run moves its previous cache into
the attempt folder, starts empty and removes the displaced cache on
success. If interrupted, the old cache remains inactive. Leave the box
unchecked to resume the new partial work. No other notebook's cache or
historical output is removed. For 13, forcing a run repeats all eight
searches, including the five previously completed ones.

#### Notebook 13 CPU settings

The default forest uses all available CPUs for one fold at a time.
To try parallel folds, enable **PARALLEL_RF_FOLDS** before running the
menu. At least three available CPUs are required. Three threads each
train one fold with a third of the available CPUs (rounded down).
Each forest predicts with one worker in this mode to keep tree addition
order fixed. Fewer than three CPUs retain sequential folds. Parallel
training can increase peak memory. Keep the same setting and CPU count
when resuming to maximize checkpoint reuse.

The controller stores validation labels and probabilities for each
Random Forest fold instead of transferring the fitted trees. Completed
searches retain the existing result format. The monthly ranking, 50
configurations and three validation folds are unchanged. These are
development outputs only. A GPU can help XGBoost. Random Forest uses CPU.

#### Private storage

Keep `My Drive/hydrosight-candidate/course-v1` private and use one runtime
at a time. Mounting Drive grants the runtime access to your files. Only
run trusted code. Never share writable access to this folder or populate
it with external files. Restored HTML and joblib model caches require a
trusted source. The integrity check detects missing or inconsistent chunks;
it does not authenticate files. The controller leaves the original project
and numbered notebooks alone.

Each completed code cell saves its streamed text and rich outputs under
the checkout revision, lock digest, detection mode, notebook and UTC start
time. The revision pins the data snapshot mapping. Only a successful worker
exit writes the completion digest. After a lost VM, select **Run all** to
restore the latest compatible panels and checks. Check Drive sync and free
space. A sudden disconnect can lose writes still in flight. Earlier attempts
remain in separate timestamped directories and consume storage.

An incomplete panel has no green check. Verify the old runtime has stopped
before retrying. **Executer** rebuilds Python state from the beginning.
Compatible completed fits and searches can be reused under the existing
cache and protocol rules. An interrupted fit must restart. This does not
provide background execution, a live kernel snapshot or permanent storage
for every local export.

The controller installs uv into a private tools directory. It synchronizes
a private virtual environment from the common lock, checks dependencies,
then starts a fresh IPython process for the selected notebook. The hosted
interpreter stays alive. Each run has a fresh Python namespace. Source
snapshots and caches can be reused in the same VM. An expired VM loses
local files. Network access, sufficient disk, runtime quota and permission
to read both private sources are required. Model searches can be long.

Outputs stream into the controller. It skips browser downloads and
external basemap tiles, retaining plotted data and local exports. Notebook
14 writes its offline review JSON in its private attempt directory.
The runner does not publish results. Individual notebooks retain their
interactive setup for users who want to edit cells directly.

### Direct interactive mode (01–16)

Open any numbered notebook in hosted Colab without running 00 first. Grant
that notebook access to the existing read-only GitHub and R2 secrets. Run the
first cell, allow the private Drive mount, and then run or edit the remaining
cells individually as usual, or use Run all. Set GPU detection and optional RF
parallelism in the first cell. Notebook 15 requires the same reviewed Notebook
14 evidence export as 00; Notebook 16 requires explicit confirmation and
refuses an existing final-validation output.

The first cell checks out the current main revision and starts the **same
locked Python worker** used by 00. A notebook-local IPython input transformer
sends subsequent cells verbatim to that persistent worker. Variables and
imports live in the worker, not in the Colab host kernel. Plots, table displays
and errors return to the current notebook cell. The host is not upgraded and
no global requirements are installed. Rerun the first cell to replace a
stopped worker; do not run two instances of the same notebook concurrently.
A cell starting with `# HYDROSIGHT host` runs in the host (for example,
`_hydrosight_stop()` to close the worker). Running 00 or a new numbered setup
closes the previous direct worker in the same kernel.

The existing course cache namespace is shared for the same revision, lock,
mode and notebook ID. No direct startup deletes or forces a cache. Earlier
revision directories remain untouched. Interactive attempts and cell output
checkpoints live under `course-v1/<revision>/<lock>/<mode>/interactive/<number>`;
they are not falsely marked as completed 00 runs. Notebook 14 writes its
export into its own attempt. The 15 evidence digest and the 16 one-time
output protection are unchanged.

Docker continues to run the cells natively in its locked workspace; the first
cell sets the project source path without launching a second interpreter.
For direct Docker use of 15, provide the reviewed export via
`NB14_EXPORT_PATH` (or the existing local file fallback). For 16, set `NB16_OUTPUT` to the existing completed validation directory.
The saved report and its artifact hashes are checked before displaying
metrics and charts. Keep confirmation unchecked in both launch modes.
An incomplete directory is rejected, and only a first evaluation in a
new directory is allowed with explicit confirmation. Do not rerun the
completed scientific validation just to test setup.

`scripts/colab_runner.py` is the shared launcher; `python
scripts/sync_notebook_bootstrap.py` regenerates the controller setup and the
16 numbered host bootstrap cells. All remaining scientific cells, pinned
data snapshots, feature contracts, model settings and reserved-period
protections are retained.

The standalone path was exercised with a real persistent subprocess and
synthetic cells (including edits, state reuse, errors and output redaction).
52 local tests passed on Python 3.13.5 and IPython 7.34.0 across the controller,
notebook contracts and synthetic validation tests. A new hosted Colab session and locked Docker CI still provide the
real environment acceptance. Do not trigger new training, source retrieval,
production publication or reserved evaluation for this startup-only test.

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

# Notebook 13 and 14 development protocol

[Notebook 13](../src/hydrosight/eda/notebooks/13_model_development_v3.ipynb) tunes Random Forest and XGBoost on four feature sets. Its original development searches remain reusable. It ends with the development comparison. The archived evaluation of XGB E16 and RF E13 has no role in selecting a new model.

[Notebook 14](../src/hydrosight/eda/notebooks/14_model_development_v3_other_algoritms.ipynb) builds the additional predictors in the notebook and calls the shared training functions once per model and feature set. The Colab checkout pins code and data at `cc2b794ec49b633cd46a77f39e291c8072fac882`. In a fresh runtime, run the setup and data cells, then each model and the common evaluation. Cached fits remain in the notebook14 group. The cache key changes when the training data changes.

## Common calendar

Both notebooks use the development loader and temporal splits. There are 2,516 sectors, 91 forecast dates from January 2016 through July 2023 and 228,956 rows. A positive row means at least one break in the forecast month or the following five months. The last eligible outcome month is December 2023. Exclude break records before January 2000 from all calculations. Keep later history starts where already required. The cutoff does not apply to pipe installation years.

| Fold | Last training origin | Validation origins | Positives |
| --- | --- | --- | ---: |
| 1 | February 2020 | August 2020 to July 2021 | 921 |
| 2 | February 2021 | August 2021 to July 2022 | 930 |
| 3 | February 2022 | August 2022 to July 2023 | 965 |

The five-month gap prevents overlap of the six-month targets. Each month, rank the whole city by descending score and ascending sector ID, then select 252 sectors. Overall recall is the arithmetic mean of the three fold recalls. Group recall pools the positive rows across the folds after the citywide selection.

## Reading the [development results](notebook-14-results.csv)

The 64 rows cover 58 configurations and six rules. The CSV keeps the original identifiers for comparison. The earlier calendar that included test dates is superseded and remains in Git history only.

| Identifier | Predictors |
| --- | --- |
| H21, H120, H192 | No inventory, with five, ten or sixteen years of local break history |
| C22, LONG | Diameter only as inventory input, with five or ten years |
| PIPE, BOTH, BOTH192 | Full inventory, with five, ten or sixteen years |
| RF E13, XGB E16 | Original Notebook 13 references using neighbourhood counts or diameter, respectively |
| B01 to B06 | Count since 2016, 12-month count, 60-month count, recency, linear decay and exponential decay |

The 2026 inventory may omit removed pipes. Treat every result using inventory, including diameter, as a retrospective sensitivity analysis. Earlier runs examined 2024–2025. Do not use their scores to select the winner. Notebook 15 should tune and select on development data, freeze all choices, then test once on 19 monthly forecast dates from January 2024 through July 2025, with outcomes through December 2025. Report prior exposure and reserve independent confirmation for unseen data.

## Historical design notes

The remaining sections document an earlier design. Use the notebook links and instructions above for the current run.

Base revision: `aeeb0ab7b24b5dc8a072c3d22008b61eb7970f7a`
(`feature/production-pipeline`). This change is research-only. It does not
change the DVC stages, datasets, temporal targets, operational calendar,
operational candidate policy, MLflow registry, or any existing notebook.

## Model catalogue

`modeling/config.py` is the only place to declare a new research family:
`MODEL_CATALOG` defines the import path, distribution name, initial parameters,
optional runtime device settings and randomized search space.
`NOTEBOOK_FAMILIES` opts each notebook into the required families. No estimator
is imported merely to enumerate jobs, generate modes or compute a protocol.

| Family | Class | Device |
| --- | --- | --- |
| RF | RandomForestClassifier | CPU |
| XGB | XGBClassifier | CPU/CUDA |
| CAT | CatBoostClassifier | CPU/CUDA |
| LGBM | LGBMClassifier | CPU |
| ET | ExtraTreesClassifier | CPU |
| EBM | ExplainableBoostingClassifier | CPU |

CPU-only families remain on CPU when a CUDA worker is requested; no GPU
fallback is silently attempted for a CUDA-capable family. CatBoost uses
Bayesian bootstrapping, does not write its own training files, and uses the
same external Recall@Top10% scorer. LightGBM samples only valid leaf/depth
combinations. EBM disables its internal random validation split and early
stopping: the existing chronological outer folds determine selection.
No new tuning or acceptance criterion is introduced.

To add another model, add its entry to the catalogue and enable it for a
new or existing research notebook. For a new notebook number, also record its
data snapshot and approved modeling pin in the checkout selector. Register optional third-party packages in
`requirements-research.txt` as needed. Do not change the frozen Notebook 13
entry or its search spaces. If a future model needs a fundamentally different
fit API, add a tested adapter for that API; the standard contract is a
cloneable sklearn-style binary classifier exposing `fit`, `predict`,
`predict_proba` and `classes_`.

## Job allocation

Notebook 13 retains eight jobs, its old RF/Colab partition, its exact
historical protocol and its default public aliases (`JOBS`, `MODES`, `PANELS`).
The pinned data and modeling revisions for Notebooks 1–13 are unchanged.

Notebook 14 enables CAT, LGBM, ET and EBM only, each with four independent
panels, for 16 searches in total. The feature matrices match Notebook 13:

| Panel | Predictors |
| --- | ---: |
| E00 | 19 |
| E13 | 21 |
| E16 | 20 |
| E21 | 22 |

`get_modes(14)` generates a mode for each family, each individual job
(e.g. `CAT_E16`), `ALL` and `EVALUATION`. It intentionally has no `FINAL`
mode: adding an experiment is not authorization to reopen the holdout.
Use separate workers only for distinct jobs; concurrent writes to the same
job are not supported.

## Exchange protocol and cache isolation

- Notebook 13 continues to read `nb13_parallel/*.npz` with the exact legacy
  SHA-256 calculation and unchanged cache key. Its previous MLflow import
  modules continue using the default API.
- Notebook 14 uses `nb14_parallel/development.parquet` and
  `nb14_parallel/nb14_results/<protocol-sha256>/<job>.npz`.
- The new protocol binds dataset bytes, notebook ID, enabled families and
  ordered job list, feature panels and order, chronological CV settings, seed,
  selection budget, search iterations, and the configured search spaces and
  device settings. Runtime device and host do not change the shared digest;
  the actual device, dependency versions and architecture are logged per job.
  Increment `SHARED_SEARCH_PROTOCOL_VERSION` when changing the semantics of
  the shared research implementation. A different signature gets an
  independent results directory rather than replacing existing results.
- New cached fits are grouped under the configured V3 cache directory by
  notebook, protocol digest, family and estimator-distribution version. The
  existing cache key additionally includes the estimator, training arrays,
  Python/platform and common package versions. `fit_or_load` never falls back
  to other groups for these fits. The same group is used for the sampled fits
  and the winning replay. No cache is used by operational training.
- A changed dataset must be put in a new explicitly named exchange folder,
  never overwrite a saved `development.parquet`. Untrusted joblib files must
  never be loaded. Copy the original development parquet without conversion
  for a direct comparison. This preserves its exact original SHA-256.

## Notebook 14 setup: local validation before approval

Use a separate research environment; leave the regular development
environment and the historical Notebook 13 runtime alone. For macOS with
native libraries, install Homebrew `libomp` if it is not already available.

```bash
python -m venv "$HOME/.venvs/hydrosight-research"
RESEARCH_PY="$HOME/.venvs/hydrosight-research/bin/python"
"$RESEARCH_PY" -m pip install -r requirements-eda.txt -r requirements-research.txt pytest
"$RESEARCH_PY" -m pip check
HYDROSIGHT_REQUIRE_RESEARCH_MODELS=1 PYTHONPATH=src "$RESEARCH_PY" -m pytest -q \
  tests/test_research_model_catalog.py tests/test_research_notebook_pin.py \
  tests/test_shared_search.py tests/test_modeling_final_config.py
```

The new tests fit tiny synthetic datasets only. They do not load Calgary data,
perform actual research searches, or create any MLflow runs. The research
dependency versions are pinned to the CPU smoke-tested versions; the rest of
the environment is recorded, not asserted to match the historical Colab
environment.

## Modeling revision approval (not part of this patch application)

`notebook_checkout.py` retains the V3 data snapshot
`46bf83746be1646b2e00bef26f6d6ecc9a0d6c4f` for Notebook 14, but resolves a
separate immutable modeling revision. Notebook 14 deliberately fails closed
until its model code receives a real approved commit SHA. A patch cannot
contain the SHA of the commit that will eventually contain that patch.

After testing and explicitly approving the refactor, commit the reviewed
files locally. Record the resulting full SHA:

```bash
git rev-parse HEAD
```

In a separate local commit, set `NOTEBOOK_MODELING_REVISIONS[14]` in
`src/hydrosight/eda/notebook_checkout.py` to that exact 40-character SHA
instead of `None`. Do not modify `MODELING_REVISION` (the historical pin).
The selector still verifies ancestry in `origin/main` before importing
modeling code. Neither commit is pushed or merged by this delivery.
If a later merge uses squash or rebase, record the actual approved commit
on main rather than pointing at an unreachable branch commit.

The Google Drive `notebook_init.py` helper is outside this repository.
Its existing `notebook_init(14)` call works when the new selector and pin
have been approved on main. If its diagnostic still prints
`selector["MODELING_REVISION"]`, update just that print expression to
`selector["modeling_revision"](notebook_id)` so it reports the correct pin.
This is a logging correction, not an alternative checkout or a fallback.
The historic notebooks need no changes.

## Notebook 14 cells (only after local code validation and separate approval)

These snippets apply to the new Notebook 14, **not** Notebook 13. A local
worker may use the reviewed branch directly; Colab requires the approved
immutable modeling pin described above. Never install the additional
dependencies inside the historical Notebook 13 runtime.

### 1. Initialize the new notebook and install optional dependencies

Reuse the original Notebook 13 bootstrap, replacing its notebook ID and
worker mode only in the new notebook. In Colab, after
`ROOT_DIR, repo_commit = notebook_init(14)` and before importing modeling,
install the optional dependency file from the exact modeling commit:

```python
import subprocess
import sys
from pathlib import Path

modeling_commit = next(
    finder.revision for finder in sys.meta_path
    if getattr(finder, "package", None) == "hydrosight.modeling"
)
requirements = Path("/tmp/hydrosight-requirements-research.txt")
requirements.write_bytes(subprocess.check_output(
    ["git", "show", f"{modeling_commit}:requirements-research.txt"], cwd=ROOT_DIR
))
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements)], check=True)
print("Data revision:", repo_commit)
print("Modeling revision:", modeling_commit)
```

For a local Notebook 14 worker, select the dedicated research kernel created
above. Keep the original data retrieval and baseline-history loading in
Colab pinned to V3.

### 2. Select the notebook, mode and exchange directory

First copy the saved Notebook 13 `development.parquet` once into the new
`nb14_parallel` folder. Use the same synced folder on both workers (or an
explicit separate directory with the copied file). Do not copy old NPZ
results as Notebook 14 results. For example on the Mac:

```bash
# Adjust the root only if the synchronized project folder is elsewhere.
SRC="$HOME/Downloads/nb13_parallel/development.parquet"
DEST="$HOME/Downloads/nb14_parallel"
mkdir -p "$DEST"
test ! -e "$DEST/development.parquet" && cp "$SRC" "$DEST/development.parquet"
cmp "$SRC" "$DEST/development.parquet"
```

In Notebook 14 use the following settings in place of the original search
initialization. Reuse the device-detection logic from Notebook 13 if desired.

```python
from hydrosight import modeling as model
from hydrosight.modeling import config, shared_search
import pandas as pd

NOTEBOOK_ID = 14
VERSION = "V3"
RUN_MODE = "EVALUATION"  # CAT, LGBM, ET, EBM, CAT_E16, ALL, or EVALUATION
ALLOW_FIT = False       # Explicitly enable only for an authorized search.
N_ITER = config.N_ITER_BY_VERSION[VERSION]
families = shared_search.get_families(NOTEBOOK_ID)
jobs = shared_search.get_modes(NOTEBOOK_ID)[RUN_MODE]

# On a local worker set SHARED_DIR to the copied local/synced directory.
# On Colab use SHARED_DIR = None after copying the original panel to Drive.
folder = shared_search.shared_folder(LOCAL, SHARED_DIR, notebook_id=NOTEBOOK_ID)
if LOCAL:
    config.CACHE_DIRS[VERSION] = config.NOTEBOOK13_LOCAL_CACHE
# New runs are still isolated by their cache group under that directory.

panel, panel_id = shared_search.share_panel(folder)
signature = shared_search.protocol(panel_id, N_ITER, notebook_id=NOTEBOOK_ID)
diameter = shared_search.DIAMETER
additions = shared_search.PANELS
print("Families:", families, "Jobs:", jobs, "Protocol:", signature)
```

Skip the diameter reconstruction in Notebook 14 when using the exact copied
panel; it is already included. Retain the original baseline data checks and
history loading. Use the same historical development period and no holdout.
Keep the Notebook 13 `prepare_experiment` cell and row/target assertions.

### 3. Execute assigned jobs (only when authorized)

```python
for name in jobs:
    family, study = name.split()
    folds = prepare_experiment(additions[study])
    for fold in df_val:
        pd.testing.assert_frame_equal(folds[5][fold][keys], df_val[fold][keys])
        pd.testing.assert_series_equal(folds[9][fold], y_val[fold])
    print(name, flush=True)
    shared_search.run_search(
        folder, name, folds, signature, N_ITER, device, ALLOW_FIT,
        notebook_id=NOTEBOOK_ID,
    )
print("Assigned searches complete.")
```

An enabled family already completed with the same protocol is read, not
trained again. With `ALLOW_FIT=False`, missing fitted caches raise
`CacheMiss`; `EVALUATION` runs no searches at all.

### 4. Collect results using the existing evaluator

```python
bundle = shared_search.collect(folder, df_val, signature, notebook_id=NOTEBOOK_ID)
ready = bundle is not None
if ready:
    predictions, scores, parameters, best_recall = bundle
    rows, candidates = model.build_evaluation_inputs(df_val, baselines, scores)
    ranked, monthly, df_universal_fold, annual = model.evaluate_candidates(
        rows, candidates, history, source_dates
    )
    comparison = model.development_comparison(df_universal_fold)
    display(comparison.round(3))
```

Reuse the remaining Notebook 13 research visualization cells with
`for family in families` in place of hard-coded RF/XGB lists. The
RF-vs-XGB pairwise overlap cell is specific to Notebook 13: omit it in
Notebook 14, or select and label the pair to compare explicitly. Do not
run any of the Notebook 13 FINAL cells in Notebook 14.

For a joint development comparison, load Notebook 13 results separately
using `shared_search.collect(legacy_folder, df_val, legacy_signature)`
after checking the original panel digest equals `panel_id`. Compute
`legacy_signature = shared_search.protocol(panel_id, N_ITER)`. Merge the
two disjoint dictionaries of scores and pass them to the same evaluator.
Do not recompute or overwrite the original eight files. This is not an
operational calendar comparison, an independent test set or a promotion.

# HYDROSIGHT — GitHub Actions and DVC automation

## Scope

Cloudflare R2 is the sole DVC remote. Git tracks source code, EDA notebooks, tests, manifests, DVC pointers, `dvc.yaml`, and `dvc.lock`; R2 stores content-addressed data objects. The configured remote is `r2`, with URL `s3://hydrosight/dvc`, the account-specific R2 endpoint and region `auto` in `.dvc/config`.

The current pipeline uses fixed official source snapshots from October 2026 and a versioned 500 m spatial grid. Its data-only workflow covers four stages: `preprocess` (five JSONL datasets), `break_history` (CSV and quality JSON), `spatial_relationships` (sector summary JSONL), and `feature_engineering` (validated Parquet datasets and JSON quality report). The feature artifacts become reviewed operational data only after the DVC publication workflow succeeds and its metadata PR is merged. Model training is a separate, local DVC stage (see [Step 4.8](operational-dvc.md)); it is excluded from this workflow's reproduction and transfers. Acquisition of new observations, drift monitoring and automatic retraining are not implemented by this workflow.

## Acquisition and source approval

The default `python download_calgary_data.py` (also `--all`) refreshes the five sources, including weather from 2010 through the acquisition year. Use `--history-only` for the separate 1960–2009 historical station. Run from a clean, materialized `data/raw.dvc` state. New real source files and dated reports are candidates; a failed/partial acquisition preserves successful files and its dated report but never replaces the latest successful full-acquisition report. Review or archive unversioned partial files before starting another acquisition. `--version-dvc` records a successful acquisition locally; it never publishes or selects it.

Approval is a reviewed change to the existing `preprocess` stage of `dvc.yaml`: update the six selected source arguments and corresponding file dependencies as needed, and include the matching immutable dated acquisition reports as dependencies. Keep reports for any unchanged source. Keep the acquisition-report dependencies of `feature_engineering` synchronized with the selected preprocessing reports, because the feature target cutoff consumes their provenance. Verify that the corresponding files exist in the materialized raw snapshot and pass the recorded hashes; version raw data and publish with authorized R2 credentials before approving the Git metadata. Do not select by file modification time or by `latest_download_manifest.json`. The latter is informational only. New combined weather files have SHA-256 and size in their reports; the two original combined files lack acquisition hashes and are verified against existing DVC lock MD5 and size instead.

`hydrosight.source_snapshots.approved_sources(root)` exposes this same selection to notebooks and returns the exact source path, immutable report path and acquisition timestamp. `verify_files=True` checks local bytes against recorded hashes. DVC preprocessing verifies the selected sources before producing operational outputs. The target cutoff reads the selected water-break acquisition report and rejects a selection absent from the preprocessing lock; this does not certify historical coverage or prove the current pipeline outputs are up to date. Reproduce and validate the complete pipeline before training.

Review source licence notices and acquisition coverage before each approval. Do not publish unapproved data as an operational model input. No historical file, current grid, source endpoint or existing selected snapshot is changed by this policy.

## EDA notebook execution

Open the reviewed notebook copy in Google Colab and use a fresh runtime. The first cell fetches the current shared selector from origin/main and checks out the approved historical Git revision before importing any project module or pulling DVC inputs. Grant access to the existing GitHub and R2 read-only secrets. Every notebook uses the same authenticated checkout bootstrap and `requirements-eda.txt`, then calls `prepare_notebook` to pull the recorded inputs and verify approved source files. The Git commit, source reports and installed dependency versions are printed. Restart the runtime if package installation requires it. The common dependency declaration is not yet a fully pinned cross-platform lock.

Notebook exports are timestamped JSONL evidence under `reports/eda/exports/<dataset>/`; they are not operational DVC outputs and are ignored by Git. Raw geographic sources and the boundary/grid keep their GeoJSON format. Notebook 02 consumes locked cleaned breaks for its complementary proximity check. Notebook 06 consumes locked pipeline inputs and the active grid, retains the exploratory reconstruction, and compares results with canonical outputs. Equality checks must pass before accepting an export. If a locked output is missing or no longer corresponds to the selected source, use the authorized reproduction procedure; notebooks never reproduce or publish operational outputs.

Historical EDA conclusions describe their original snapshots. Research notebooks 01–10 now select V1 (commit `342a67f485ed892ccedc032af83fdeab627ebb88`, feature output `7b794e3e07dc8d9b9ccc7db7c0b984fd.dir`); notebooks 11–12 select V2 (commit `32ec38edf411ceee5e3d137d19060d3baaca8e69`, feature output `93a05c980e06290ae6c2d4ffc6f371b1.dir`); notebook 13 selects V3 (commit `46bf83746be1646b2e00bef26f6d6ecc9a0d6c4f`, feature output `9323f5db004d12a1266204a067a07491.dir`, 21 predictors). The central mapping is in `src/hydrosight/eda/notebook_checkout.py`. A Git commit selects its exact tracked DVC lock and scientific code; there is no fallback to main data. The existing read-only pull and checkout guards remain in place. For notebooks 01–06, the preparation cell loads the shared read-only runtime from the fetched control revision and records its commit separately. It pulls each distinct DVC target sequentially and stops on any failed pull, then verifies the selected source files and locked inputs. Scientific modules, requirements, source manifests and DVC metadata still come exclusively from the historical checkout; no tracked snapshot file is overwritten. Update only the existing preparation cell in Drive copies, preserving scientific cells and outputs. A dirty checkout, unknown notebook, unavailable revision or failed DVC pull must stop execution. Restart the runtime when switching snapshots after project modules were imported. This is not a retroactive dependency lock. The six-notebook operational parity runner deliberately skips the Colab bootstrap and continues to validate the current reviewed checkout and DVC artifacts. Existing Drive copies must receive the new initialization cell before this protection applies; preserve the executed cells and their outputs when updating the initialization.

### Notebook synchronization and validation contracts

Python entry points declared in `dvc.yaml` are the only producers of canonical pipeline artifacts. Notebooks are research and validation evidence, not DVC dependencies or production stages. The six notebooks listed in `scripts/verify_eda_parity.py::DATASETS` remain mandatory for the parity contract: their independent exports under `reports/eda/exports/` are compared with the reviewed DVC outputs. The optional notebooks `07_eda_historical_infrastructure_feasibility.ipynb`, `08_eda_feature_engineering.ipynb`, `09_model_development.ipynb`, `10_historical_feature_enrichment.ipynb`, `11_model_development_v2.ipynb`, `12_advanced_feature_engineering.ipynb` and `13_model_development_v3.ipynb` explore reviewed inputs without requiring parity exports. Ordinary CI validates every allowed notebook's structure and Python syntax. Changes limited to notebooks 07–13 do not trigger the real-data EDA workflow; changes to any of the six parity notebooks retain the existing real-data equivalence audit. Mixed changes affecting operational inputs retain the existing validation policy. No notebook change by itself requires DVC reproduction. Notebooks 09, 11 and 13 are optional exploratory model development; notebooks 10 and 12 are optional feature enrichment experiments. Ordinary CI checks their source without executing training, hyperparameter search or model evaluation. They consume reviewed feature artifacts and do not produce canonical DVC outputs. Preserve complete experiment evidence in both Drive and Git, including execution outputs, plots, tables, metrics and conclusions, and record historical source commits, DVC artifact identifiers, evaluation configuration, metrics and known environment limitations in the research record. Historical replay requires the recorded revision and its data; a moving main checkout is not a historical replay. The operational training module, CLI and DVC integration require a separately reviewed modeling strategy and temporal validation contract.

Automatic Drive synchronization is intended for the thirteen authorized notebook paths only: the six exact filenames in DATASETS and the seven optional names above. Map each source by its verified Drive file ID, not a filename search, and reject unexpected paths, deletions, concurrent edits or conflicts. The sync branch must not modify production code, workflows, DVC metadata or datasets. Before enabling automatic merge, require ordinary CI on main, prohibit bypasses, and verify the exact candidate revision. Changes to notebooks 01–06 additionally require a successful real-data parity audit for that revision; a deferred, skipped, cancelled or absent audit is not approval. Changes limited to notebooks 07–13 need ordinary CI only. Do not interpret a successful workflow that deferred the parity step as a completed audit.

**Notebook publication policy.** Publish executed notebooks in Git with their scientific outputs (including images, tables, metrics, execution counts and conclusions), and retain the full working copies in Drive. Do not clear outputs or replace an executed notebook with an output-free copy during synchronization. In Colab, save with outputs enabled. Running a notebook saves its results in Drive; it does not by itself publish to Git. For manual publication, save/download the executed `.ipynb`, review its contents, update the corresponding existing repository path on a branch and submit a PR. Because the repository is public, review source, outputs, attachments and metadata for secrets, personal information, private paths or logs and data that cannot be redistributed under `docs/DATA_LICENSES.md`. Remove or redact only restricted content, preserving legitimate scientific evidence; block publication if safe review is not possible. Never publish cached estimators, credentials or raw data as part of notebook synchronization. Automatic synchronization and merging remain disabled until Drive IDs, credentials, repository protection, validation checks and conflict handling have been configured and verified. Any future synchronization must preserve scientific outputs and reject unintended output loss. Existing CI validation accepts output-bearing notebooks and does not execute exploratory training. No DVC stage or production output is modified by this policy.

## Preprocessing parity and data contracts

The water-break completeness rule refers to the five fields used in the original EDA (date, break type, status, longitude and latitude); additional optional source attributes are not grounds for removal. Pipe filtering uses the year of the approved dated pipe source, not the execution year. A standalone pipe preprocessing run requires a source filename ending in its UTC snapshot timestamp. The boundary validator is shared by all three geographic cleaners. Hospital diagnostics count excess identifiers, names and locations without removing any records. School diagnostics distinguish all records in duplicate groups from excess records, and the existing exact name/address/coordinate consolidation is retained. Both dictionary and JSON-string feature representations are inspected without replacing original features. Hospital and school operational exports use JSONL; raw sources, the municipal boundary and the spatial grid remain GeoJSON.

Automated tests execute the relevant operational cells independently on test-only inputs and compare their results to the Python modules. Actual source data and DVC outputs are validated in the full reproduction phase. The current weather interpolation, grid, break history and model horizon are unchanged.

## One-time R2 configuration

1. In Cloudflare R2 Object Storage, use the private bucket `hydrosight`. Create bucket-scoped S3 credentials: one read-only pair and one read/write pair for authorized publication. Do not expose or commit credentials.
2. In GitHub **Settings → Secrets and variables → Actions → Secrets**, set the four repository secrets below. Use the Access Key ID and Secret Access Key, not the API token value. The read diagnostic expects 32 and 64 hexadecimal characters respectively.

| Secret | Purpose |
| --- | --- |
| `HYDROSIGHT_R2_READ_ACCESS_KEY_ID` | Read access key ID |
| `HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY` | Read secret access key |
| `HYDROSIGHT_R2_WRITE_ACCESS_KEY_ID` | Publication access key ID |
| `HYDROSIGHT_R2_WRITE_SECRET_ACCESS_KEY` | Publication secret access key |

3. Confirm the committed `.dvc/config` selects `r2` and the correct bucket endpoint. Do not put credentials in this file. Install `dvc[s3]`.
4. Open **Actions → HYDROSIGHT DVC Pipeline → Run workflow**, select `main` and `validate`. Inspect read-only ListObjectsV2, HeadObject and GetObject diagnostics, forced reproduction, tests, full EDA parity, lockfile stability and remote status. The validated job uses the shared Docker wrapper on native Linux AMD64. For a trusted review branch, select that branch and validate before merge. Never dispatch a credential-bearing workflow on unreviewed code.
5. Only after successful validation, set repository variable `HYDROSIGHT_DVC_ENABLED` to `true` under **Settings → Secrets and variables → Actions → Variables** to enable selective publication after relevant pushes to main.
6. Allow GitHub Actions to create pull requests under **Settings → Actions → General**, if required by repository policy. Review generated PRs before merging.

## Workflow behavior

| Trigger | Behavior |
| --- | --- |
| Push or pull request | Ordinary HYDROSIGHT CI runs the shared offline Docker validation on native Linux AMD64: Python syntax, tests and all present authorized notebook structures, without R2 credentials. |
| Manual `validate` | Native AMD64 Docker, read-only R2 diagnostic, strict pull, forced execution of all four stages without run cache, unchanged tracked metadata, tests, full EDA parity and remote status. Details are recorded in the validation log. |
| Manual `preview` | Reproduce in native AMD64 Docker on a trusted selected branch with read credentials; report whether publication would be needed, without uploading or opening a PR. |
| Manual `publish` on main | Reproduce and validate in native AMD64 Docker; publish to R2 using write credentials only if tracked DVC metadata changed, then open a review PR. |
| Relevant push to main with variable enabled | Same selective publish process. |
| Feature-only push (feature modules, optionally related tests and Markdown documentation) | Main-branch DVC reproduction and selective publication when enabled. The read-only EDA audit defers explicitly when the reviewed lock is pending; when current, feature-only scope validates the calculations and persisted artifacts. |
| Push affecting EDA, data dependencies, requirements or validation infrastructure, or uncertain change history | Full read-only validation of six notebooks, independent spatial equivalence and persisted features when the lock is current. A missing initial feature lock or changed pipeline dependencies defers the automatic audit, not manual validation. A deferred audit is not a pass. Missing or modified locked outputs are not silently accepted. |
| Manual real-data validation | Select `all` (default) or explicitly select `features`. |

Workflow-only changes to the DVC workflow do not trigger automatic publication; validate them manually. All existing source/data triggers and preview/publication conditions are retained. Preview/publication use the shared native AMD64 Docker image and the canonical selective reproduction script. The job retains the cache and metadata in its disposable Actions checkout between steps. Write keys are scoped to the conditional upload step; the GitHub token for creating the review PR is scoped to the host PR step. Before upload, require the same image, validated metadata, current main revision, and clean DVC status. Preview cannot invoke upload or PR creation. The standalone EDA workflow uses the same native AMD64 Docker image and reviewed-data Compose service. Its retrieval step alone receives read credentials; the existing audit step uses the same prebuilt image without credentials, preserves full Git history, and forwards its measured summary. Docker dependency and EDA runner changes also trigger the read-only audit. There is no scheduled execution. No ordinary pull request invokes the remote-data workflow automatically. No automatic merge, synthetic production data, new source ingestion or model retraining is performed. Only changed `dvc.lock` and `data/pipeline/.gitignore` are staged by the automated publication workflow. Review CI results, including when PRs created by `GITHUB_TOKEN` do not trigger additional workflows.

## Local reproduction (macOS)

From the repository root, use Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install "dvc[s3]" pytest numpy pandas geopandas shapely nbformat PyYAML pyarrow "pyOpenSSL==25.3.0"
python -m pip check
```

Use bucket-scoped credentials from your secure credential store or enter them in zsh without echoing:

```bash
read -rs 'AWS_ACCESS_KEY_ID?R2 Access Key ID: '; echo
read -rs 'AWS_SECRET_ACCESS_KEY?R2 Secret Access Key: '; echo
export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
unset AWS_SESSION_TOKEN
dvc remote list
source scripts/dvc_data_targets.sh
dvc pull -r r2 "${DATA_TARGETS[@]}"
bash scripts/verify_dvc_pipeline.sh validate
dvc status "${DATA_TARGETS[@]}"
dvc status -c "${DATA_TARGETS[@]}"
dvc dag
```

Expected: the only remote is `r2`; the four committed stages are reproducible after the reviewed feature lock is merged; tests and grid/history quality checks pass. Review any change to the lockfile. Remote synchronization alone does not prove scientific validity or unchanged workspace contents.

For an intentional, reviewed publication, use write credentials, source `scripts/dvc_data_targets.sh`, execute `dvc push -r r2 "${DATA_TARGETS[@]}"`, verify `dvc status -c "${DATA_TARGETS[@]}"`, and commit only reviewed metadata on a branch for a PR. Never commit local credentials or cache objects. Unset credential environment variables at the end of the session. Respect [data licensing requirements](DATA_LICENSES.md).

## References

- [Cloudflare R2 S3 credentials](https://developers.cloudflare.com/r2/api/s3/tokens/)
- [DVC S3 storage](https://dvc.org/doc/user-guide/data-management/remote-storage/amazon-s3)
- [GitHub Actions repository settings](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-a-repository)
- [Pipeline configuration](../dvc.yaml)
- [Verification script](../scripts/verify_dvc_pipeline.sh)

## Real-data EDA equivalence validation

Run **HYDROSIGHT Real-data EDA Validation** on the reviewed main commit after DVC validation. It uses read-only R2 credentials and a strict pull; it never reproduces, publishes, or changes the operational lock. In full mode the script executes the scientific code cells from all six notebooks in isolated namespaces, replacing only the Colab-specific startup with the already validated checkout and source selection, and omitting browser downloads and external basemap tiles. Exploratory JSONL exports are compared to the locked operational outputs. The baseline sector set is independently checked against sectors with positive mapped pipe length, and the existing historical baseline is printed. The run reports all failures rather than stopping at the first notebook. Automatic scope compares the entire push; for a new branch, feature-only mode is allowed only when it contains the current main commit and the change set is exclusively feature-related. Unknown history falls back to full validation. The GitHub Actions summary explicitly distinguishes skipped notebook/spatial checks from passed checks and reports target counts, temporal integrity, historical baseline and weather coverage from the single feature entry-point execution. Both scopes verify approved source bytes, a clean checkout and unchanged DVC status. This is headless scientific execution, not a test of the Colab authentication or browser interface.

## Feature engineering — validated artifacts and DVC integration

The feature module uses `sector_summary.jsonl` as the sole operational source of sectors with positive mapped pipe length. The same IDs feed the historical baseline and target filtering. Spatial recalculation is retained only as an independent verification in `verify_eda_parity.py`. The current inventory is not a historical network snapshot; neither the full-period observed break total nor current hospitals/schools are occurrence predictors.

The weather function builds one row per distinct reference date, from the 30 calendar days strictly before it. It computes mean daily mean temperature, the lowest daily minimum and highest daily maximum, strict freeze-thaw counts (minimum below zero and maximum above zero, both available), observed precipitation and snow sums, and six missing-day counts. Temperature availability must strictly precede the reference date. Entirely unknown aggregates remain null, not zero. Missing-day counts include missing calendar records and temperatures unavailable at the reference date. Precipitation and snowfall use observation dates as their availability proxy; the source's publication latency is not certified.

Real-data validation of PR #25: 122 references (2016-01-01 through 2026-02-01), 12 weather feature columns, eight unavailable temperature measurements excluded in three reference windows, zero missing aggregate cells. The verified baseline and target population contains 2,516 identical sector IDs. These counts describe the approved snapshots, not hard-coded production constraints.

### Extended historical windows

Notebook 10 validates the joint addition of 24-, 36- and 60-month past-only recorded break counts. The canonical rolling calculation now uses seven windows (1, 3, 6, 12, 24, 36, 60), starting the history calendar 60 months before the first reference date. All exclude the reference month. The original 16 predictors retain their order; the three new columns are appended in the experimental order. Target, sector population, weather, and geographic context remain unchanged. The independent temporal audit checks all seven windows and the target. Notebooks 08–10 retain their historical experiment provenance; replay their original code and data revisions rather than interpreting the latest schema as historical evidence. No source completeness or point-in-time publication guarantee is implied.

### Current geographic context

The geographic result has one row per active grid sector and only four fields: `cell_id`, `pipe_length_m`, `hospital_count`, `school_count`. Pipe length is read from the canonical summary, without a new pipe geometry join. Each cleaned hospital or school record is counted once per intersected sector; boundary or polygon intersections may span several sectors. Unassigned records and multi-sector memberships are reported separately; zero counts mean no record intersected the sector in the current cleaned snapshot, not proof of absence of service. No current infrastructure attribute or essential service count is a historical occurrence predictor. No new calculation of pipe count, average diameter or material diversity is needed for the current model. The geographic context is kept separate from the historical target and feature tables; the persistence step versions it separately from the historical feature dataset.

The real-data summary includes geographic coverage, service membership diagnostics and persisted feature equivalence. Existing upstream scientific rules remain unchanged.

Local diagnostic execution after a strict DVC pull and a clean checkout:

```bash
PYTHONPATH=src python -m hydrosight.main feature-engineering
```

The command builds, validates and writes the artifacts in `data/pipeline/feature_engineering/`. Use it for individual local development; use `dvc repro feature_engineering` for data-only reproduction. Do not add Parquet files to Git or run `dvc add` on stage outputs.

| Artifact | Contract |
| --- | --- |
| `features.parquet` | One row per eligible sector and monthly reference; 2 identifiers, 19 predictors and the six-month binary target (22 columns). |
| `geographic_context.parquet` | Current context, one row per active sector; four columns, separate from historical predictors. |
| `validation_report.json` | Canonical feature validation and current geographic diagnostics, without execution timestamps. |

PyArrow is required for Parquet. The tests use only temporary directories and test-only fixtures; read-only real-data validation independently recalculates in temporary storage and compares values, column order, dtypes and the JSON report with the locked artifacts. The DVC publication gate runs those same feature checks after reproduction, before any R2 write. Dependencies are not yet fully pinned across platforms; byte reproducibility across different library versions is not assumed.

For the initial publication, merge the implementation PR only after CI passes, then run the existing DVC publish operation (or allow the enabled automatic main workflow to run). Review the generated `dvc.lock` metadata PR, verify successful R2 publication, merge the metadata PR, and run the strict read-only validation on main. No dataset is considered published merely because the stage is configured.


## Approved workspace image

The ordinary CI, DVC and EDA workflows share the immutable development image selected by `scripts/docker_image.py` and `scripts/workspace_image.sh`. See [Docker development](docker-development.md). An approved digest pull failure is fatal. During initial bootstrap or dependency changes, validation may build a clearly identified candidate; actual DVC writes are blocked until a matching registry image is reviewed. All existing data triggers, DVC stages, validation/preview/publish conditions and metadata review rules remain in force. The image release workflow only performs read-only strict validation, never data publication.

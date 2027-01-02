# HYDROSIGHT refactoring plan and checkpoints

Base and immutable recovery point for this work: `30f80fabfd38475e364f81ece109a877be3754b1` on `backup/pre-refactor-20261228`. Work only on `refactor/course-simplification`. No merge, live deployment or data publication. Preserve the original Drive files. Use the independent Drive backup named HYDROSIGHT_backup_2026-12-28_pre-refactor. All 15 numbered notebooks, Notebook_init.ipynb and notebook_init.py were copied and checked by distinct ID, name and byte count. No bytewise Drive comparison was performed.

## Progress

Times are Toronto local. Update this table after each verified change. Check remote HEAD and the other scheduled run before writing. Use small commits and never force push. Resume the earliest released incomplete phase. Record validation and outstanding dependencies before advancing.

|Phase|Earliest start|State|Scope|
|---|---|---|---|
|0 Inventory and baseline|Dec 28 2026|Complete, static baseline|Inventory functions, dependencies, results, tests and course practices.|
|1 ML libraries|Dec 29 2026 00:49|Validated on targeted tests|Simplify configuration, training, temporal evaluation and caching. Reduce shared_search orchestration without breaking existing callers. Prefer native estimators. Preserve monthly ranking and safe resumption.|
|2 Notebooks 01–14|Dec 29 2026 02:49|Validated on notebook contracts|Standardize 01–14 with objective, setup, load, preparation, analysis/training, evaluation/plots, conclusion as applicable. Show model choices. Keep Git and Drive originals in backups. Change only branch copies, reconcile distinct Drive conclusions, never attach old outputs to unverified code.|
|3 DVC|Dec 29 2026 04:49|Validated offline with DVC 3.67.1|Simplify redundant scripts with targeted native DVC commands. Keep six stages, lock, dependencies, historical snapshots, real data checks and reviewed publication. Keep operational training separate.|
|4 MLflow|Dec 29 2026 06:49|Validated on isolated MLflow and PostgreSQL|Prefer native MLflow APIs. Keep local Docker/PostgreSQL and one offline Colab exchange path with idempotent import. Preserve historical importers until verified, registry and review controls.|
|5 Operations and MLOps|Dec 29 2026 08:49|Validated on offline operational contracts|Unify research and operations. Simplify training, approved prediction, monitoring and retraining criteria. Distinguish drift from six-month delayed performance. No model changes or live deployment.|
|6 CI/CD and Docker|Dec 29 2026 10:49|Validated on offline CI and Docker contracts|Simplify workflows, Docker, dependencies and commands. Separate PR tests, validated data pipeline and approved delivery. Preserve permission boundaries, avoid triggering publication.|
|7 Full validation|Dec 31 2026|7.1–7.9 closed within the authorized offline scope. Native CatBoost operational compatibility, hosted CI, Docker/DVC/MLflow disposable integration, supplied Mac evidence, documentation and protected merge are recorded. Drift is explicitly excluded and remains neither measured nor declared valid.|Record only supported evidence, preserve prior gates and limits, and do not trigger deployment, publication or model promotion.|

## Phase 1 checkpoint — 2026-12-29

Started from 01da505 in an isolated, blob-verified partial checkout. Search now ranks once per sample and checks membership when callers supply selections. Retained native estimators, ParameterSampler, historical signatures and job ownership. Named monthly folds still unpack as tuples. One atomic writer replaces two, and top configuration reloads retain their cache group. Simplified feature counts and worker selection. Five library files went from 2,021 to 2,016 lines (shared_search reduced by 18). Notebook setup unchanged.

Python 3.12 pytest on test_modeling_{integration,diagnostics,training_operational,operational_calendar,operational_baselines,operational_comparison,final_config}, test_shared_search, test_research_model_catalog and test_cache_versions: 67 passed before, 69 after, 45 subtests passed both times. Six optional dependency cases skipped both times (CAT, LGBM, EBM and optional cache libraries). One pytest plugin deprecation warning. New tests verify interrupted publication and tied monthly selection (252 of 2,516) against explicit selection including stale membership rejection. No real-data or historical output parity claimed. Recheck optional libraries and full regression in phase 7.

## Phase 2 checkpoint — 2026-12-29

Verified the 14 branch inputs at cdc000b against all 14 baseline Git blob IDs before editing. Read 14 independent Drive backup notebooks from folder 16ubPV--xx5IQIapSf-XdmdFjLeN4sR-T. Names and sizes matched the originals, IDs differed and downloaded sizes matched. No bytewise comparison to Drive originals. Matched 08 by its feature audit, 10 by the historical enrichment experiment and 14 by the infrastructure study. No notebook 15 content used.

All 14 branch copies now follow objective, setup, loading, preparation, analysis or training, evaluation and conclusion. Preserved checkout pins and setup entry points. Cleared outputs and execution counts. English summaries distinguish archived results from fresh execution. Reconciled Drive conclusions on 09 (V1 ties B02), 10 (300-tree result kept distinct from the earlier 100-tree study), 12 (Drive proposes E21 beyond Git E00–E20, comparison retained in 13) and 14 (research shortlist and prior exposure caveat).

Code cells dropped from 7,080 to 6,833 lines. Reused fold training in 09 and 11 and kept eight native model choices with one feature loop in 14. Tracking publication now defaults off. Removed the obsolete 1982–1986 study and redundant period plots. Applied the event cutoff in 01, 02, 06, 08 and 10, without filtering installation years. The EDA verifier compares the 01 export to the eligible slice of the immutable snapshot. The 08 audit reads only development rows.

Validated all 14 notebook schemas with nbformat. Ran pytest on test_notebook_runtime, test_modeling_notebook09, test_research_notebook_pin and test_eda_validation_runner with local branch sources. 50 passed, two warnings (pytest plugin and pandas). Includes 09 fixture execution, 13 panel selection and a 14 routing test with a test double for 58 configurations. No DVC pulls, live tracking or reserved evaluation. Full real-data execution, historical result comparison, eligible export parity and optional estimator fits remain open for phase 7. For branch validation bypass the historical bootstrap and verify imported module paths against the isolated checkout.

## Phase 3 checkpoint — 2026-12-29

Started from 6e38eda in an isolated checkout. Native targeted `dvc status --quiet` now blocks stale inputs before forced reproduction and upload, and checks selective reproduction. The full audit already checks local status before and after execution. Kept JSON where EDA needs the specific reason for deferral. Combined quality checks and summary generation. The three production scripts went from 466 to 456 lines, including a multiline upload gate. Forced snapshot diagnostics previously required a local training bundle absent from a fresh data-only checkout. Both snapshot and comparison now exclude that stage.

The data-only command remains `dvc repro feature_engineering_v4`. The pinned DVC 3.67.1 DAG and `dvc repro --dry --force --no-run-cache feature_engineering_v4` selected exactly preprocess, break_history, spatial_relationships, feature_engineering and feature_engineering_v4. Operational training remains separate with push disabled. All six commands and dependency sets match the lock. All six locked output identifiers match the inventory. The lock, pipeline YAML, manifests, DVC pointers, workflow permissions and publication approvals are unchanged.

Python 3.12 pytest on DVC automation, artifact diagnostics, input versioning, main entry points, source snapshots, operational DVC, Docker development and EDA runner contracts: 86 passed before, 89 after, one pytest plugin deprecation warning. Added tests for native clean and dirty exit codes and the data-only dry run, upload ordering, and snapshots without model files. Shell syntax, embedded Python parsing, eight credential-free argument checks and git diff checks passed. No remote data transfer, Docker execution, model fit on real data or publication. Actual output hashes and full real-data parity still require phase 7 evidence.

## Phase 4 checkpoint — 2026-12-29

Started from 17c8178 in an isolated branch checkout. Rechecked the original Notebook 14 Git blob and the independent Drive backup by distinct ID, name and byte count (583857 bytes). Changed only the branch notebook. The study and conclusion cells are unchanged. The notebook now exports one JSON file without server access, automatic Drive writes or overwriting. The local importer checks the reviewed file digest, protocol, candidate set and evidence before opening MLflow. It uses the existing run lifecycle and native MlflowClient.log_dict instead of temporary artifact files. Removed the separate notebook publisher, automatic archive fallback and bundle re-import in Colab. Notebook code went from 586 to 503 lines. Combined notebook code and production Python decreased by 31 lines.

Run the export cell after the full development study, or explicitly set `use_archive = True` in a fresh kernel for the verified CSV only. Review the JSON and independently check the digest. Use one importer at a time on a clean local review server, never the historical store. With REVIEWED_SHA256 set to the approved digest, run from the repository root in the MLflow environment.

```sh
MLFLOW_TRACKING_URI=http://127.0.0.1:5050 python src/hydrosight/modeling/import_development.py nb14_mlflow_evidence.json --reviewed-sha256 "$REVIEWED_SHA256"
```

The archived export matched the previous cell byte for byte (SHA-256 `2c3085131340b514723e20eeface50f854e5d3b32bdd1c81273fb92de0f44d9c`). On disposable MLflow 3.8.1 with PostgreSQL 16.2, the first import created 64 runs and the second reused all 64. Verified completed status, metrics, unique import IDs and all 64 downloaded JSON artifacts against the export. Stopped both services. The historical importers, registry review controls and Docker configuration are preserved.

Notebook schema, cleared outputs and diff checks passed. Targeted Python 3.12 tests covered tracking, historical importers, reviewed evidence, operational runs and development exchange. The baseline had 53 passing tests. The final run had 57 passing tests. Both had three passing subtests and one pytest plugin deprecation warning. Docker with PostgreSQL 17, actual Colab download and fresh model results remain unverified. No historical store access, registry promotion, training, deployment or reserved evaluation.

## Phase 5 checkpoint — 2026-12-29

Started from fec8cc4 in an isolated branch checkout. Research and operations now use one fold loop and one checked positive-class probability calculation. Notebook caching and fresh operational fits retain separate policies. Both model dependencies are resolved before the six uncached fits. Manifest creation and verification now use one definition. Training is unchanged in line count. Existing operational code shrank by six lines and the two new offline functions add 91 lines. No changes to model definitions, data, notebooks, DVC stages, lock or publication controls.

### Local review procedure

1. Keep CV eligibility separate from approval. No reviewed production model is supplied or created here. Only a trusted release process may provide the approval mapping with `production_approved` set to true, `candidate` and independently pinned `model_sha256`. Never take approval or a digest from the model supplier. Joblib can execute code. Use only trusted artifacts.
2. Call `operational.predict_approved(panel, model_path, approval=approval, reference_scores=reference_scores, drift_limit=drift_limit)` on a validated, unlabeled month with the approved predictors. Use the reviewed model's reference probabilities indexed by the same 2,516 sector IDs. The caller supplies the reviewed drift limit in probability units. Save the complete returned ranking and drift report together with the release and reference details. The 252 selections follow the existing citywide tie order. Wasserstein distance at or above the limit flags a score distribution change for investigation. It cannot establish performance loss.
3. Call `operational.review_performance(predictions, outcomes, confirmed_through=confirmed_through)` with the saved ranking. Use the last inclusive date of confirmed outcome coverage, or None for unconfirmed coverage. A January forecast needs coverage through June 30. Provide one binary target per sector and reference month once mature. The existing recall calculation checks saved membership. No positives means undefined recall. A mature monthly recall below the existing 40% target requests human review only. This screening choice does not trigger retraining, approval or deployment.

### Validation and remaining evidence

Python 3.12 targeted baseline and repeat each passed 68 tests and 45 subtests. The expanded run passed 89 tests and 45 subtests including DVC 3.67.1 DAG and dry run, operational evidence, selection, review controls, cache contracts, notebook integration and both candidate prediction paths. The initial DVC-only environment lacked NumPy. The combined test environment supplied the scientific dependencies. The expanded run used XGBoost CPU 3.5.0. Repeated prediction, frozen configuration and comparison tests with the pinned XGBoost CPU 3.4.1 version (23 tests and 10 subtests passed). One pytest plugin deprecation warning per run. Git diff checks passed.

Synthetic test fixtures only for prediction and monitoring. Verified rejection before deserialization, sector alignment, ties, stale selections, pending and mature labels, zero positives and separate drift and recall decisions. Real-data parity, operational evidence from real inputs and review of any actual release remain unverified. No live inference, historical MLflow access, reserved evaluation or model promotion.

## Phase 6 checkpoint — 2026-12-29

Started from 747fd67 in an isolated branch checkout. The required PR check retains its name, read-only permissions and isolated network-free test container. Real-data EDA push checks are limited to main. Manual scope selection remains available. With HYDROSIGHT_DVC_ENABLED enabled, matching main pushes now run a read-only preview. Preview previously inherited repository write permissions. Preview and publication share the same checkout, image, reproduction, change detection and cleanup steps via YAML anchors. Preview has no upload or PR step.

DVC publication and development image delivery now require explicit manual dispatch on main. DVC revalidates in the same job, requires changed metadata and an approved image, scopes R2 write credentials to upload and proposes a review PR without merging. Image delivery validates the exact candidate before publishing a digest for separate review. No production deployment is defined here.

Run `bash scripts/run_docker_tests.sh` on a clean commit for offline tests. The separate `--real-data` mode requires read-only credentials. DVC and EDA share Compose setup, dependency checks and image verification before and after use. Compose inherits four defaults from the pinned image. The approved build recipe and dependency pins remain unchanged to preserve the reviewed digest. Keep the training and MLflow clients separate from the constrained test image. Workflow, Compose and shell sources together decreased by 46 lines. No Python runtime helpers were added.

Targeted Python 3.12 tests for Docker, DVC automation, EDA and operational DVC passed (59 before and 63 after, one pytest plugin deprecation warning). Replaced a preview text assertion with a check of the actual upload command. The new disposable Git test exposed a false change signal outside a checkout. The gate now verifies HEAD and distinguishes Git errors from a changed lock. Checked all four workflow YAML files, shell syntax of 20 run steps and ten scripts, git diff whitespace and local approved digest resolution. No Docker engine or actionlint available. Hosted Actions, container execution and live permission enforcement remain unverified. No remote workflow dispatch, image or data publication, model change or deployment.


## Phase 7 checkpoint — 2026-12-29

Started after 12:49 Toronto from 8674275. Used an isolated, blob-checked subset of the branch, including 53 test modules. No image publication or deployment. The reserved evaluation module was excluded throughout.

### Regression and corrections

The first run had 463 passes, six skips and two failures. Updated the registry tests to follow the shared CI image helper and require manual dispatch only. The main-branch guard, validation before publishing, digest and permission checks remain in place. Real spatial IDs are strings. Approved prediction now accepts integer or string populations and still checks the exact reference IDs before deserialization. Tested both configured estimators with test-only artifacts, including ties, digest checks, score drift and delayed labels. No approval was issued.

The first research-enabled repeat passed 473 tests. Real development data then exposed a B05 regression across environments. With pandas 3.1.2, summing fractional weights changed two monthly selections relative to pandas 2.2.3 (September 2020 and January 2021). One hit was lost in fold 1. Using the last cumulative sum per sector preserves historical accumulation without rounding scores or changing weights. Added a cutoff tie test. All 543,456 B01–B06 scores matched across the old 2.2.3 and corrected 3.1.2 runs. All six rows including the five subgroup breakdowns matched the archived table within 0.000001 percentage points.

Final Python 3.12 run with research packages installed and HYDROSIGHT_REQUIRE_RESEARCH_MODELS=1 used `python -m pytest -q --ignore=tests/test_final_validation.py --tb=short -rs`. 474 passed, 72 subtests passed, two warnings (pytest plugin and pandas), no skips. The operational prediction and baseline modules also passed on pandas 3.1.2 (19 tests, three subtests and 2,006 warnings).

### Real inputs and locked outputs

Verified all six approved source snapshots in a disposable workspace from a read-only Drive DVC copy. All six output references in dvc.lock match the inventory below. Fresh directory MD5 comparisons used sorted DVC file manifests.

|Stage|Rebuilt digest|Finding|
|---|---|---|
|preprocess|880602fd7107def6cf75b48686cc8ab5.dir|Water breaks, hospitals and weather match. Pipes and schools differ.|
|break_history|0d0c8cec40a1fdf4423e17f6cebd44c7.dir|Both files and directory match.|
|spatial_relationships|44e012ac7654efff66cc44203fe2574b.dir|Summary and diameter parquet differ.|

Compared decoded JSON lines in order against lock-verified copies. Differences were confined to 17,026 pipe lengths and corresponding length differences (maximum absolute difference below 3.21e-9 m), four school coordinate values (below 7.11e-15 degrees) and 2,211 sector pipe lengths (below 3.37e-8 m). This does not establish byte parity. The locked diameter parquet was unavailable for value comparison.

Rechecked all 14 original Git blob IDs and stored cell and output counts. All 14 branch copies passed nbformat validation with cleared execution state. Ran the branch EDA verifier on 01–06 without historical bootstrap. Eligible exports matched the rebuilt pipeline (7,472 breaks, 60,706 pipes, 3,980 weather rows, five hospitals, 504 schools and 3,615 sectors). These comparisons use reconstructed outputs, not proof of identical DVC objects.

Rebuilt 228,956 development rows only, using post-1999 break history and January 2024 solely as the provisional coverage boundary. Outcomes end in December 2023. V1–V4 predictor projections (16, 19, 21 and 23 columns) validated with 921, 930 and 965 positives in the three folds. These are projections of the reconstruction, not retrieved historical panels.

### Offline exchange and pending checks

The Notebook 14 evidence export from the archived CSV was byte-identical to the earlier bundle (SHA-256 2c3085131340b514723e20eeface50f854e5d3b32bdd1c81273fb92de0f44d9c). A disposable local MLflow 3.8.1 server with PostgreSQL 16.2 created 64 runs, then reused all 64 on repeat. Downloaded and checked every candidate evidence artifact. This tests archived evidence exchange independently of the fresh fits.

### Notebook 14 development comparison

Compared the stored Git and Drive backup outputs separately. The output objects matched for 01–06 and differed for 07–14. Both archived copies of 14 displayed 26 table rows representing 23 distinct configurations. Their fold and mean recalls matched docs/notebook-14-results.csv at the displayed precision.

Used the development reconstruction, pre-2016 pipe inventory and the branch notebook cells without the historical checkout or publication steps. Ran the eight estimator families in isolated research caches and the six rules on the same folds. Compared all 64 rows across the three fold recalls, equal-weight mean, and hits, recall and selected counts in each of five subgroups. Counts must match exactly. The tolerance for percentages is 0.000001 percentage points.

The local Python 3.12 research environment used NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.8.0, XGBoost CPU 3.5.0, CatBoost 1.2.10, LightGBM 4.7.0, interpret-core 0.7.8 and imbalanced-learn 0.14.2. This was not a run of the approved Docker image.

59 of 64 rows matched, including all six baselines and every inventory-free configuration. The five differences were EBM configurations with diameter. The combined replay ran through the evaluation and plotting cells. A cache-only attempt correctly stopped on a logistic regression miss after reloading the study panel. Refit 12 missing logistic fold models locally and then required cache hits. The replay reproduced all 64 reconstructed rows and subgroup results within 1e-10. These results describe the local reconstruction only.

|Candidate|Archived mean (%)|Rebuilt mean (%)|Fold differences (pp)|Subgroup hit/slot differences|
|---|---:|---:|---|---|
|EBM BOTH|41.718847|41.117328|0.000000, -1.182796, -0.621762|-10/-10, +0/+2, -10/-8, -7/+8, +0/+1|
|EBM BOTH192|42.357170|42.356321|+0.542888, -0.752688, +0.207254|-5/-16, +8/+18, +3/+2, -3/-2, -2/-2|
|EBM C22|40.567643|40.640278|-0.108577, +0.430108, -0.103627|+0/+3, -4/-12, -4/-9, +6/+9, +0/+3|
|EBM LONG|41.699709|42.096776|+0.868621, +0.322581, 0.000000|+4/+37, +11/-6, +15/+31, -4/-31, +0/+0|
|EBM PIPE|40.124642|40.118041|-0.434310, 0.000000, +0.414508|-2/-14, +0/-4, -2/-18, +2/+18, -2/-12|

Differences are rebuilt minus archived. The subgroup order is zero, one, at most one and at least two breaks over five years, then zero over ten years. Groups overlap.

Repeating the spatial stage with the locked pipes file produced the same two rebuilt hashes as the first run. A second environment (pandas 2.2.3 and PyArrow 22.0.0 versus pandas 3.1.2 and PyArrow 26.0.1) produced identical diameter values but different Parquet bytes. Neither file matched the locked digest. The missing reference values prevent attributing the model differences to the diameter data. The EBM constructor and explicit settings match the archived notebook. No model or historical result was adjusted.

### Closeout status

Validation remains incomplete. Resume with read-only, hash-verified copies of sector_diameter.parquet, features.parquet and validation_report.json from the locked stages and the original execution environment. Compare sector-level values and rerun the discrepant development cases before assessing parity. Do not replace archived outputs with reconstructed values.

Full notebook replay for 07–13 and the locked feature panel, validation report and diameter comparison remain outstanding. No full feature, V4 or operational training stage was run. Six operational source dependencies differ from the frozen lock (baselines, config, data_preparation, evaluation, operational and training). Keep the lock unchanged. No live operational test, registry promotion, reserved evaluation or historical tracking writes. Phase 7 stays open. Confluence and Jira review deferred.

## Acceptance

- Keep the scientific sequence and visible model choices. Remove redundant machinery across notebooks and libraries together. Compare before/after setup steps, code size and duplicate responsibilities. Avoid new wrappers that merely hide the same branches.
- No changes to historical V1–V4 data, feature definitions, spatial units, R2 objects, recorded experiments, approved baselines or configured operational candidates. No synthetic data outside tests. Preserve pre-2000 rupture records in raw and cleaned historical datasets and descriptive EDA. Exclude them from all modeling inputs, training, validation, evaluation, baselines and lag history. Do not apply that filter to pipe installation dates.
- Split whole months with the existing five-month gap and six-month horizon. Keep Aug 2020–Jul 2021, Aug 2021–Jul 2022 and Aug 2022–Jul 2023 validation windows. Rank citywide monthly, 252 of 2516 sectors, ascending sector ID for ties, equal fold weighting. Keep 2024–25 retrospective evaluation and notebook 15 out of scope. Preserve per-estimator predictors. Verify equivalence before replacing custom scoring or sampling.
- Preserve notebook pins for reproduction. Verify the branch code actually runs in validation instead of silently fetching historical code. Keep old outputs in backup, separately execute changed copies, distinguish missing evidence from parity. Drive titles differ for 08, 10 and 14. Identify by content before reconciling. Never overwrite originals or use notebook 15 as notebook 14.
- Test affected contracts at each step and run the full isolated suite in phase 7. Confirm data hashes and real-data parity separately. Never claim a successful MLflow import from a mock. Require explicit review for model promotion. No phase 8.

## Practical course references

|A61 workbook|Observed practice|Application|
|---|---|---|
|cahier04__ci.docx|Checkout and Python setup in Actions|Make test commands clear. Keep protected publication separate.|
|cahier03_ML_docker_kuberntes.docx|Build a small Flask image and inspect it locally|Keep Docker build and smoke tests reproducible.|
|cahier05_ML_dvc.docx|Track one dataset and pull it by target|Use native targeted pulls with existing R2. Keep operational output local.|
|cahier01_mlflow.docx|Set experiment and URI, start runs and log parameters|Use native logging locally. Retain offline import and deduplication for Colab.|

A62 session 4 connects input cleaning, baseline, model and evaluation. Use those visible steps, adapting validation to panel months.

## Git notebook baseline

Git blob identifiers recover the exact cells and outputs. Counts describe stored output objects, not successful re-execution.

|File|Blob|Cells|Code|Outputs|
|---|---|---:|---:|---:|
|01_eda_water_breaks.ipynb|1daf6cbd516b52df55569dd7bb65e98ed8fb6ce5|25|12|26|
|02_eda_pipes.ipynb|4859fa73eca356969848961ac67ccff2085a1c91|43|34|44|
|03_eda_weather.ipynb|271e2c256c2ac022436cbf85d2f77e4dbfe562ed|43|40|72|
|04_eda_hospitals.ipynb|9b3c3075d137ebcdce0a476513c2fea3f5c19544|19|18|20|
|5_eda_schools.ipynb|c260586a760f73290475d491a49434414de151e8|20|19|22|
|06_eda_spatial_relationships.ipynb|5f0c5870765492c029fb976563505c96203386a1|18|12|10|
|07_eda_historical_infrastructure_feasibility.ipynb|aedc5085389b5053eb3761e3d252dce67c2555e0|29|12|32|
|08_eda_feature_engineering.ipynb|e39155d1a7c895e5a9b5a0d83de146403fbcd9d1|62|39|6|
|09_model_development.ipynb|cb720e4f75e31c204fd61f5c0e5ed94d37a76ff5|32|17|31|
|10_historical_feature_enrichment.ipynb|490bb9b073fd280cacfaac0d18274c8ac6026538|22|13|0|
|11_model_development_v2.ipynb|e5b981b550598ef5578dceb17616852c038ec108|55|47|45|
|12_advanced_feature_engineering.ipynb|1bd2462ca7e8f4ae4cf4702f5122a4fc638088d5|52|34|62|
|13_model_development_v3.ipynb|1663e39e3807b9fc5c45d290784516f70dfb5509|27|17|0|
|14_model_development_v3_other_algoritms.ipynb|615af7c5a1618b531f6b66722f9ed2e0f8ae5144|65|33|16|

The 64 rows of docs/notebook-14-results.csv (blob 88241f6e27fec9cbb5e53d6f23d1db00ef8b30ac) all match the arithmetic mean of three folds within 0.000002 percentage points. Reference values include CAT H192 43.975975%, LR H120 43.310719%, EBM H192 43.120455% and B05 39.907529%. Compare every row and subgroup, not only these examples.

## DVC outputs from the lock file

- data/pipeline/preprocessed — 7c4a5e094d53042de62996973a435a4c.dir
- data/pipeline/break_history — 0d0c8cec40a1fdf4423e17f6cebd44c7.dir
- data/pipeline/spatial_relationships — 368f0b56487ad0fd6c96cbdc3bdd8a19.dir
- data/pipeline/feature_engineering — e05c22487e37d196b3e8d9d6536c627d.dir
- data/pipeline/operational_training — 6d5986864397714480f75438efa75e3c.dir
- data/pipeline/feature_engineering_v4 — fa1584ca0f1ac6cdcc6d044fe472887b.dir

Treat these as locked references, not evidence of a fresh R2 retrieval. V4 depends on the original features and history. Keep operational_training separate from data-only reproduction.

## Static inventory

Python 3.12 parsed and compiled 89 retrieved Python files in memory, including 51 test modules. No code was executed by compilation. The full suite, historical notebook reruns, Docker, live tracking and real data checks are pending. The following map covers 333 definitions including nested functions and methods. Line numbers refer to the base commit. Proposed actions are subject to caller review and regression tests. Test matches are lexical hints, not coverage.

Workflows: .github/workflows/ci.yaml, .github/workflows/docker-image.yaml, .github/workflows/dvc-pipeline.yaml, .github/workflows/eda-real-data.yaml.

Shell entry points: scripts/run_dvc_ci.sh, scripts/run_eda_ci.sh, scripts/run_docker_dev.sh, scripts/workspace_image.sh, scripts/dvc_data_targets.sh, scripts/validate_docker_dvc.sh, scripts/verify_dvc_pipeline.sh, scripts/release_docker_image.sh, scripts/retrieve_reviewed_eda_data.sh, scripts/run_docker_tests.sh.

Test modules: test_pipes, test_weather, test_schools, test_hospitals, test_water_breaks, test_spatial_grid, test_shared_search, test_break_history, test_cache_versions, test_feature_target, test_temporal_shift, test_feature_weather, test_feature_spatial, test_notebook_runtime, test_feature_temporal, test_feature_diameter, test_final_validation, test_source_snapshots, test_feature_neighbors, test_modeling_tracking, test_notebook_modeling, test_reviewed_evidence, test_feature_dataframe, test_feature_validation, test_modeling_notebook09, test_feature_persistence, test_docker_dev_contract, test_modeling_integration, test_main_dvc_entrypoints, test_dvc_input_versioning, test_infrastructure_study, test_modeling_diagnostics, test_research_notebook_pin, test_modeling_final_config, test_eda_validation_runner, test_feature_engineering_v4, test_research_model_catalog, test_dvc_automation_contract, test_eda_preprocessing_parity, test_dvc_artifact_diagnostics, test_modeling_operational_run, test_modeling_operational_dvc, test_docker_registry_contract, test_feature_target_observation, test_modeling_import_experiments, test_modeling_import_final_models, test_modeling_candidate_selection, test_modeling_operational_calendar, test_modeling_training_operational, test_modeling_operational_baselines, test_modeling_operational_comparison.

### src/hydrosight/main.py

Local from-imports: hydrosight.features.feature_engineering, hydrosight.modeling, hydrosight.preprocessing, hydrosight.preprocessing.break_history, hydrosight.preprocessing.hospitals, hydrosight.preprocessing.pipes, hydrosight.preprocessing.schools, hydrosight.preprocessing.spatial_grid, hydrosight.preprocessing.spatial_relationships, hydrosight.preprocessing.water_breaks, hydrosight.preprocessing.weather, hydrosight.source_snapshots. Notebook references: 1, 2, 3, 4, 5, 6, 7, 8. Test hints (test_ prefix omitted): pipes, weather, schools, hospitals, water_breaks, spatial_grid, break_history, feature_target, feature_spatial, notebook_runtime, feature_temporal, source_snapshots, modeling_tracking, notebook_modeling, modeling_integration, main_dvc_entrypoints, dvc_input_versioning, research_notebook_pin, eda_validation_runner, dvc_automation_contract, eda_preprocessing_parity, modeling_operational_dvc, docker_registry_contract, feature_target_observation, modeling_import_experiments, modeling_import_final_models, modeling_operational_calendar, modeling_training_operational, modeling_operational_baselines, modeling_operational_comparison.

- Reduce dispatch duplication. Keep existing DVC entry points. `run_grid@38`, `run_preprocessing@129`, `run_break_history@239`, `run_spatial_relationships@254`, `run_feature_engineering@269`, `run_operational_training@276`, `run_inspection@286`, `main@343`, `process_all@167`, `output_options@170`

### src/hydrosight/modeling/config.py

Local from-imports: none detected. Notebook references: 9, 10, 11, 12, 13, 14. Test hints (test_ prefix omitted): notebook_runtime, final_validation, notebook_modeling, reviewed_evidence, modeling_notebook09, docker_dev_contract, modeling_integration, modeling_final_config, feature_engineering_v4, research_model_catalog, dvc_automation_contract, modeling_operational_run, modeling_operational_dvc, feature_target_observation, modeling_import_experiments, modeling_candidate_selection, modeling_operational_calendar, modeling_training_operational, modeling_operational_baselines, modeling_operational_comparison.

- Keep shared rules. Remove notebook-specific runtime switches after migration. `final_candidate_features@100`, `search_jobs@154`, `xgb_params@226`, `final_candidate_parameters@232`, `rf_param_dist@251`

### src/hydrosight/modeling/tracking.py

Local from-imports: none detected. Notebook references: 14. Test hints (test_ prefix omitted): modeling_tracking, reviewed_evidence, modeling_operational_run, modeling_operational_dvc, modeling_import_experiments, modeling_import_final_models.

- Prefer native MLflow calls. Preserve run identity and review. `__init__@23`, `get_or_create_experiment@41`, `run@85`, `log_parameters@118`, `log_metrics@130`, `log_tags@153`, `log_artifact@165`, `log_artifacts@178`
- Keep deduplication or registry safeguards. `find_import@64`, `register_model@191`

### src/hydrosight/modeling/__init__.py

Local from-imports: relative package, baselines, data_preparation, diagnostics, evaluation, training, visualization. Notebook references: none detected. Test hints (test_ prefix omitted): notebook_modeling, modeling_import_final_models, modeling_training_operational.



### src/hydrosight/modeling/training.py

Local from-imports: relative package, data_preparation, evaluation. Notebook references: 9, 10, 11, 12, 14. Test hints (test_ prefix omitted): shared_search, cache_versions, notebook_runtime, modeling_notebook09, modeling_integration, modeling_final_config, research_model_catalog, modeling_operational_run, modeling_operational_dvc, modeling_import_experiments, modeling_import_final_models, modeling_training_operational, modeling_operational_comparison.

- Consolidate cache keys and storage. Test cross-version isolation. `_cache_key@39`, `_load@67`, `_save@82`, `fit_or_load@159`
- Use explicit estimators and common fit logic. Preserve seeds and per-fold isolation. `fit_estimator@93`, `build_final_estimator@101`, `compare_operational_candidates@111`, `train_model@180`, `run_randomized_search@209`, `display_search_results@253`, `evaluate_top_configurations@263`, `get_top_score_sources@288`, `run_ablation_study@297`

### src/hydrosight/modeling/baselines.py

Local from-imports: relative package, data_preparation. Notebook references: 9, 10, 11, 12, 13, 14. Test hints (test_ prefix omitted): feature_spatial, notebook_runtime, notebook_modeling, modeling_integration, modeling_operational_run, modeling_candidate_selection, modeling_operational_baselines, modeling_operational_comparison.

- Keep existing behavior and verify parity before deduplicating. `_baseline_score@10`, `build_baseline_scores@68`, `build_operational_baseline_scores@79`, `_build_baseline_scores@84`, `historical_baseline@126`

### src/hydrosight/preprocessing/pipes.py

Local from-imports: hydrosight.preprocessing.spatial_grid. Notebook references: 2, 6, 7, 12, 13, 14. Test hints (test_ prefix omitted): pipes, feature_spatial, notebook_runtime, source_snapshots, main_dvc_entrypoints, dvc_input_versioning, eda_preprocessing_parity.

- Keep existing behavior and verify parity before deduplicating. `clean_pipes@26`, `process_pipes@85`, `main@129`

### src/hydrosight/modeling/evaluation.py

Local from-imports: relative package, baselines, data_preparation. Notebook references: 3, 9, 10, 11, 12, 13, 14. Test hints (test_ prefix omitted): notebook_runtime, notebook_modeling, modeling_notebook09, modeling_integration, modeling_diagnostics, eda_validation_runner, modeling_operational_run, modeling_candidate_selection, modeling_operational_baselines, modeling_operational_comparison.

- Share ranking primitives only after tie and aggregation parity. `_fold_vectors@22`, `_average_precision@33`, `calculate_average_precision@38`, `prepare_prediction_results@48`, `select_top_sectors@58`, `rank_predictions@67`, `calculate_ranking_metrics@84`, `calculate_monthly_metrics@90`, `_selection_counts@95`, `_selection_metric@112`, `calculate_recall_top10@128`, `mean_recall_top10@133`, `calculate_precision_top10@143`, `calculate_f1_top10@148`, `calculate_cumulative_gains@153`, `_gains@163`, `build_evaluation_inputs@185`, `_percent@206`, `_classification_rates@210`, `add_ranking_metrics@219`, `_validate_population@226`, `_validate_population_for_dates@240`, `_rank@250`, `_rank_rows@267`, `_cutoff_counts@307`, `tie_diagnostics@319`, `_monthly_results@330`, `_aggregate@355`, `_fold_results@360`, `evaluate_candidates@398`, `build_performance_summary@418`, `_fold_recalls@446`, `development_comparison@460`, `interval@514`
- Keep distinct aggregation and uncertainty semantics. `calculate_annual_capture@176`, `_semester_events@282`, `_annual_counts@373`, `_annual_results@386`, `_sector_bootstrap@475`, `evaluate_operational_baselines@555`, `evaluate_operational_candidates@569`, `_evaluate_operational@587`, `select_operational_candidate@616`

### src/hydrosight/eda/notebook_runtime.py

Local from-imports: hydrosight.source_snapshots. Notebook references: 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13. Test hints (test_ prefix omitted): notebook_runtime, final_validation, modeling_notebook09, eda_validation_runner.

- Keep checkout checks in setup only. `assert_checkout@31`, `prepare_notebook@40`

### src/hydrosight/modeling/diagnostics.py

Local from-imports: relative package, evaluation. Notebook references: 4, 5, 7, 9, 10, 11, 12, 13. Test hints (test_ prefix omitted): hospitals, feature_spatial, notebook_runtime, notebook_modeling, modeling_notebook09, modeling_diagnostics, dvc_automation_contract, eda_preprocessing_parity.

- Keep reusable diagnostics separate from presentation. `calculate_classification_metrics@12`, `summarize_model_metrics@23`, `probability_diagnostics@38`, `history_diagnostics@51`, `calculate_selection_overlap@66`, `calculate_permutation_importance@81`, `keys@70`

### src/hydrosight/modeling/operational.py

Local from-imports: relative package, tracking. Notebook references: 2, 3, 6. Test hints (test_ prefix omitted): weather, modeling_tracking, reviewed_evidence, feature_persistence, eda_validation_runner, modeling_operational_run, modeling_operational_dvc, modeling_import_final_models, modeling_candidate_selection, modeling_operational_calendar, modeling_operational_baselines, modeling_operational_comparison.

- Reuse research functions. Keep evidence and approval checks. `_dvc_source_metadata@49`, `_json_bytes@57`, `_write_json@61`, `_read_json@65`, `_hash@69`, `_lock@75`, `_git@82`, `_source_metadata@86`, `_input_hashes@96`, `_environment@101`, `_records@112`, `prepare_operational_run@117`, `verify_bundle@208`, `_tracking@232`, `_metrics@241`, `publish_operational_run@251`, `main@320`, `input_hashes@141`

### src/hydrosight/eda/notebook_checkout.py

Local from-imports: none detected. Notebook references: 1, 2, 3, 4, 5, 6, 7, 8. Test hints (test_ prefix omitted): notebook_runtime, notebook_modeling, research_notebook_pin, research_model_catalog, modeling_operational_dvc.

- Separate bootstrap from science. Preserve historical revisions. `modeling_revision@28`, `_enable_modeling@81`, `select_notebook_revision@94`, `__init__@47`, `find_spec@52`, `git@102`

### src/hydrosight/modeling/metric_audit.py

Local from-imports: relative package. Notebook references: none detected. Test hints (test_ prefix omitted): reviewed_evidence.

- Share validated metrics. Keep independent evidence checks. `_summary@13`, `notebook_results@22`, `historical_results@42`, `operational_results@70`, `audit@119`

### src/hydrosight/preprocessing/weather.py

Local from-imports: none detected. Notebook references: 3, 8. Test hints (test_ prefix omitted): weather, feature_weather, feature_spatial, source_snapshots, feature_dataframe, feature_validation, main_dvc_entrypoints, dvc_input_versioning, eda_validation_runner, feature_target_observation.

- Keep existing behavior and verify parity before deduplicating. `clean_weather@18`, `process_weather@147`, `main@170`

### src/hydrosight/preprocessing/schools.py

Local from-imports: hydrosight.preprocessing.spatial_grid. Notebook references: 5. Test hints (test_ prefix omitted): schools, feature_spatial, source_snapshots, main_dvc_entrypoints, dvc_input_versioning, eda_preprocessing_parity, feature_target_observation.

- Keep existing behavior and verify parity before deduplicating. `clean_schools@26`, `process_schools@88`, `main@137`

### src/hydrosight/modeling/visualization.py

Local from-imports: relative package, diagnostics, evaluation. Notebook references: 9, 10, 11, 12, 13. Test hints (test_ prefix omitted): notebook_runtime, modeling_integration, modeling_diagnostics.

- Retain reused plots and leave narrative decisions visible. `_select@18`, `_bars@29`, `plot_annual_capture@66`, `plot_baseline_comparison@72`, `plot_gain_vs_baseline@80`, `plot_annual_metrics@88`, `plot_fold_metrics@97`, `plot_tie_selection@105`, `_curve_panels@111`, `plot_precision_recall@133`, `plot_cumulative_gains@151`, `plot_confusion_matrices@167`, `plot_classification_matrices@177`, `_confusion_panels@184`

### src/hydrosight/modeling/shared_search.py

Local from-imports: relative package. Notebook references: 13. Test hints (test_ prefix omitted): shared_search, notebook_runtime, final_validation, reviewed_evidence, modeling_final_config, research_model_catalog, modeling_import_experiments.

- Remove scheduling once callers migrate. Retain result identity and safe resume. `get_families@25`, `get_jobs@36`, `get_modes@40`, `shared_folder@64`, `_publish@80`, `share_panel@92`, `_spec@109`, `_device@116`, `search_settings@121`, `_cache_group@158`, `_file@172`, `run_search@184`
- Preserve prediction alignment and provenance during migration. `protocol@138`, `_row_id@166`, `read_result@240`, `collect@264`

### src/hydrosight/preprocessing/hospitals.py

Local from-imports: hydrosight.preprocessing.spatial_grid. Notebook references: 4. Test hints (test_ prefix omitted): hospitals, feature_spatial, source_snapshots, main_dvc_entrypoints, dvc_input_versioning, eda_preprocessing_parity, feature_target_observation.

- Keep existing behavior and verify parity before deduplicating. `clean_hospitals@26`, `process_hospitals@70`, `main@103`

### src/hydrosight/modeling/data_preparation.py

Local from-imports: relative package. Notebook references: 9, 10, 11, 12, 13, 14. Test hints (test_ prefix omitted): notebook_runtime, final_validation, notebook_modeling, reviewed_evidence, modeling_integration, modeling_diagnostics, modeling_final_config, feature_engineering_v4, modeling_operational_run, modeling_import_experiments, modeling_candidate_selection, modeling_operational_calendar, modeling_operational_baselines, modeling_operational_comparison.

- Keep temporal checks. Replace positional fold access with named fields. `load_development_data@16`, `validate_dataset@27`, `_validate_dataset@40`, `prepare_temporal_folds@107`, `_prepare_temporal_folds@119`, `_report_month@188`, `build_operational_calendar@201`, `_validate_operational_panel@293`, `load_operational_data@301`, `prepare_operational_folds@310`, `validate_break_history@318`, `load_break_history@331`, `load_source_dates@337`, `holdout_months@346`, `v4_predictors@356`, `split_xy@125`, `months@175`, `cv_params@179`, `selection_budget@184`

### src/hydrosight/modeling/final_validation.py

Local from-imports: relative package. Notebook references: none detected. Test hints (test_ prefix omitted): final_validation, modeling_final_config.

- Consolidate only equivalent checks. Protect retrospective data. `refit@11`, `load_test@30`, `coverage@45`

### src/hydrosight/modeling/publish_reviewed.py

Local from-imports: relative package. Notebook references: none detected. Test hints (test_ prefix omitted): reviewed_evidence.

- Preserve review gate before native publication. `publish_and_check@13`

### src/hydrosight/preprocessing/water_breaks.py

Local from-imports: none detected. Notebook references: 1, 2, 6, 10, 12, 13. Test hints (test_ prefix omitted): water_breaks, break_history, notebook_runtime, final_validation, source_snapshots, main_dvc_entrypoints, eda_preprocessing_parity.

- Keep existing behavior and verify parity before deduplicating. `clean_water_breaks@21`, `process_water_breaks@73`, `main@90`

### src/hydrosight/preprocessing/spatial_grid.py

Local from-imports: none detected. Notebook references: 2, 4, 5, 6, 7, 12, 13, 14. Test hints (test_ prefix omitted): spatial_grid, break_history, feature_spatial, notebook_runtime, source_snapshots, main_dvc_entrypoints, dvc_input_versioning, eda_preprocessing_parity, modeling_operational_dvc, feature_target_observation.

- Keep existing behavior and verify parity before deduplicating. `validate_boundary@34`, `load_official_boundary@44`, `load_saved_boundary@51`, `boundary_geometry@59`, `boundaries_equal@64`, `boundary_fingerprint@71`, `grid_version@76`, `generate_grid@82`, `grids_equal@106`, `load_manifest@119`, `_save_geojson@125`, `_save_manifest@135`, `activate_grid@152`, `show_grid@187`

### src/hydrosight/preprocessing/break_history.py

Local from-imports: none detected. Notebook references: 6, 8, 10, 12, 13, 14. Test hints (test_ prefix omitted): break_history, notebook_runtime, feature_temporal, final_validation, main_dvc_entrypoints, modeling_diagnostics, modeling_operational_dvc.

- Keep existing behavior and verify parity before deduplicating. `assign_breaks_to_grid@23`, `aggregate_break_history@79`, `build_and_save_break_history@98`, `main@155`

### src/hydrosight/modeling/import_experiments.py

Local from-imports: hydrosight.modeling, tracking. Notebook references: none detected. Test hints (test_ prefix omitted): modeling_import_experiments, modeling_import_final_models.

- Unify offline exchange after verifying historical imports. `sha256_file@23`, `digest@28`, `require_close@33`, `verify_search@38`, `prepare@59`, `verify_manifest@123`, `publish@144`, `main@192`

### src/hydrosight/modeling/import_final_models.py

Local from-imports: relative package, tracking. Notebook references: 1, 2, 4, 5, 6, 7, 10, 12, 13, 14. Test hints (test_ prefix omitted): feature_weather, eda_preprocessing_parity, modeling_operational_run, modeling_operational_dvc, modeling_import_final_models.

- Retain model provenance until migration is verified. `read_json@54`, `verify_hash@58`, `verify_sources@64`, `scientific_environment@111`, `tree_hashes@131`, `read_holdout_metrics@146`, `package_estimator@179`, `prepare@234`, `verify_bundle@279`, `development_run@316`, `registered_version@325`, `verify_remote_artifacts@358`, `publish@375`, `main@429`

### src/hydrosight/features/feature_engineering.py

Local from-imports: hydrosight.preprocessing.spatial_relationships, hydrosight.source_snapshots. Notebook references: 7, 8, 9, 10, 11, 12, 13, 14. Test hints (test_ prefix omitted): break_history, feature_target, feature_weather, feature_spatial, notebook_runtime, feature_temporal, feature_diameter, feature_neighbors, feature_dataframe, feature_validation, feature_persistence, main_dvc_entrypoints, eda_validation_runner, feature_engineering_v4, modeling_operational_dvc, feature_target_observation.

- Keep existing behavior and verify parity before deduplicating. `load_processed_data@37`, `load_spatial_grid@47`, `select_pipe_sectors@54`, `load_sector_summary@74`, `extract_geometry@82`, `_assign_services_to_grid@90`, `assign_hospitals_to_grid@119`, `assign_schools_to_grid@125`, `aggregate_weather_features@131`, `print_weather_summary@219`, `aggregate_geographic_features@233`, `build_temporal_features@273`, `build_neighbor_features@305`, `build_target_variable@363`, `calculate_last_available_month@517`, `build_feature_dataframe@570`, `append_neighbor_features@613`, `load_sector_diameter@632`, `append_diameter_feature@640`, `validate_feature_dataframe@677`, `save_feature_dataframe@1024`, `print_historical_baseline@1094`, `main@1136`

### src/hydrosight/modeling/infrastructure_study.py

Local from-imports: relative package, hydrosight.preprocessing.spatial_relationships. Notebook references: 6, 12, 14. Test hints (test_ prefix omitted): shared_search, break_history, cache_versions, feature_weather, feature_spatial, notebook_runtime, final_validation, modeling_notebook09, modeling_integration, infrastructure_study, modeling_final_config, eda_validation_runner, research_model_catalog, modeling_import_final_models, modeling_candidate_selection, modeling_training_operational, modeling_operational_comparison.

- Preserve historical study and compare shared computations. `versions@33`, `pipe_features@39`, `inventory@70`, `eligible_history@99`, `remote_history@104`, `inputs@127`, `estimator@155`, `_worker@172`, `_fit@177`, `screen@196`, `evaluate@239`, `cohorts@280`, `paired@287`, `history_panels@310`, `extended_screen@315`, `align@121`, `aggregate@300`

### src/hydrosight/features/feature_engineering_v4.py

Local from-imports: none detected. Notebook references: none detected. Test hints (test_ prefix omitted): feature_engineering_v4, modeling_operational_dvc.

- Keep existing behavior and verify parity before deduplicating. `build_v4@13`, `main@46`

### src/hydrosight/preprocessing/spatial_relationships.py

Local from-imports: none detected. Notebook references: 6, 7, 12, 13, 14. Test hints (test_ prefix omitted): feature_spatial, notebook_runtime, main_dvc_entrypoints, modeling_operational_dvc.

- Keep existing behavior and verify parity before deduplicating. `assign_pipes_to_grid@18`, `aggregate_pipe_features@46`, `export_sector_summary@90`, `main@139`

### src/hydrosight/source_snapshots.py

Local from-imports: none detected. Notebook references: 7. Test hints (test_ prefix omitted): feature_target, notebook_runtime, source_snapshots, main_dvc_entrypoints, eda_validation_runner, feature_target_observation.

- Keep existing behavior and verify parity before deduplicating. `_read_yaml@38`, `_locked_dependencies@42`, `approved_sources@47`, `locked_water_break_snapshot@122`

### scripts/docker_image.py

Local from-imports: none detected. Notebook references: none detected. Test hints (test_ prefix omitted): docker_registry_contract.

- Keep existing behavior and verify parity before deduplicating. `recipe_digest@24`, `approved_reference@33`, `main@53`

### scripts/diagnose_r2_read.py

Local from-imports: none detected. Notebook references: none detected. Test hints (test_ prefix omitted): dvc_automation_contract.

- Keep existing behavior and verify parity before deduplicating. `check@37`

### scripts/verify_eda_parity.py

Local from-imports: hydrosight.eda.notebook_runtime, hydrosight.features, hydrosight.features.feature_engineering, hydrosight.preprocessing.spatial_relationships, hydrosight.source_snapshots. Notebook references: none detected. Test hints (test_ prefix omitted): weather, notebook_runtime, docker_dev_contract, eda_validation_runner.

- Consolidate repeated comparisons while retaining real-data validation. `publication_pending@33`, `select_scope@56`, `resolve_scope@72`, `adapt_cell@98`, `run_notebook@124`, `compare_baseline@171`, `verify_weather_features@195`, `verify_temporal_integrity@244`, `verify_features@291`, `render_summary@414`, `main@537`, `feature_only@58`, `check@551`, `reviewed_data_status@560`, `validate_inputs@567`, `visit_ImportFrom@102`, `visit_Expr@109`, `validate_final_status@589`

### scripts/validate_docker_dev.py

Local from-imports: none detected. Notebook references: none detected. Test hints (test_ prefix omitted): docker_dev_contract.

- Keep existing behavior and verify parity before deduplicating. `main@18`

### scripts/compare_dvc_artifacts.py

Local from-imports: none detected. Notebook references: none detected. Test hints (test_ prefix omitted): dvc_artifact_diagnostics.

- Keep existing behavior and verify parity before deduplicating. `output_paths@25`, `snapshot@37`, `sha256@53`, `rows@58`, `is_number@77`, `finite_decimal@81`, `record@88`, `compare_values@99`, `compare_file@129`, `artifact_files@165`, `compare@176`, `main@214`

### scripts/diagnose_temporal_shift.py

Local from-imports: hydrosight.modeling. Notebook references: none detected. Test hints (test_ prefix omitted): temporal_shift.

- Keep existing behavior and verify parity before deduplicating. `initialize@25`, `evaluate@32`, `windows@53`, `inner_dates@57`, `year_end@62`, `controls@66`, `run@87`

### scripts/summarize_temporal_shift.py

Local from-imports: none detected. Notebook references: none detected. Test hints (test_ prefix omitted): temporal_shift, research_model_catalog.

- Keep existing behavior and verify parity before deduplicating. `segment@12`, `profile@16`, `distribution@22`, `load_ranked@35`, `decompose@52`, `paired_counts@62`, `intervals@68`, `drift_counts@80`, `study@96`


## Phase 7.1 checkpoint — 2026-12-29

The dependency audit was approved after confirming the local Mac uses
macOS 27.3.1 ARM64 and Python 3.13.3. The Colab snapshot used Python 3.13.18
with NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, XGBoost 3.4.1,
CatBoost 1.2.10, LightGBM 4.7.0, interpret-core 0.7.8 and MLflow 3.19.0.
The Docker historical dependency constraints and image are different.
The approved image and its recipe, original requirements, notebook setup
pins, DVC lock, scientific source, and archived results remain byte-identical.
No original Drive files, historical tracking store, R2 or production accessed.

### Candidate implementation

Base remote commit: `5d75b4e96b19e89779abb3b95d4632de1a13e40b`. The ordinary
automation was finished and recovery paused before the isolated checkout.
The new candidate uses Python 3.13.18, uv 0.13.15, one pyproject.toml and
one universal uv.lock with 224 possible distributions, 202 installed on
Linux x86_64 without the optional torch GPU-detection extra. All resolved
names have one version. There is one unavoidable prerelease indirect dependency,
opentelemetry-semantic-conventions 0.67b2. Stable direct dependencies include:

|Package|Candidate|
|---|---|
|numpy|2.6.0|
|pandas|3.1.2|
|scipy|1.18.1|
|scikit-learn|1.10.0|
|pyarrow|26.0.1|
|geopandas|1.2.1|
|shapely|2.2.0|
|pyproj|3.8.0|
|pyogrio|0.13.0|
|rasterio|1.5.2|
|xgboost|3.5.0|
|catboost|1.2.10|
|lightgbm|4.7.0|
|interpret-core|0.7.8|
|imbalanced-learn|0.14.2|
|joblib|1.6.0|
|matplotlib|3.11.2|
|seaborn|0.13.2|
|mlflow / mlflow-skinny|3.19.0|
|dvc / dvc-s3|3.68.0 / 3.3.0|
|SQLAlchemy / psycopg2-binary|2.1.10 / 2.9.13|

PyArrow is constrained by MLflow; botocore 1.44.23 by aiobotocore;
cryptography 48.0.1 and pyOpenSSL 26.2.0 preserve the audited Intel macOS
wheel-compatible solution. The optional torch 2.16.0 profile is resolved,
not GPU-tested; it excludes Intel macOS. The base candidate uses one lock
across all four audited platform markers. See [candidate environment guide](candidate-environment.md)
for the isolated PyCharm interpreter, Colab kernel installation and verification,
updated Docker candidate and isolated MLflow Compose review. The old Docker
recipe still resolves to its approved image; no publication or new approval.
The new optional CI check builds locally on PR/manual execution, with no
publication, credentials, or reserved evaluation. No workflow dispatch.

### Validation and remaining gaps

- Downloaded CPython 3.13.18 into a private temporary interpreter directory
  and installed the locked candidate into an independent venv. `uv lock
  --check` and `uv pip check` passed; the strict verifier confirmed all 202
  selected distributions and the exact Python patch. GEOS 3.14.1,
  PROJ 9.8.1, pyogrio GDAL 3.12.4, rasterio GDAL 3.12.2.
- Linux x86_64 CPython 3.13.18:
  `PYTHONPATH=src HYDROSIGHT_REQUIRE_RESEARCH_MODELS=1 python -m pytest -q --ignore=tests/test_final_validation.py --tb=short -rs`.
  477 passed, 72 subtests passed, no skips. This includes three new candidate
  lock, rejection and offline Docker contract tests.
- Verified all six source snapshots from the existing read-only phase 7
  local copy, then reproduced the first three stages in a disposable output
  directory. Hashes were identical to the previous phase 7 rebuild, not
  necessarily to the historical lock. Preprocess
  `880602fd7107def6cf75b48686cc8ab5.dir` (locked differs);
  break history `0d0c8cec40a1fdf4423e17f6cebd44c7.dir` (locked matches);
  spatial relationships `44e012ac7654efff66cc44203fe2574b.dir`
  (locked differs). No remote pulls, pushes or full feature/operational stage.
- Reconstructed 228,956 development rows through July 2023 using only
  ruptures from January 2000 onward and observation coverage through December
  2023. Fold positive counts 921/930/965. Replayed Notebook 14's six baseline
  rules and five subgroups using native branch cells, with 252 selections per
  month. All corresponding archived metrics matched within 0.000001
  percentage points (maximum absolute difference 4.981e-7). No new model
  training or reserved evaluation.
- Started MLflow 3.19.0 with a disposable local PostgreSQL 16.2 instance.
  Imported the reviewed archived development JSON (SHA-256
  `2c3085131340b514723e20eeface50f854e5d3b32bdd1c81273fb92de0f44d9c`).
  First import created 64 runs; second reused all 64; verified all 64 downloaded
  evidence artifacts. Stopped the services. No historical store access,
  model promotion, or new evidence labeled as historical.
- Actual Docker engine, candidate base image digest, hosted CI, Apple
  Silicon native installation, Colab kernel and optional CUDA profile
  remain unverified. The numbered notebook cells retain the historical
  bootstrap; full candidate notebook bootstrap/replay and the missing locked
  diameter, features and validation report require further evidence. The
  5 EBM row divergences from phase 7 and full V1–V4, six-stage DVC and real
  operational parity are not resolved by dependency standardization.

Phase 7 remains open. This commit is a candidate environment checkpoint,
not an approved replacement of the historical runtime or model. Wait for
further scientific validation and user approval before repointing the
approved image, advancing, or using Confluence/Jira. No phase 8, notebook 15,
reserved evaluation, merge, deployment, or publication.

## Phase 7.1 continuation — Docker-first development and notebook lock

User-approved correction: PyCharm must execute in Docker, not a native macOS
venv, and notebooks 01–14 must use the same candidate dependency lock.
Remote starting point: `4ab8afde6d350f9763bc169fe6d1103c039dc629`.
Checked that the regular automation was finished and recovery paused. Used
an isolated checkout. Before editing, verified all 14 current Git notebook
blob IDs against the remote branch and all 14 original Git backup blob IDs.
Rechecked the independent Drive backup listing (distinct IDs) and the byte
counts of the already downloaded 14 copies. No Drive files edited or original
outputs reattached; no Notebook 15 content read.

### Changes

- `compose.candidate.yaml` is the isolated local development service:
  Linux AMD64, candidate Dockerfile, a dedicated persistent candidate volume,
  Jupyter server bound to host loopback, and only explicitly supplied R2 read
  credential variables. PyCharm can use its Docker Compose interpreter
  or its authenticated Jupyter server. `run_docker_dev.sh` now defaults
  to the candidate Docker service; `--historical` explicitly preserves
  the previous immutable reviewed image path.
- Added ipykernel 7.4.0 and jupyter-server 2.21.3 to the existing universal
  lock. The solver added 38 distribution names including platform-specific
  entries. No pre-existing resolved package version changed. The Linux
  CPU environment has 239 installed distributions; the universal lock has
  262 possible distributions, including the optional GPU-detection profile.
  Python remains 3.13.18.
- All 14 branch notebooks use a shared small bootstrap and verify the
  executing interpreter and every locked package before data access.
  No notebook installs separate libraries, fetches moving main, or imports
  the original Drive bootstrap. Candidate source stays on the refactoring
  branch. Independent local snapshot clones retain the exact historical
  V1/V2/V3 and Notebook 14 data revisions. Verified all four data revisions
  are ancestors of the starting remote commit. No historical pin changed.
  Candidate cache paths include the full code commit and lock hash and
  cannot use the historical Drive directory. Notebook 13 can prepare its
  locked panel in Docker instead of depending on a Mac/Drive cache, while
  retaining its original RF/Colab default worker allocation and job set.
  Notebook 11 uses the locked optional GPU detection profile only with
  explicit opt-in; default CPU. Notebook 14 fresh evidence identifies
  the actual candidate source revision, not the historical data commit.
  Archived evidence remains distinct.
- Offline CI candidate checks include notebook/setup changes. The
  original approved Docker recipe, DVC lock and stages, historical
  requirements, model definitions, original notebook data snapshot pins
  and archived evidence are unchanged. No publication or workflow dispatch.

### Evidence and gates

- Fresh CPython 3.13.18 Linux x86_64 candidate sync:
  `uv lock --check`, `uv pip check`, and strict version verifier passed
  for 239 distributions. No scientific dependency version changed from
  the preceding candidate checkpoint.
- Regression excluding the reserved evaluation:
  480 passed, 72 subtests passed, no skips (three additional candidate
  contracts). After final guard and local runner changes, targeted
  candidate/registry checks passed 9 tests. 14 notebook schemas and
  Python cell syntax passed. The original image reference still resolves
  to its previously reviewed immutable digest. Git diff and shell syntax
  checks passed.
- Snapshot contract tests create a disposable real Git repo, verify
  independent pinned clone and repeat cache identity, and reject a native
  kernel or unavailable read-only credentials. These are tests, not
  real-data replay. All changed scientific notebook cells were restricted
  to notebook initialization, retrieval, worker routing and fresh evidence
  provenance; no model definitions or metric computations changed.
- Docker engine not installed in this execution environment. A smoke attempt
  with the installed Jupyter kernel was blocked by the executor's ZeroMQ
  socket permissions (TCP and IPC both reported Operation not permitted).
  Thus actual Jupyter server/kernel connectivity, Docker image build and
  PyCharm/Colab installation remain unverified. The guide provides the
  local Docker commands and Colab locked setup. No full notebook execution,
  model training or new real-data result is claimed here.

Phase 7 remains open: missing locked artifacts, historical DVC differences
and EBM divergences remain from the previous checkpoint. No historic
MLflow, original Drive, R2 access, main, backup branch, production, merge,
deployment, reserved evaluation, or phase 8. Do not replace the approved
image or advance until the remaining validation gates pass.

### Candidate Docker cache permission follow-up

- The user reported a successful local Docker Compose build and workspace
  container start on macOS. The subsequent version check failed because uv
  could not create `/tmp/.cache/uv` as the non-root runtime user.
- The candidate Dockerfile now sets `UV_CACHE_DIR=/tmp/hydrosight-uv-cache`
  and removes that build cache before switching to the runtime user. This
  avoids the potentially root-owned `/tmp/.cache` parent. The guide includes
  a one-off workaround for already-built images.
- Non-root Linux validation with a fresh writable cache directory and uv
  0.13.15: Python 3.13.18, all 239 selected locked distributions verified,
  offline lock check and installed dependency compatibility passed;
  candidate contract tests: 6 passed. Docker engine unavailable here;
  the rebuilt image and the original verification command still need
  confirmation on the user's Mac.
- No dependency, notebook, model, data, or historical asset changed. This
  runtime fix does not close the remaining phase 7 scientific gates.

### Colab-native compatibility candidate (phase 7.1 follow-up)

- User evidence: the corrected Docker image started on macOS; Python
  3.13.18 and 239 locked distributions verified. The equivalent global
  Colab installation verified the lock but failed `pip check` with 21
  reported conflicts, including the native notebook transport. An earlier
  runtime also lost its checkout and uv after restart; the cause is not
  established. A clean runtime initially reported a missing Jedi dependency.
- Prefer one common lock compatible with Colab instead of replacing its
  kernel, patching individual notebooks, or maintaining different scientific
  versions. The new resolution satisfies all 21 reported requirement
  constraints. The native pins are pandas 2.2.3, google-auth 2.63.1,
  ipython 7.34.0, ipykernel 6.17.1, jupyter-server 2.21.1 and tornado 6.6.1;
  NumPy resolves to 2.4.6. Other transitive constraints cover the reported
  preinstalled dependents. Cryptography 51.0.1 and pyOpenSSL 26.5.1 replace
  the older pair; the resolver retained all four platform markers. No
  separate environment lock or historical dependency file was introduced.
- Fresh isolated Linux x86_64 CPython 3.13.18: locked sync and dependency
  check passed; 238 active distributions verified (261 total lock packages
  including optional/platform dependencies). IPython and ipykernel imports
  and a simple interactive NumPy/Pandas cell passed. The regression suite
  excluding the reserved evaluation passed 480 tests and 72 subtests, with
  one pandas future warning in the Notebook 09 experiment. The additional
  test checks all 21 reported constraints and Jedi; candidate contracts
  passed 7 tests. The new preparation helper completed in the already
  synced environment, with pip check clean and no package reinstall.
- The guide provides a first-cell pilot for Notebook 01: clone if needed,
  install only when the lock is not already satisfied, verify the active
  environment including pip check, and signal a kernel restart if
  required. No numbered notebook or Drive file changed in this checkpoint;
  generalize only after the actual Colab pilot passes.
- Remaining gates: actual clean Colab runtime with the revised lock,
  GPU profile, Docker rebuild on the user's Mac, real inputs and historical
  scientific parity. The local resolver/test evidence does not establish
  that every preinstalled Colab package is compatible. In particular,
  changing pandas and NumPy can affect numerical behavior; do not reuse
  candidate caches across revisions or claim parity from dependency checks.
  No notebook training, reserved evaluation, data write, historical store
  access, merge, deployment or phase 8.

### Colab pilot: remaining MoviePy constraint

The user's first revised Colab preflight reported exactly one remaining
global conflict: the preinstalled MoviePy 1.0.3 requires decorator >=4.0.2,
<5. MoviePy is not a HYDROSIGHT dependency; decorator is shared with
IPython. The common lock now resolves decorator 4.4.2 instead of 5.3.2.
No other locked package version changed. Fresh isolated CPython 3.13.18
sync: 238 locked distributions verified, installed dependency check passed,
7 candidate contract tests passed, and an interactive IPython NumPy/pandas
cell passed. The full 480-test regression was run at the preceding
checkpoint, not repeated for this single transitive adjustment. Actual
Colab pip check must be rerun before proceeding; no notebook, Drive file,
Docker historical environment, model, or data was modified.

### Historical EDA and modeling cutoff correction (2026-12-29)

- Clarified the scientific policy: the full historical rupture record remains
  in raw/cleaned datasets and descriptive EDA. Only modeling excludes events
  dated before 2000-01-01, including lag and neighborhood counts; pipe
  installation years are unaffected. Existing, stricter modeling/baseline
  windows are unchanged. No historical data or model artifact was rewritten.
- Verified the Git backup at `30f80fabfd38475e364f81ece109a877be3754b1`
  (original blobs for 01, 02 and 06) and the distinct Drive backup folder
  listing before editing. Restored the full historical load and analysis in
  01, 02 and 06, including the archived 1982–1986 chart, historical date
  precision interpretation and separate 2000–2025 exploratory views in 01.
  Removed the corresponding cutoff from the EDA parity audit. The production
  cleaning and monthly aggregation functions already retain all years;
  neither needed a code change. Apply the floor at the temporal, neighborhood,
  target and modeling baseline boundaries instead. Existing V4 and Notebook
  14 history guards remain in place. Numbered branch copies contain no saved
  execution outputs.
- Real snapshot `342a67f485ed892ccedc032af83fdeab627ebb88` carried 37,555 raw
  events (30,062 before 2000), 17 incomplete records and 18 probable duplicate
  excess records; 37,520 clean events (30,048 before 2000 and 7,472 from
  January 2000 onward), earliest date 1956-01-01. The corrected Notebook 01
  export matches the local cleaned DVC file, whose MD5
  `75565449c2f953925588bd270b572153` matches the frozen lock. Notebook 06
  aggregated all 37,520 assigned events and matched the frozen monthly
  history file (MD5 `3cf05c85df65e1f48fc8df08fbe0d2e0`).
- Replayed the analytical cells in 01 (10 code cells), 02 (32), and 06
  (10) using the verified local source copies and the existing EDA parity
  runner; all exported tables matched their local comparison inputs.
  Browser downloads, remote input pulls and external basemap tiles were
  omitted; this is not a fresh end-to-end Colab run. Notebook 02 (60,706
  pipes) and 06 (3,615 sectors) matched the reconstructed local tables, not
  the historical locked bytes: pipe MD5 `ee04516cb71dff33fb99cfed07fcdfe3`
  differs from `0c079136a773c32730d1983a663f95ec` and sector summary MD5
  `e50b99c1ed21a92f6fb26be708e34986` differs from
  `53e8453beab933031fb08778f038e1f2`. These existing phase 7 discrepancies
  remain open.
- On 228,956 reconstructed development sector-months through July 2023,
  temporal and neighborhood feature values were exactly equal for full
  history versus explicitly cutoff-filtered history. V4's two disjoint
  block values likewise matched both input scopes and the reconstructed
  development blocks exactly. No model fitting or reserved evaluation.
- CPython 3.13.18, unchanged candidate lock SHA-256
  `a17312de8f6bcf0b61fca3b584f5ea3006690e1412b349aa43a8e5413c22033a`:
  regression suite excluding the reserved evaluation passed 483 tests and
  72 subtests (one existing pandas future warning). Added boundary tests
  for the direct lag and neighborhood lag and strengthened EDA load/cleaning
  regression to retain a real-shaped pre-2000 test record. DVC lock unchanged.
- Uploaded output-free corrected copies of 01, 02 and 06 to a new subfolder
  of the refactored Drive copies:
  https://drive.google.com/drive/folders/1MIyqjwde-0Uo6tAgibn9eFAXyybMCqb6.
  Verified all three names and byte sizes by folder readback. The previously
  executed Notebook 01 and other existing copies were left intact; rerun
  the corrected notebooks on Colab rather than transferring prior outputs.
- Phase 7 is still open: missing historical locked diameter, feature and
  report artifacts, DVC differences and EBM deviations remain. No original
  Drive, R2, historical MLflow, primary or backup branch, production, merge,
  deployment, notebook 15, reserved evaluation, phase 8, or Jira/Confluence
  changes.

### Shared Colab startup for notebooks 01–14 (2026-12-29)

- Checked the fourteen original Git blobs at backup commit
  `30f80fabfd38475e364f81ece109a877be3754b1`, the Drive backup listing and
  the current branch files before editing. The previous Colab pilot on
  `9259804` completed Notebook 01 with 37,520 clean events and matching Python
  preprocessing. The saved Notebook 06 session continued after install
  status 10. Notebook 02 reached a separate Colab secret timeout.
- The first code cell now establishes the branch checkout, prepares the
  locked environment and only then imports HYDROSIGHT. A clean older checkout
  can fast-forward to acquire the helper. Docker skips Colab preparation.
  The helper checks loaded file identities across installation. A changed
  loaded file requests a hosted kernel restart before import. In-memory
  variables are lost on restart and the user must run all again after
  reconnecting. A kernel already using HYDROSIGHT stops for manual restart.
  R2 secret timeouts retry once. Notebook 08 uses the shared read-only
  retrieval path instead of a second credential block.
- Unchanged Python 3.13.18 and 238 selected distributions verified. All
  fourteen setup cells passed both Colab and Docker path checks with real
  local Git and simulated host services. The targeted suite passed 36 tests,
  including restart decisions, failed preparation and bounded secret retry.
  No live Colab restart, Docker engine, R2 transfer, model run or reserved
  evaluation was performed. Existing phase 7 scientific gaps remain open.
  No DVC or environment lock changes. Drive delivery uses existing file
  IDs only, with the validated historical Notebook 01 retained separately.
- The regression run excluding reserved evaluation passed 488 tests and
  72 subtests with the existing Notebook 09 pandas warning. The extra
  timeout retry test was added during that run and passed in the targeted
  suite above.

### Isolated Colab course controller (2026-12-29)

- Added one entry point, `colab/00_HYDROSIGHT.ipynb`, for a single selection
  from 01–14 per run. It uses the branch source, a private uv tool and a
  separate locked Python environment. No hosted installation or restart.
  Only the controller needs notebook access to the user's read-only secrets.
  The isolated worker uses the candidate initializer and existing pinned
  data retrieval. It skips the direct-mode bootstrap, browser downloads
  and external basemap tiles. Tables and plots are returned to the controller.
- The saved Drive 03 run failed its weather module assertion. Verified the
  original Git blob and Drive backup listing before editing. Check the
  module against the candidate source, keeping the historical checkout for
  data. Updated the parity runner to provide the same source root.
- Targeted tests: 75 passed plus three subtests. Includes simulated clean
  and warm controller starts, selection bounds and compilation of the worker
  cells for 01–14. Replayed analytical cells of 01–06 in separate locked
  Python 3.13.18 processes with local real data and substituted checkout
  and input retrieval. Completed with 37,520 breaks, 60,706 pipes, 3,980
  weather rows, five hospitals, 504 schools and 3,615 sectors. Verified
  14 PNG signatures and 34 HTML outputs. Tests do not establish remote
  access, hosted installation, live rendering, GPU or end-to-end execution
  of 07–14. No training, reserved evaluation, publication or lock change.
  The previously documented DVC and EBM gaps remain open.

### Colab course menu (2026-12-29)

The controller lists 01–14 with descriptions and one **Executer** button
per row. Opening the menu starts no worker. The existing isolated runner
handles one selection at a time. Results appear below the menu.

Verified the previous Drive controller sources against Git revision
`b63136e` and checked Drive version history before editing. The new
controller starts without saved outputs. No numbered notebooks changed.

All 39 tests in test_colab_controller.py, test_candidate_environment.py
and test_notebook_runtime.py passed. Simulated clicks covered every row,
failure and interruption. Hosted Colab rendering and live execution remain
unverified. No scientific results or dependencies changed.

### Course menu progress indicators (2026-12-29)

Verified the controller against Git revision `6d18d88` and the current
Drive revision before editing. The active button now reads **En execution**.
All buttons stay disabled during the run and reset afterward. Only successful
runs receive a green check. Marks last until a rerun or menu reload.

Notebook format validation and all 39 tests in the three menu checkpoint
suites passed. Simulated clicks covered disabled buttons, success, failure,
interruption and a failed retry. Hosted Colab rendering remains unverified.

### Compact menu and separate output panels (2026-12-29)

Checked the Drive revision and matched all three controller cell sources
to `d7bca4a`. Reduced row spacing and grouped each notebook's output in
its own expandable panel for the current menu session. A rerun clears
only its own panel. Scoped CSS adds scrolling, sticky headers and striped
rows to HTML tables without parsing or changing the values.

Notebook format validation and 40 tests passed across test_colab_controller,
test_candidate_environment and test_notebook_runtime. Simulated panel
selection and reruns preserved the other output widgets. A pandas table
retained its original HTML. Hosted rendering and memory use with long runs
remain unverified. No numbered notebooks or scientific calculations changed.

### Private Colab recovery and tracking review (2026-12-29)

Verified the current Drive revision and all three controller sources against
`0ea990f`. The worker signals each completed code cell. The controller
saves cell output chunks by attempt and checks the complete stream digest
on restore. Partial attempts never receive a completion mark. The private
Drive mount also holds the existing candidate training caches and the
offline Notebook 14 evidence. Retries rebuild state and may reuse completed
fits or searches in 09, 10, 11, 13 and 14. No mid-fit resume is claimed.

DVC still reads the pinned targets. The numbered 09–13 sources do not
provide the same offline MLflow export as 14. Review compatible experiment
metadata and deduplication rules before extending that exchange. No live
imports, historical writes, protocol changes or numbered notebook edits.

Notebook format validation and 52 tests passed in test_colab_controller,
test_candidate_environment, test_notebook_runtime, test_cache_versions,
test_shared_search and test_development_exchange. One IPython SQLite
deprecation warning. Tests included simulated storage, a missing chunk,
failed worker, lock change, menu restoration and a synthetic IPython cell
failure. Hosted Drive sync, actual sleep, recovery across live Colab VMs,
storage consumption and full training replay remain unverified.

### Colab evidence at 87213fe and Notebook 13 recovery

Verified 345 cell chunks against all 14 latest completion digests. The
worker reached the end of 13 while the split search was still incomplete.
The second attempt reused RF E00. The previous Colab assignment excluded
RF E13, RF E16 and RF E21. Those jobs were never assigned to that worker.

Historical comparisons use stored output precision. The main counts for
01–06 agree. Notebook 07 has a truncated historical table. Notebook 08
checked five features or targets on 228,956 development rows. The old
checks covered 306,952 rows. In 09 selected RF retained 25.43% recall
but initial RF changed from 21.65% to 22.81%. The 10 ranking matches Drive.
Compared with Drive, 3 of 11 displayed recalls changed in 11 and 36 of 46
common displayed means changed in 12. The historical Drive 12 also includes
two E21 entries absent from the Git comparison. The 13 XGBoost scores
agree at three decimals, while RF E00 moved from 39.821% to 39.857%.
The 14 offline export passed protocol validation. Against the verified
archive, 57 of 64 rows agreed within 0.000001 pp and exact counts.
Seven RF rows differ. CatBoost with 16 years and no inventory still leads
at 43.975975%. These checks do not establish scientific parity.

Verified the original Git blob at cdc000b and the independent Drive backup
before editing the candidate. Notebook 13 now defaults to ALL in Colab.
It requires all eight results before reporting success in that mode. Local
and optional split assignments remain available. No estimator, budget,
feature, ranking or data changes. Only the reviewed development panel and
five compatible search results from 87213fe qualify for this one-time
GPU-profile handoff. Do not transfer fitted estimators or completion marks.

Notebook runtime, shared search, controller, environment and modeling
tests passed (48 tests and three subtests, one IPython SQLite warning).
Read the 228,956-row panel and checked all five result files with the
original search signature and 30,192 validation rows per fold. Replayed
the five jobs with fitting disabled and verified the incomplete ALL guard.
The three missing fits and combined Colab evaluation remain pending.
No reserved evaluation, MLflow import, publication or deployment.

### Refresh the Colab checkout on menu startup

The latest 13 attempt used 87213fe and the five-job COLAB assignment
after 053ee0e had enabled ALL. The fixed checkout path kept the old source
across kernel restarts. The menu now resolves only the course branch at
startup, selects a separate checkout by commit and verifies its HEAD.
It fails on a mismatch rather than silently using a stale checkout.

Verified Git and Drive controller sources before editing (Drive had GPU
detection enabled). Notebook format validation and 46 tests passed across
the controller, notebook runtime, environment and shared search suites.
A local Git test switched from COLAB to ALL without a kernel restart and
preserved the old checkout. Hosted reconnection remains unverified.

The local RF E13 search was stopped at user request after 22 completed
configurations. No new search result was produced. RF E13, E16 and E21
remain pending. Only the previously validated panel and five finished
searches qualify for the GPU cache handoff. No completion flag was copied.

### Per-notebook retraining and optional forest parallelism

Verified controller sources against fa6a357 and the existing Drive
revision (GPU detection enabled on Drive). Each row has an unchecked,
single-use **Forcer le réentraînement** option. Training caches are now
isolated by notebook as well as revision, lock and profile. A forced run
sets the old cache aside until success. A retry without forcing can reuse
the new partial work. The five validated search files and matching
development panel remain eligible for the Notebook 13 GPU profile only.

For controller-driven Notebook 13 forests, save validation labels and
probabilities per fit instead of the fitted trees. The key binds training
inputs, estimator, library versions and validation features in order.
Completed jobs retain the existing NPZ contract. The optional
PARALLEL_RF_FOLDS setting divides CPUs across three folds when possible.
The original 50 configurations, seed, monthly selection and recall remain
unchanged. Fixed-order prediction in parallel mode addresses a 1.11e-16
difference observed in a synthetic exact-equality test with threaded
prediction. Retraining from scratch still requires all eight searches.

Local synthetic timing only (nine CPUs, 24,000 rows, 21 columns, three
folds, 60 trees per fit, three trials per mode). Median fit and predict
time was 4.046 s with sequential folds and 2.978 s with parallel folds.
The three saved tree files used 2,163,097 bytes versus 193,530 bytes for
the prediction checkpoints. No real Notebook 13 execution, hosted timing,
full scientific parity or completion of the pending forests is claimed.

Notebook format and cell compilation passed. The 72 targeted tests across
controller, candidate environment, notebook runtime, shared searches,
cache versions, model integration and research catalog passed with one
IPython SQLite warning. Coverage includes isolated forced retries,
successful cache replacement, disabled controls, two-CPU fallback,
exact synthetic prediction and score comparisons, and one missing fold.

### Notebook 15 development only (2026-12-30)

The user authorized authoring the notebook separately from the 01–14
controller. The phase 7 validation status remains open. The new file is
`src/hydrosight/eda/notebooks/validation/15_retrospective_validation.ipynb`.
Use the candidate Docker kernel and set NB14_EXPORT_PATH to the reviewed
Notebook 14 JSON. Run All only reviews development evidence and defines
the future evaluation procedure. It clears the input approval setting.

Independent checks on the original candidate export (SHA-256
`4c55aaf30468c3c22fede50dc293110d86ed8b257b463d52a2ab6a3c33c193e6`)
passed the development validator. The leading configuration in that export
was CatBoost, 16 years without inventory, 23 inputs, mean development recall
43.975975%. Its estimator settings matched the proposed configuration.
This is neither a final choice across all studies nor a test result.

13 tests passed across test_notebook15_review, test_development_exchange,
test_feature_engineering_v4 and test_modeling_final_config. Notebook 15
was schema-checked and compiled only. No test data was opened. Its future
refit and evaluation remain unexecuted. Require independent input and
predictor review, resolution of the Notebook 13 evidence gaps, candidate
approval and explicit authorization before evaluation. No change to the
operational model, course controller or existing caches.

### Phase 7.1 environment and recovery checkpoint (2026-12-30)

- Notebook 15 is available separately at e656bb9 and in the refactored
  Drive folder, file 1VdDlIaBiD7E79jGYn6BtWcDaEvAYgq3y. Readback SHA-256
  ca69d345ea7f919054dd757ab71b007886fcc3de9ce2472193c6ed774d7b8e61
  matches Git. No notebook execution or test-period evaluation.
- Verified the b807c52 GPU Notebook 13 attempt 20261230T054048138050Z.
  SHA-256 over all 17 ordered cell files matched complete.json
  (bedf4ca4b34f07336bc30d2856d37497e3bbca94567a5f42b649f8043ee1e39c).
  The ALL run reported the eight RF/XGB results for E00/E13/E16/E21
  in the combined output, including the previously pending forests.
  This supersedes the incomplete-run status. It does not establish which
  disconnects occurred or scientific parity. Preserve this revision's cache.
- Candidate lock a17312de8f6bcf0b61fca3b584f5ea3006690e1412b349aa43a8e5413c22033a.
  Colab logged Python 3.13.18 and 259 verified distributions, matching
  the GPU profile count in the offline lock export. Isolated Linux CPU
  verification passed on 3.13.18 with uv 0.13.15 and 238 distributions.
  uv pip check passed. The optional GPU check on the CPU environment
  reported missing GPU packages as expected. No local CUDA execution.
- 46 tests passed across candidate_environment, colab_controller,
  shared_search, notebook_runtime and notebook15_review, with one IPython
  SQLite deprecation warning. No changes to the training or model.
- Phase 7.1 remains partial. Docker and the Mac PyCharm interpreter were
  unavailable here. The earlier Mac check of 239 distributions predates
  the current lock. Confirm the current container runtime and IDE interpreter
  before claiming parity. Next independent work is 7.2 DVC and data checks.

### Phase 7.2 independent data checks and menu update (2026-12-30)

The same six stage names, commands and dependency paths appear in dvc.yaml
and dvc.lock. Operational training remains separate from V4. These checks
do not verify every dependency's bytes. The offline cleaned replay retains
30,048 of 37,520 ruptures before 2000 and 39,601 of 60,706 pipe records
with a positive installation year before 2000. The modeling floor applies
to ruptures, including baseline and lag history. DVC, break history, water
breaks, feature, operational baseline/DVC and EDA preprocessing tests
passed (205 tests plus nine subtests).

Aligned the saved 87213fe development panel (SHA-256 a875147d24729f32f32561245a8db3877ea4ff63044fe06b2af6e7a2f85a92ed)
with the offline V4 reconstruction (5348fd25024e57fb2b3e7057f8f712d81767d4b551bd635339625a723a506a6a)
by unique cell_id and reference_date. All 228,956 keys from January 2016
through July 2023 and all 22 common non-key columns matched exactly,
including target and dtypes. The notebook diameter was constant per sector.
All 2,516 eligible sectors matched the rebuilt spatial diameter with no
missing keys and 174 zero values. This does not compare the two extra V4
blocks or certify the historical bytes. No matching historical files were
located in the available local copies or Drive search by filename and DVC
object names. The three locked references remain open. No R2 access.
Phase 7.1 is still partial. Next independent check is 7.3.

The user requested Notebook 15 in controller 00. Verified the Git controller
blob 48e5bd168155fb2ac35e70dc63272742637a2613 and backed up the existing
Drive controller (SHA-256 89fb7e3c9a288954aaa0462b061c817510f9c6623f8dfc75ba33784940b64f25)
before editing. Preserve the Drive CPU inspection cell and GPU/parallel
preferences. The worker checks the exact Notebook 15 digest and exposes
only sections 1–3. It uses the verified 87213fe export in private Drive
instead of silently substituting the newer b807c52 export. A check mark
means review completed only. No R2 credentials, fitting or evaluation
are needed for this entry. Existing cache folders remain revision-specific.
Both controllers passed schema and compilation checks. Controller,
environment and static Notebook 15 tests passed (20 tests, one IPython
warning). No live Colab execution, Notebook 13 or 15 execution, reserved
evaluation, model change or deployment.

### Notebook 15 scope correction (2026-12-30)

The user clarified that Notebook 15 is a development hyperparameter search
based on the Notebook 14 shortlist. This supersedes the retrospective
review/evaluation design in the previous checkpoints and the prospective
reference to Notebook 15 in the archived Notebook 14 narrative. No
retrospective evaluation is part of this notebook.

Replaced the retired candidate notebook with
`src/hydrosight/eda/notebooks/validation/15_hyperparameter_search.ipynb`.
The existing Drive file is replaced in place, not duplicated. Verified
the original Git blobs and preserved independent readback copies of the
Drive notebook (SHA-256 9d27de614cf067adec8f29cf50ef0d05abdebacdd0820a069b65d87007199431)
and controller (e463de9b83e950cb83968841e33607277cca76e70a627e4ab87ebea0619cdafd).
The previous versions are also preserved in Git history and Drive revisions.

Use the reviewed Notebook 14 export and its pinned data snapshot. Search
the documented inventory-free shortlist: CatBoost (16 years), logistic
regression (10 years) and EBM (16 years). The latter two retain their
different histories; the inventory-dependent LightGBM configuration is
not within this shortlist. Use native catalog grids for CatBoost and EBM
and a scaled logistic regression grid over C and class weights. Fifty
configurations per model, seed 42, three temporal folds and Recall@Top10%
with 252 sectors per month. CPU is the default to match the Notebook 14
settings. Reuse existing fold-cache search logic under Notebook 15's
separate cache group. The menu executes the search and supports the
existing force-retraining option. Compare with the reviewed original
development results and baseline without treating the comparison as
independent performance.

Verified the reviewed export and checked all three predictor sequences
against the existing offline V4 reconstruction: 23, 22 and 23 predictors.
The three validation positive counts match (921, 930, 965). Seventeen
targeted tests passed (controller, development-only notebook contract,
feature V4, development exchange and shared search); seven controller and
notebook tests passed again after the final setup adjustment. One existing
IPython warning. Both notebook and controller schema/compilation passed.
No full Notebook 15 execution or fitted result is claimed. No test-period
evaluation, promotion, R2 write, historical store or model changes.
Phase 7.1 and 7.2 remain partial under the previous checkpoints.

### Notebook 15 history loading correction (2026-12-30)

The user reported a Colab failure at build_v4 before any fitting. The
environment and pinned snapshot initialization succeeded. The cause was
using load_break_history with its V3 default HISTORY_START (2011-01-01)
for an experiment requiring sixteen years of history. Restored the exact
Notebook 14 read, explicit 2000-01-01 through development outcomes cutoff,
and validation sequence in Notebook 15. The default loader, V4 builder,
data, estimators, caches and controller remain unchanged.

Verified the existing Drive Notebook 15 backup (SHA-256
7aa220a585cbafbdd069e56d91c78904343637357a1f6bfc8189fee2b0aa7690).
Regression tests cover the 2000 start, exclusion of pre-2000 breaks and
post-development outcomes, and both older count blocks. Rebuilt the
real saved 228,956-row development panel with the available offline
history for 2000–2023. Both older count columns matched the existing
V4 reconstruction exactly by sector-month key. Validation fold positive
counts were 921, 930 and 965. Ten targeted tests passed (one IPython
deprecation warning). No actual Notebook 15 fitting, reserved evaluation
or publication. The next live Colab execution will confirm the fix on
the pinned Notebook 14 snapshot.

### Notebook 15 estimator compatibility and end-to-end regression (2026-12-30)

Reproduced the second CatBoost configuration failure on 3521292.
CatBoost drops Python None from constructor parameters, so sklearn clone
could not retrieve auto_class_weights. The Notebook 15 copy of the grid
uses CatBoost's explicit "None" value for unweighted fitting. This keeps
the same sampling order, seed and three weighting options. The shared
catalog is unchanged. Logistic regression now uses alpha = 1/C in the
same order for the locked sklearn 1.10 runtime. All sampled estimators
are cloned before fitting. The final table checks recomputed monthly
selection recall against the search score and explicitly displays the plot.

The Git and Drive originals matched blob 26864bdaf55765297457dec03f2bb0bfc23ca8e8
before editing. The 19 targeted tests passed with one IPython warning.
All 150 sampled settings passed cloning. A reduced automated fixture ran
two configurations per family across three folds, including both original
first CatBoost samples, rendered the summary and replayed without refitting.
No full search, hosted Colab run, reserved assessment or cache migration.
The new revision uses its own cache folder.

### Phase 7.1 operational closeout — 2026-12-30

**Status: validated and closed for the candidate environment.** The evidence
below supersedes the earlier partial environment checkpoints only. Phase 7
as a whole remains open. The verified remote branch head at the start of
this documentation-only closeout was
`74dcca30d38d4e2fb0b37d39ed2a7630010fe86a`.

Evidence supplied by the user in the Mac terminal log on 2026-12-30:

- The checkout fast-forwarded to 74dcca3 on
  `refactor/course-simplification`. The candidate Docker workspace built
  successfully (54.6 s) using Python 3.13.18 slim-bookworm, base image
  digest `sha256:e7eb637a371cde6969075753238611dfda78dc9eeea4b5790708ebf4f1a`.
  The local image built and the workspace container started. The locked
  build includes the installed dependency compatibility check.
- The container environment verifier resolved 261 packages and reported
  `Python 3.13.18; 238 locked distributions verified.` The targeted
  `test_candidate_environment.py` and `test_docker_dev_contract.py`
  execution reported 26 passed in 4.84 s. This is actual user-run Docker
  evidence, not an offline simulation or an execution by the documenting
  agent. The initial directory change failed because the user was already
  in the candidate checkout; the subsequent Git and Docker commands succeeded.

Additional operational validation explicitly confirmed by the user on
2026-12-30 (confirmation, not independently collected command output):
fresh Colab session, successful `pip check`, recovery after
disconnection/restart, and PyCharm using the Docker Compose workspace
service. Together with the prior recorded isolated CPU/GPU lock checks
and cache/resumption contracts, these satisfy the operational 7.1 gate.
No stronger claim of a fully offline fresh installation or independent
bytewise cache replay is made.

The previously recorded b807c52 Notebook 13 GPU ALL completion (eight
RF/XGB results and verified ordered cell digest) remains the evidence
for that completed notebook; do not rerun it. Notebook 15 remains a
development-only hyperparameter search with its own revision-specific
cache; the latest recorded correction is 74dcca3. No actual full search
result is yet claimed. Do not run Notebook 15 on the user's behalf.
The existing evidence and pending historical DVC artifact comparisons,
V1–V4 and scientific parity checks are unchanged.

Only this plan was updated from a branch-pinned remote file snapshot;
the previously passed tests were not rerun. No caches, notebooks, data,
models, historical MLflow, R2, original Drive, main, or backup branch
were changed. No reserved evaluation, merge, publication, promotion,
deployment, or phase 8. The next pending gate is 7.2: resume the existing
independent data checks without repeating them, and recover and compare
the three missing historical locked references by authorized means.

### Notebook 15 tuning scope — 2026-12-30

The user discontinued EBM tuning because of runtime cost. Notebook 14
retains its EBM results. Notebook 15 now compares inventory-free CatBoost
(16 years) and logistic regression (10 years) with the original grids,
50 configurations each, seed 42, three development folds and monthly
Recall@Top10%. Partial EBM fits are excluded from this comparison.
This decision does not establish the performance of a tuned EBM.
The controller isolates caches by revision. Earlier caches remain intact
and a new revision may require fresh fits. No search or reserved evaluation
was run for this edit.
Notebook 00 and 15 schema and syntax checks and the static Notebook 15
contract test passed. The full training regression was not run.

### Phase 7.2 — snapshot and source dependency audit (2026-12-30)

At 66231a1, compared the four pinned notebook locks with the candidate
lock. Notebook 14 (cc2b794) and the candidate identify the same spatial
and feature directories and the same three individual MD5 references.
V1 (342a67f), V2 (32ec38e) and V3 (46bf837) have different feature
directories and do not list these individual dependencies. Their directory
hashes alone cannot establish individual file equivalence.

| Reference | Expected MD5 | Local candidates (MD5) |
|---|---|---|
| sector_diameter.parquet | 7c39f48d527b771724c47b30475209b5 | 4e6eef18e2b0c1d836a9fd2ca87501f6 (4), fb8edd039bd3f2e1f4a01975c4cfd2f0 (1) |
| features.parquet | 5b4a45923e9255f0da076dd48f6fef4e | df760c5756fcb8beb97bc4e52ebe546b |
| validation_report.json | dce232309787713e20bb120b960d4dee | unavailable |

Checked Git blob identities in an isolated partial checkout and computed
MD5 for all 26 source dependency entries across six stages. Nineteen
matched. Feature engineering differs in feature_engineering.py. Separate
operational training differs in baselines.py, config.py, data_preparation.py,
evaluation.py, operational.py and training.py. These source differences
do not demonstrate output differences. The other four stages match on
source dependencies. No lock regeneration or pipeline run.

The Drive filename and DVC suffix search returned no references. The
course-v1 listing includes b807c52 and earlier runs. Retain the previously
verified notebook evidence. Historical schema and value comparison still
requires the three matching objects or a verified archive from cc2b794
or an equivalent snapshot. Phase 7.2 remains open. No R2 access, reserved
evaluation, notebook execution or cache migration.

### Phase 7.2 — restricted R2 access (2026-12-30)

Use `scripts/read_r2_references.py` for this recovery. The general R2
diagnostic lists the bucket and is outside the approved scope. The reader
uses the immutable Notebook 14 lock and remote configuration from cc2b794.
It permits only GET requests to the three individual DVC objects above,
checks sizes and MD5 in memory and creates only missing files in a private
`phase-7.2/<full snapshot SHA>/` folder. Existing files must match. No DVC
cache, directory pull, pipeline, training or evaluation is involved.

In the idle refactored Colab controller 00, run only the setup definitions
cell, then use a scratch cell without saving notebook changes. No Drive
mount or notebook selection is needed.

```python
import runpy
runpy.run_path(str(checkout()[1] / "scripts/read_r2_references.py"))["colab"](secret, GPU_DETECTION)
```

The controller passes only its read credentials to its isolated worker.
If no course worker exists, install six hash-checked wheels from uv.lock
in a temporary directory before reading secrets. Files stay under the
runtime-local hydrosight-candidate directory. Check for verified files
in the same session before retrying. Docker
can use `python scripts/read_r2_references.py` in the candidate workspace
with the two existing HYDROSIGHT read variables. Keep secrets out of Git,
notebook outputs and logs.

Seven offline tests passed in Python 3.12.16 with botocore 1.44.23
(`python -m pytest -q tests/test_read_r2_references.py`). They cover the
allowlist, SDK request restrictions, reuse, mismatches, denial and worker
isolation. The local command stopped before network access without the
read credentials. These checks do not establish live access or equivalence.
The user reported Notebook 15 finished. The private 66231a1 GPU run
20261230T164142324124Z contains a completion marker and six cell files.
No results were evaluated. Phase 7.2 remains open.

### Phase 7.2 — live R2 retrieval and cross-file check (2026-12-30)

The Colab scratch cell used Python 3.13.18, an isolated checkout at
4633bfd, the existing read-only Colab identity and six temporary,
hash-checked dependencies from uv.lock. The reader fetched all three
individual objects from R2. All byte counts and MD5s matched the pinned
Notebook 14 lock above. Re-reading the local files confirmed the hashes.

| Reference | Bytes | Rows × fields | SHA-256 |
|---|---:|---:|---|
| sector_diameter.parquet | 45,386 | 3,615 × 2 | b5a8aa4ef52accd46c87377e07eee530685843de84669ffddf9c361dfaa1a2aa |
| features.parquet | 457,338 | 306,952 × 25 | 8b30ed5358d9e66d1410138580dcfbb8df41295ba95665712bef35f0956e136c |
| validation_report.json | 1,450 | 3 top-level keys | d9e4cffac56a9427ae2fd3d470cfdb9a21649a084e705e850bd482edf1d36baf |

Both Parquets use large string cell IDs and double weighted diameters.
Reading only these columns, all 3,615 lookup IDs were unique. The 2,516
feature IDs matched the lookup with zero missing keys. Arrow exact equality
held for infra_diameter_weighted_mean across all 306,952 aligned rows.
The JSON parsed with keys features, geographic_context and target_observation.
No model fitting, target evaluation, listing, remote write or cache change.

The successful scratch procedure is now available through the Drive-free
Colab entry point above. Eight offline tests passed including fresh worker
preparation. The packaged wrapper was tested offline. The live read used
the original CLI with scratch setup. No broad Drive mount was granted.
Temporary files expire with the VM. R2 remains the source of record.

This resolves reference access. The internal diameter check does not prove
candidate equivalence. Keep 7.2 open for comparison against equivalent
reconstructions, six-stage and separate training checks, and historical
versus modeling cutoff verification. Do not repeat the access test as
a prerequisite or infer a missing artifact from an expired runtime.

### Phase 7.2 — real reconstruction and reference comparison (2026-12-30)

At e9f5e67, verified the six real source snapshots from the read-only
Drive DVC archive against the selected manifests and lock, plus the
Calgary boundary and 500 m grid. All six stage names, commands and
dependency sets matched between dvc.yaml and dvc.lock. Executed the five
data commands in dependency order in disposable trees under Linux CPython
3.13.18. This was direct CLI execution, without DVC publication or lock
updates. The sixth stage, operational_training, is a separate consumer
with push disabled. No data stage depends on it. No training directory
was created. No fitting, reserved evaluation or notebook run.

| Stage | Reconstructed directory MD5 with candidate pins | Locked directory match |
|---|---|---|
| preprocess | 880602fd7107def6cf75b48686cc8ab5.dir | No, pipes and schools differ |
| break_history | 0d0c8cec40a1fdf4423e17f6cebd44c7.dir | Yes |
| spatial_relationships | bef21644865ab37f3dabb7fd3f78c9c4.dir | No |
| feature_engineering | cdadff85065be4d410cd6d7cf621f3bb.dir | No |
| feature_engineering_v4 | 1855c5976f7af88d60a4b22c744ecbb2.dir | No |

The feature validation report matched the R2 bytes in all three builds
(MD5 dce232309787713e20bb120b960d4dee). Its 306,952 rows, 122 months,
2,516 sectors and provisional coverage are consistent with the reference.
The candidate sector diameter and feature file MD5s were
bc57224e48741c66b7ce1660b7655cca and f9cf591a8c04556ed55e3b893e23c430.
The R2 files have large string IDs and microsecond timestamps versus
string IDs and nanosecond timestamps in the candidate.

Compared the candidate dependency subset (pandas 2.2.3, NumPy 2.4.6)
with two disposable controls using the cc2b794 Docker constraints
(pandas 3.1.2, NumPy 2.5.5) and those constraints with pandas 3.1.0
as observed in R2 metadata. All used PyArrow 26.0.1. With identical
candidate code, all three reproduced exactly the same 3,615 diameters
and development V3 and V4 values after lossless key type alignment.
The 3.1.0 control produced ce93115e6ff0112ff8ca838746518b57 and
c5033ce0e35ff97be4b8c042b9f7999f respectively for diameter and V3.
Matching writer versions alone did not recover historical bytes.

Rechecked the private 87213fe GPU development.parquet SHA-256
a875147d24729f32f32561245a8db3877ea4ff63044fe06b2af6e7a2f85a92ed.
All 228,956 unique development keys and 25 columns matched the candidate
after timestamp unit alignment. Compared the same January 2016 to July
2023 window against the existing verified R2 scratch files. Sorted by
cell_id and reference_date, hashed each compact JSON [name, values]
with SHA-256 and then the ordered list of hex digests (Python default=str).
The exact panel digests differ (candidate 216dbc3c2f14fadcd139ae61f301286a60d7ff9bcf9454ca40aede70be7bc909,
R2 37043732181cf11aa93bd1abce7f168e67615e09a1a55b5e8d5f8e0aeded4ebb).
The 21 remaining columns, including keys, targets, direct and neighbor
lags, matched exactly after excluding the following four measurements.

For diagnosis only, rounding temp_mean_last_30d, temp_min_last_30d and
precip_mm_last_30d to 14 decimal places and infra_diameter_weighted_mean
to six produced the same panel digest on both sides
(81b82fe8f1352525a08281fbb8c648747c150ad8f78263042b65dac0a9fd0912).
All 3,615 diameter keys matched, with 1,273 zeros in both. The full
diameter vectors matched at six decimals, but differed at full precision.
No stored values, acceptance thresholds or model settings were changed.

History retained 30,048 pre-2000 breaks among 37,520 and preprocessing
retained 39,601 known pre-2000 installations among 60,706 pipes. Compared
full through-2023 history against the same history starting in 2000.
The V4 development table (228,956 by 26) and all 1,373,736 B01–B06
sector-month scores matched exactly. Retain the earlier EDA and lag tests.

Reference comparison is complete. Phase 7.2 remains open for disposition
of the four numerical differences and resulting parity risk. Do not infer
model equivalence from rounded inputs, especially given the historical
EBM discrepancies. Next investigate the original producing environment
or use an explicitly approved acceptance criterion. Do not rerun the
three completed builds or advance solely because an hourly slot arrived.

### Phase 7.2 — acceptance and closeout (2026-12-30)

The project owner accepted the small numerical differences documented in
bb9099c for the phase 7.2 data comparison. This resolves the outstanding
decision above. The three weather columns agreed at 14 decimal places
and weighted diameter at six. All other development columns, including
keys, targets and lag counts, agreed exactly after type alignment. The
validation report matched byte for byte. The six-stage review, training
isolation and historical cutoff checks are complete for this phase.

The observed precision applies to this comparison only. Retain the exact
hash differences and original values. No rounding was applied to the
pipeline, inputs or caches. No tests were repeated for this decision.
Keep the separate EBM, ranking and model outcome checks in 7.7 and the
integration checks in 7.8. Acceptance of the input differences does not
establish model equivalence or authorize publication.

Phase 7.2 is closed. Resume at 7.3 in the next cycle.

### Phase 7.3 — isolated tracking and registry validation (2026-12-30)

Validated at 983500a with Python 3.13.18, MLflow 3.19.0, SQLAlchemy
2.1.10, psycopg2-binary 2.9.13 and disposable PostgreSQL 16.2. Unix
socket creation was unavailable, so the test used SCRAM authentication
over loopback and a private temporary artifact store. Both services and
clients ran together in one isolated session. No Docker claim, historical
tracking access, reserved evaluation, fitting or search execution.

Used the actual course-v1 exports rather than the archived CSV replay.
Notebook 13 revision b807c52 supplied the eight saved NPZs. Their panel
matched the previously verified 87213fe development file (SHA-256
a875147d24729f32f32561245a8db3877ea4ff63044fe06b2af6e7a2f85a92ed).
The importer verified the search signature, 400 saved trials and three
validation folds. Notebook 14 revision 87213fe supplied notebook_results
from 20261230T024810951369Z. Its JSON SHA-256 was
4c55aaf30468c3c22fede50dc293110d86ed8b257b463d52a2ab6a3c33c193e6.
A deliberately incorrect digest was rejected before import.

| Development source | Created | Created on repeat | Reused | Artifacts checked |
|---|---:|---:|---:|---:|
| Notebook 13 | 8 | 0 | 8 | 16 |
| Notebook 14 | 64 | 0 | 64 | 64 |

All 72 run IDs remained stable. Verified 2,112 parameter values, 1,704
metrics and 692 expected tags against the source records. Downloaded and
compared 72 evidence JSON objects and checked all eight NPZ hashes.
PostgreSQL counts matched the tracking API.

A separate registry check used one real Notebook 14 development cache
artifact (logistic regression pipeline, SHA-256
57a9bf0c05b7be2bedc2d9fd7ccd758e179de95a7a96c73f704a430059cb0ae0).
Kept the Joblib bytes opaque, without deserialization or a serving claim.
The registry helper created one READY version, reused it on repeat and
rejected conflicting approval metadata. After restarting both services,
recovered the development IDs and version, verified the artifact digest
and recorded integrity review only. PostgreSQL showed 73 finished runs
including the registry check, one version and zero aliases. Stage remained
None, approval remained not_approved and production_approved stayed false.
The live approval state caused predict_approved to reject the request
before loading the artifact. No release approval, promotion or deployment.

Targeted pytest checks covered tracking, experiment import, final-model
import, development exchange and the approval guard (44 passes and three
subtests). The initially skipped XGBoost guard passed separately with
the pinned XGBoost 3.5.0. Verified service shutdown. This check covers
technical review and enforcement only. Any positive release decision
requires independent authorization. Phase 7.3 is closed. Resume at 7.4.

### 2026-12-30 — Notebook 16 implementation and phase 7.4 sequencing

Base e15d0ce. Checked the refactored Drive and backup inventories before
adding a standalone validation notebook. Left controller 00, notebooks
01–15, historical models and caches unchanged. Verified a single Drive
copy (1a8k-kXrrDSuJ6CR46SOcKCeczUBwymWg) byte for byte against
16_final_model_validation.ipynb, SHA-256
8b77f511569667b8783abc42e76ecbedf5beec970ffbbd1128f8cadae1953ea8.

Rechecked the six ordered Notebook 15 output cells from 66231a1,
20261230T164142324124Z (concatenated SHA-256
77bdfe3fb04fb76d962c65985eb176e0adf636fad70040d5f31de2529c79adca).
Fixed the winning CPU CatBoost at seed 42, 500 iterations, depth 5,
learning rate 0.01, L2 1, Bayesian temperature 0.5 and unweighted
classes. Mean development Recall@Top10% was 44.771%. Checked the
23 ordered predictors against the Notebook 14 export identified in 7.3.
Its strongest baseline was B05 (60-month linear decay, 39.908%).

Review mode requires no data. A separately authorized run requires
a clean candidate checkout, verified kernel, pinned local DVC inputs
and a persistent isolated workspace. See section 3 of the notebook.
Fit once on Jan 2016–Jul 2023 references, then freeze for 19 monthly
rankings from Jan 2024 through Jul 2025 (252 of 2,516 sectors).
Report pooled sector-month recall and precision by month, reference
year and overall. The 2025 reference year is partial. The current Notebook 13 rerun excluded this interval.
The final check measures temporal generalization of the frozen choice. No 2026 outcomes, tuning or release decision.

Python 3.13.18, pytest -q tests/test_notebook16.py: five passed.
Validated notebook structure and unarmed execution, CatBoost settings,
missing authorization, mismatched input, duplicate and interrupted run
guards, and synthetic V4 enrichment, time boundaries, tied scores,
counts, missing monthly recall and evidence export with a stub estimator.
No real fit or test evaluation. Generalization remains unmeasured.

Resume 7.4 with independent isolated operational checks. The existing
XGB E16 / RF E13 path is not evidence of operational CatBoost support.
Keep approval and performance checks open until evidenced. Defer the
drift assessment to the final technical check after 7.8 and before 7.9.
Preserve the reference population, versions and prediction timestamps
needed for that comparison. Proceed through independent checks one
phase per cycle without closing unmet dependencies. No merge, cleanup,
production change or promotion is authorized by this implementation.

### 2026-12-30 — Phase 7.4 independent checks (partial)

Base 70ca11f. Reviewed course-v1 inventories under b807c52 and earlier
revisions. Replayed only existing development scores from b807c52
XGB_E16.npz (SHA-256
5b12450313dac475cc8526d92228434faf22414a35777d1f8abf93b60647c690)
with 87213fe development.parquet (SHA-256
a875147d24729f32f32561245a8db3877ea4ff63044fe06b2af6e7a2f85a92ed).
Verified the protocol signature and fold row identities before replay.
No training, search, new inference, model comparison or test-period access.
Only in the automated test, the archive digest substitutes for a model
identifier. This cannot establish release provenance or approval.

Reconstructed and round-tripped three development rankings through
temporary Parquet files, preserving scores exactly by sector and month.
August 2020 through July 2023 covered 36 months, 90,576 sector-months,
and 9,072 selections. All 72 unknown or one-day-early coverage checks
remained pending. At each six-month boundary, recall matched independent
positive-set intersection with reordered outcomes. Fourteen months
requested human review and 22 did not. Coverage dates were supplied by
the test using the development calendar. These are historical replay
checks, not evidence of live monitoring or a CatBoost performance estimate.

Reproduced a coverage bug: empty text and the string NaT allowed a
measurement without confirmed coverage. Check missingness after parsing.
Python 3.13.18 with targeted locked dependencies, 11 passed:

```bash
HYDROSIGHT_DEVELOPMENT_REPLAY=/path/to/isolated/exports PYTHONPATH=src \
  python -m pytest -q tests/test_development_monitoring_replay.py
```

The optional replay skips without both inputs configured via the directory
variable (a configured incomplete directory fails). Synthetic checks cover
leap-day maturity, missing dates and 20%, 40%, 60% recall. Only below
40% requests review. No automatic retraining. Missing training inputs
prevented bundle creation and the legacy feature resolver rejected
CatBoost. The operational source already differed from the historical
DVC lock before this fix. No lock, cache or model was refreshed.

Keep 7.4 open. Real authorized training, independently approved scoring,
live input quality, an immutable release-linked reference and confirmed
six-month production outcomes are outstanding. The existing operational
path supports XGB E16 and RF E13, not the Notebook 16 native CatBoost
artifact. Keep Notebook 16 in review. Proceed with independent 7.5 checks
next. Assess drift after 7.8, before 7.9, with actual release evidence.

### 2026-12-30 — Phase 7.5 independent checks (partial)

Base 5c69290 on refactor/course-simplification. No matching push, PR or
manual Actions run was returned for this branch at that SHA. No dispatch.
The phase 7.1 Mac build remains separate evidence for the candidate workspace.

- Docker Compose v2.39.4 (release checksum verified) rendered development,
  offline test, DVC, candidate and isolated MLflow candidate configurations.
  Checked test network and mount isolation, dropped capabilities, absence of
  the Docker socket, test-only credential markers, distinct candidate volumes
  and rejection of missing database credentials. The approved development
  recipe still resolves to the reviewed digest in docker/approved-image.json.
- actionlint 1.7.12 passed all five workflows. ShellCheck 0.12.0 reported
  no Bash errors across eleven scripts. Parsed all seven jobs and syntax
  checked inline shell commands. Both PR workflows are read-only without
  repository secrets. Checkout persistence is disabled. Only manual main
  delivery jobs declare writes. R2 write bindings occur only on the
  changed-metadata upload step. Three local PR-context build attempts
  rejected image release, DVC publication and DVC preview before Docker.
- Reproduced an attempted pull after failed login with a test double.
  Bash suppressed errexit in the conditional helper. Explicitly abort on
  temporary directory or login failure. Four isolated Bash tests exercised
  failure, credential directory cleanup, retry and success without a registry.
- Reproduced a missing CatBoost failure under the lightweight dependency
  constraints. Keep frozen protocol checks unconditional and require the
  estimator in strict research CI. Include Notebook 16 runner and test
  changes in candidate PR paths. Python 3.13.18 targeted tests passed
  (five passes and one optional skip in the lightweight subset). Strict
  mode correctly failed without CatBoost and passed with locked research
  dependencies. No fitting, notebook execution or evaluation.

The local Docker entry point stopped at its missing engine prerequisite.
Compose rendering, simulated failures and permission declarations do not
verify container execution, hosted secret enforcement, authenticated
image consumption or recovery after an actual job failure. Keep 7.5
open for those checks and reviewed delivery evidence without publication.
No registry or R2 writes, approval, deployment or workflow dispatch.
Proceed to independent phase 7.6 work next. Retain 7.4 and deferred drift.

### 2026-12-30 — Phase 7.6 candidate startup (partial)

Base 87f9568. From the updated isolated checkout on macOS run
`bash scripts/start_hydrosight.sh`. Requires Git, Docker Desktop with
Compose v2 supporting environment-backed secrets and --wait, and curl.
The launcher starts Docker Desktop if needed, waits up to 180 seconds
for its local engine, validates both Compose projects and checks project
ownership before starting services. It preserves existing containers and
volumes, verifies the workspace revision and locked Python dependencies,
checks SQL authentication and probes HTTP readiness. It never pulls data,
trains, publishes or changes the historical stack.

Use an existing candidate-only credential from the unlocked macOS
Keychain (generic password service `hydrosight-mlflow-candidate`, account
`mlflow`) or a secure manager injecting `HYDROSIGHT_CANDIDATE_DB_PASSWORD`.
This is a lookup convention, not evidence that such an item exists.
No prompt, password generation, historical .env.mlflow fallback or printed
credential. The candidate override supplies the password through a Compose
secret to PostgreSQL and MLflow. The backend URI contains no password.
The base historical Compose file is unchanged.

Expected local URLs are http://127.0.0.1:8888/ (authenticated Jupyter)
and http://127.0.0.1:5051/ (candidate MLflow). PostgreSQL has no host
port. On failure inspect the reported stage and retry after correction.
Existing containers are never automatically recreated. For a stale
image, checkout or secret, preserve active sessions and candidate data
before separately reviewing any recreation. Do not reset volumes.
An interrupted launch may leave a Git-local hydrosight-start.lock
directory. Verify no launch is active before removing a stale lock.

- Bash syntax and ShellCheck passed. Eight automated tests passed with
  simulated Mac, Keychain, Docker and HTTP commands, including cold and
  warm launches, retries, missing credential, remote engine, foreign
  checkout, build, dependency and SQL failures. Test markers did not
  appear in captured output or argument traces.
- Real Compose 2.39.4 rendering rejected a missing credential and verified
  the merged candidate mounts, isolated volume names, loopback binding
  and absence of the supplied marker in rendered configuration.
- Independent Linux processes with Python 3.13.18: Jupyter Server 2.21.1
  /login returned 200. Exercised the candidate entrypoint with temporary
  paths, loopback addresses, one worker and a disposable database. MLflow
  3.19.0 /health returned 200 before and after a server restart. SELECT 1
  and the experiments table check passed both times. Used SCRAM over TCP
  with PostgreSQL 16.2 because the scratch filesystem refused Unix sockets.
  Stopped the isolated services. No historical data or credentials used.

Keep 7.6 open for a real Mac reboot, Keychain lookup, Docker Desktop,
PostgreSQL 17, runtime secret mounting and warm restart with the intended
candidate volumes. The Linux environment has no Docker engine or macOS
Keychain. Proceed with independent 7.7 checks next. Preserve earlier
open items and the deferred drift gate.

### 2026-12-30 — Phase 7.7 independent scientific comparison (partial)

Base c5aa055. Read-only comparison against Git history reachable from the
course branch, the candidate Drive folder, historical Drive backup and
course-v1. No notebook execution, model fitting, tuning, reserved data,
cache mutation or Drive writes. No recalculation of phase 7.2.

**Sources and completion.** All 14 current Git notebooks matched the
blobs at the corresponding producing commits (87213fe for 01–12,
b807c52 for 13–14). Verified the contiguous cell streams against all 14
complete.json SHA-256 values. Counts in notebook order were
12, 34, 40, 18, 19, 12, 12, 38, 17, 13, 47, 34, 17, 32 (345 total).
SHA-256 of the concatenated binary digests in that order was
2041de3b90f992726970d1215a9ab95cf4ef7c506e8efc5fa9f6653a17d4fba7.
Each first chunk identified its expected revision and the current
a17312de lock. Observed snapshots were 342a67f (01–10), 32ec38e
(11–12), 46bf837 (13), and cc2b794 (14).

Ten standalone candidate Drive notebooks matched Git byte for byte.
01 and 13 also matched by ordered cell type and stripped source. The
standalone 13 retains an old CalledProcessError. The completed ALL run
and eight NPZs are separate evidence. Two standalone code differences:

- 02 assigns NOTEBOOK_ID 1 instead of 2. Both currently select the same
  V1 snapshot. The controller supplies the correct notebook number.
- 03 checks weather.py under ROOT_DIR instead of candidate_root and
  retains an AssertionError. The controller used the corrected Git source
  and the saved temperature and temporal availability check passed.

Preserve those saved outputs separately from any future source sync.
Completion hashes establish integrity of saved runs, not historical parity.

**01–12.** Output checks included 37,555 source breaks, 60,706 exported
pipes, 3,980 weather days, five hospitals, 504 schools and 37,520 breaks
in the full grid study. 06 reported grid, history and summary checks
passing. 07 reported the 2026 inventory snapshot and 60,706 cleaned pipes.
The truncated historical 07 output still limits comparison. 08 reported
zero mismatches on four lags and the target over 228,956 development rows.
Retrospective inventory variables cannot establish point-in-time inventory
availability. The selected V4 no-inventory configuration excludes them.

Compared saved tables at displayed precision with cdc000b and the
pre-refactor Drive backup. 09 initial RF moved from 21.65 to 22.81%,
selected RF stayed at 25.43%. 10 retained the Drive ranking (Git had no
saved table). 11 changed three of eleven recalls versus Drive (XGB
intermediate, RF selected and RF balanced), seven versus Git. 12 changed
16 of 21 RF and 20 of 21 XGB means versus both historical sources.
All four common baselines agreed. Only historical Drive 12 included
the two extra E21 rows. Current 12 reported CUDA versus historical CPU.
The comparison does not isolate a causal effect of device or library.

**Temporal checks.** Python 3.13.18 with locked scientific dependencies.
Used the 228,956-row development panel (a875147d...a92ed). V1, V2 and V3
projections (16, 19 and 21 predictors) validated against their schemas.
Three 12-month validation folds started in August 2020, 2021 and 2022.
Last training reference plus six months equalled first validation
reference in each case. For every fully observable window, sums of
consecutive one-month counts agreed with 3/6/12/24/36/60-month counts
(1,034,076 comparisons). All 213,860 checkable binary targets matched a
positive six-month count at reference plus six months. No mismatch was
found within those bounds. This does not cover the last six references
or independently reconstruct all raw predictors. Reviewed the strictly
earlier event filter in 12 and V4 shifts of 61 and 121 months in 14
after the January 2000 cutoff. All four H192 exports have 23 predictors
without inventory. Full raw-history V4 block parity remains unproven.

**13.** Verified row and protocol signatures, seed 42 parameter sampling
order, all 400 saved trial means, population deviations, ranks and
winners. Independently sorted by descending probability and ascending
sector ID for every month. Compared the full ordering and top 252 with
the project evaluator. All 288 rankings of 2,516 sectors matched
(724,608 scores and 72,576 selected sector-months). Independently
counted hits over positives by fold and matched each stored winner.

| Candidate | Mean recall % | Months tied across rank 252/253 |
|---|---:|---:|
| RF E00 | 39.857084 | 29 |
| RF E13 | 40.503961 | 15 |
| RF E16 | 40.343187 | 14 |
| RF E21 | 41.332786 | 0 |
| XGB E00 | 39.927819 | 32 |
| XGB E13 | 40.467667 | 11 |
| XGB E16 | 42.080613 | 15 |
| XGB E21 | 41.651116 | 7 |

For each candidate, hash UTF-8 lines of YYYY-MM and the ordered selected
IDs, comma-separated with LF, in month order. SHA-256 of concatenated
hex digests in sorted candidate order:
cb3f69d8d0516549ef7854b942bee5f60eabbedd44abd5598afc8ea6acc98bf1.
The five overlapping jobs from 87213fe preserve labels, trial tables
and full rankings. XGB scores matched exactly. RF E00 maximum absolute
score difference was 3.33e-16 with no rank change. No rounding applied.

Against the **older Drive backup**, six of eight means match at three
decimals. RF E00 changed from 39.821 to 39.857% with the same parameters.
RF E16 changed from 40.364 to 40.343%. Its previous winner (balanced,
split 20, leaf 20, max features 8) is now third at 40.186016%, behind
balanced_subsample, split 2, leaf 50, max features 0.5. Both use 200
trees and depth 5. The backup reported arm64 for RF E16 versus x86_64
now. These historical differences cannot be dismissed as serialization
noise or explained by architecture alone.

**14.** b807c52 JSON SHA-256
7640fc6c74c79a9973b01762313d1dda64b3cd347268d574294d99b73d183723
matches 87213fe after excluding only code_revision. Compared 64 unique
rows with Git CSV blob 88241f6 across three folds, means and five
subgroups (exact hit and selection counts, 0.000001 pp tolerance on
reported percentages). 57 agree, including all eight EBM rows with
seed 42 and all six baselines. The earlier five EBM differences concern
a separate local reconstruction. They did not recur in these exports.
All seven RF rows differ. Largest absolute mean change was RF BOTH
(41.526106 to 42.318229%). RF E13 in 14 matches the current 13 result.
XGB E16 uses the same ordered features and winning search parameters,
but 14 reports CPU 41.227847% versus CUDA 42.080613% in 13. The CPU
value matches the archive. Do not interchange the two references.

Keep 7.7 open for unresolved historical ranking and configuration
differences, standalone source alignment and remaining feature provenance.
Historical aggregates alone do not prove sector membership parity.
No change to the frozen choice or protocol. Proceed to independent 7.8
checks next. Keep earlier gates and deferred drift before 7.9.

### 2026-12-30 — Phase 7.8 targeted regression and local integration (partial)

Base bbed516. The 7.7 result and source comparisons stand. Used only
the b807c52 Notebook 14 development export from course-v1, SHA-256
7640fc6c74c79a9973b01762313d1dda64b3cd347268d574294d99b73d183723.
No model execution, training, tuning, reserved outcomes or remote DVC
access. The following checks extend the earlier import tests.

**Regression found and corrected.** The importer classified all 16
diameter-only configurations as having no inventory because their
feature labels omit the word inventory. Corrected the MLflow inventory
tag for new imports and reject a stale or missing tag on reuse without
editing the existing run. The source evidence, import keys, metrics,
feature sets and model selection remain unchanged. The historical
store was never opened. The inventory split for the 64 reviewed
records is 37 retrospective and 27 without inventory (including six
baselines). Two targeted archive and conflict tests passed:

```bash
PYTHONPATH=src python -m pytest -q tests/test_development_exchange.py \
  -k 'inventory_provenance or reuse_requires'
```

**Real local recovery and integration.** Python 3.13.18, DVC 3.68.0,
MLflow 3.19.0 and psycopg2-binary 2.9.13. In a fresh local-only DVC
repository, tracked the 134,486-byte export (DVC MD5
5296e163da3169ba93b30adbdf5156e9). Moved the workspace copy aside,
restored it with DVC checkout and verified byte equality and SHA-256.
Imported the restored file through the project importer over loopback
HTTP into a disposable MLflow server backed by PostgreSQL 16.2 with
SCRAM. Compared all 64 JSON artifacts, metrics, candidate names,
feature sets and revisions. Independently checked the inventory tags
against the actual presence of infra_diameter_weighted_mean in the
saved columns. After another local recovery, all 64 run IDs were
reused and no runs created. A deliberately stale diameter tag in the
disposable store stopped the next import and remained untouched by it.
PostgreSQL held 64 runs, 1,664 metrics, 2,016 parameters and zero
registered models or versions. Both services were stopped.

**Project boundary.** Local DVC status on a separate metadata-only
archive of the branch showed seven tracked source differences from
the historical lock: feature_engineering.py, operational.py, config.py,
data_preparation.py, baselines.py, evaluation.py and training.py. The
empty cache explains absent data in this archive and says nothing
about remote availability. Both pipeline YAML and lock hashes remained
unchanged. Do not refresh the historical lock from this audit.

The Docker executable and engine socket are absent here. This local
evidence exchange does not validate the full project pipeline inside
Docker. Keep 7.8 open for the authorized container integration and
remaining regression evidence. Next review the deferred drift
prerequisites independently, preserving the unresolved 7.4–7.8 gates.
No release-linked reference or production approval was created.
Do not start 7.9 or presentation closeout while technical gates remain.

### 2026-12-30 — Deferred drift control after 7.8 (partial)

At 44c3d15, the course-v1 development panel (87213fe) and archived
XGB E16 scores (b807c52) matched both SHA-256 pins in
tests/test_development_monitoring_replay.py before and after replay.
No fitting, new predictions, outcome evaluation or threshold selection
took place. The three validation folds use separate fitted estimators,
so the comparison excludes both fold boundaries.

With HYDROSIGHT_DEVELOPMENT_REPLAY pointing to the isolated exports,
test_within_fold_score_distance checked 2,516 sectors per month and
11 consecutive month pairs per fold. All 33 Wasserstein distances
agreed with the mean absolute difference of independently sorted
probabilities within 1e-12 absolute tolerance. Minimum, median and
maximum were 0.00009749534, 0.00051916777 and 0.00303734112 in
probability units. The initial calendar assertion compared index
representations. Comparing exact timestamp lists resolved it without
changing data. The distance ignores sector reassignment.

Six new cases passed across targeted runs, including that replay.
Four invalid inputs (boolean limit or boolean, string or complex
reference scores) now fail before artifact access. A numeric control
reached the digest check and rejected an invalid stub before loading.
The distance formula and inclusive review boundary remain unchanged.

The checked evidence did not identify a reviewed release, its pinned
sector reference, a reviewed limit and an approved monthly scoring
batch together. Preserve those inputs and the resulting report for
the operational check when available. These historical distances
establish neither CatBoost drift nor model performance. Keep 7.4–7.8
open and defer 7.9 and presentation closeout. Notebook 16 remains
under review.

### 2026-12-30 — Phase 7.4 follow-up on saved forecast quality (partial)

At f9e3d62, a synthetic January batch with all 2,516 ranks set to
one and correct selection flags produced a measured recall and a
retraining review when coverage was confirmed through June 30.
The existing membership check could not detect corrupted positions
within the same selection. No evidence of corruption in actual saved
forecasts was established.

Before looking at coverage or joining outcomes, review_performance
now checks the monthly keys and reconstructs every rank and flag from
the saved probabilities using the existing cutoff and sector tie order.
It compares by row position independently of the persisted DataFrame
index. The recall formula, 40% threshold and six-month horizon remain
unchanged. This checks internal consistency only. It cannot authenticate
the original scores or establish release approval.

Python 3.13.18 with targeted locked dependencies, ten new cases passed
across targeted runs in tests/test_saved_forecast_integrity.py.
Before the fix eight negative cases failed and the valid control passed.
Afterward the eight invalid batches were rejected before coverage,
the reversed batch with duplicate index labels preserved 50% recall,
and the additional mature all-first-place case was rejected.
All inputs were synthetic. No training, real scoring, reserved
evaluation, cache changes or publication. The real evidence requirements
recorded under 7.4 remain open.

### 2026-12-30 — Phase 7.5 follow-up on Docker test recovery (partial)

At 53a5b8c, the branch had no matching push, pull request or manual
Actions run at that revision. The EXIT trap in run_docker_tests.sh
discarded Compose teardown errors. A successful test command followed
by teardown exit 19 returned success. When both commands failed the
runner kept the test failure but gave no cleanup warning.

The runner now reports the generated project name and cleanup status
without forwarding raw Compose diagnostics. It returns the cleanup
failure after successful validation and preserves the original failure
if both fail. It still removes only the disposable test checkout and
requests teardown for the generated Compose project.

Bash syntax passed. Python 3.13.18 and pytest 9.2.0 ran four new cases
in tests/test_docker_runner_cleanup.py. Two failed before the fix.
All four passed after it, including successful retries after both
teardown failure scenarios. Real local Git clones and Bash traps
were exercised with a Docker test double and stub image selection.
No credential, registry, R2 or workflow dispatch was used. This proves
exit handling and local file cleanup only. Actual Docker resource
removal and hosted recovery remain unverified. Keep 7.5 open.

### 2026-12-30 — Phase 7.5 Mac evidence and disposable recovery check (partial)

The user supplied a Mac terminal log at 1f4a4bd after a fast-forward
from 74dcca3. Compose completed the cached candidate build in 1.7 s.
The existing workspace was up for 11 hours on 127.0.0.1:8888.
Inside it, test_docker_runner_cleanup.py and test_docker_registry_contract.py
passed all 11 cases in 4.02 s. This confirms execution in a real container.
The tests still substitute Docker calls for cleanup and registry failures.

The earlier and current build logs show different manifest lists
(b0b9f8a6 and 711ebf88) but matching platform manifest 8d249af4
and config 7b3d35d2. The build inputs and candidate Compose file were
unchanged between the revisions. No workspace recreation was observed.
No matching branch Actions run was returned at 1f4a4bd for push,
pull_request or workflow_dispatch. No workflow was dispatched.

Run bash scripts/check_candidate_recovery.sh on the Mac with the existing
candidate workspace running. A separate Compose project uses the local
candidate image without pulls, builds, network, mounts or credentials.
Confirm deliberate exit 23 followed by exit 0, cleanup after each and
unchanged workspace container ID and start time. No model or data needed.
Bash syntax and YAML isolation checks passed. A local Docker substitute
exercised success, an unexpected exit and a residual container. Without
Docker the script stopped before creating resources. Real recovery and
the earlier hosted and approved delivery checks remain pending.

### 2026-12-30 — Phase 7.5 Mac Compose recovery verified

The user supplied the terminal output for check_candidate_recovery.sh
after fast-forwarding to c24c9f3. Docker Compose v5.8.1 started a probe
in hydrosight-recovery-10900-16878-9940. Docker wait and container
inspection agreed on the deliberate exit 23, then on exit 0 after
recreation. Both teardown checks found zero remaining project containers.
The running workspace retained its ID and start time. The workspace
image b0b9f8a6 and local candidate tag 711ebf88 match the prior log.
This completes the local recovery check. The probe did not test Jupyter
HTTP readiness or recovery from a Docker daemon outage.

At c24c9f3 the GitHub query returned no matching push, pull request or
manual run on this branch. Hosted job recovery, permission and secret
enforcement, authenticated image consumption and reviewed delivery
remain open. No workflow was triggered. Continue with the independent
Mac startup check in 7.6 without repeating the local recovery test.

### 2026-12-30 — Phase 7.6 first successful Mac launch (partial)

User-provided Mac logs showed no matching candidate volumes, Keychain
item or injected candidate credential in the initial checks. The user
then confirmed candidate Keychain creation and readback. The last
reported checkout was c24c9f3. Only this plan changed through faa483e.
The startup output did not print a revision or a database version.

The user ran bash scripts/start_hydrosight.sh with Docker already
available. It resolved 261 packages in 33 ms, verified Python 3.13.18
and 238 locked distributions and reached Candidate ready. At this
revision that success requires the workspace revision check, the
mounted secret comparison inside MLflow, PostgreSQL authentication
and SELECT 1, plus HTTP 200 from Jupyter /login on 8888 and MLflow
/health on 5051. These checks are inferred from the successful script
path. No credential values were collected.

Pending Mac evidence: start from a reboot without manually launching
Docker Desktop, verify the running PostgreSQL major version and named
volume mounts, then repeat the launcher with services running to check
warm startup. Preserve the candidate volumes and existing Keychain item.

### 2026-12-30 — Phase 7.6 Mac warm startup and storage verified

The user supplied two further successful launcher outputs following
the initial launch. Both reached Candidate ready. The last resolved
261 packages in 32 ms and verified 238 locked distributions on Python
3.13.18. Docker reported one candidate workspace and healthy candidate
PostgreSQL and MLflow containers. The candidate postgres binary reported
17.11. Docker inspection confirmed hydrosight-candidate-postgres and
hydrosight-candidate-mlflow-artifacts on the respective services.
The historical pair appeared separately in read-only status output.

This completes the warm startup, version and volume checks. The workspace
reported 11 hours of uptime and the historical pair three days. No host
boot time or launcher message indicating a Docker Desktop start appeared.
Keep 7.6 pending for a post-reboot launch without manual Docker startup.
Record whether Docker was already running at login or the launcher started
it. No need to recreate credentials, repeat warm checks or reset volumes.

### 2026-12-30 — Phase 7.6 accepted with reboot waived

The user explicitly accepted the existing Mac startup evidence and
waived the reboot check. Close 7.6 by acceptance. Post-reboot startup
and automatic launch of Docker Desktop on this Mac remain unobserved.

### 2026-12-30 — Phase 7.7 RF historical discrepancy analysis (partial)

At 180c5bc, compared the Notebook 14 CSV from fc4c2fa (blob 88241f6)
with the pinned b807c52 course-v1 export, also previously matched to
87213fe apart from revision. Run the following on a local read-only copy.

```bash
python scripts/audit_nb14_rf.py /path/to/nb14_mlflow_evidence.json
```

All seven rows share the same exported RF settings including seed 42.
Both notebook sources call the frozen RF reference with one worker.
H21 and E13 have identical ordered predictors, parameters and metrics
in the export. Count them once when interpreting independent evidence.
Each archived percentage admits exactly one integer hit count at its
published precision with 921, 930 and 965 positives. Fold hit sums
agree with disjoint cohort totals for both sources. No inputs changed.

| RF panel | Change in hits by fold, Drive minus Git | Net | Conditional minimum replaced slots |
|---|---|---:|---:|
| H21 | -5, +7, +4 | +6 | 37 |
| E13 | -5, +7, +4 | +6 | 37 |
| C22 | -6, +2, +5 | +1 | 95 |
| PIPE | -10, -1, +1 | -10 | 127 |
| H120 | -2, -2, +8 | +4 | 50 |
| LONG | -2, -7, -5 | -14 | 37 |
| BOTH | -3, +2, +24 | +23 | 245 |

For BOTH, recurrent hits rose from 865 to 903 while sparse hits fell
from 303 to 288. The net gain masks this tradeoff. Under identical
sector-month labels and cohort membership, at least 245 of 9,072
selected slots changed. The bound takes the larger of absolute fold
hit changes summed across folds and total positive changes in six
disjoint counts (zero, one, recurrent crossed with hit or miss).
No assumption of equal sector membership can be verified from these
aggregates alone. These differences exceed display precision. Their
cause remains unresolved. Exact attribution needs historical keyed
scores, cohort inputs and runtime provenance for the same folds.

Three negative checks rejected an unexpected export digest, an impossible
fold percentage and a broken slot budget. No fitting, notebook execution,
reserved evaluation or cache updates. Keep 7.7 open for historical
attribution, standalone sources and remaining feature provenance.
The frozen Notebook 15 decision is unchanged.

### 2026-12-30 — Phase 7.7 standalone source alignment verified

At 1a4247a the Git sources for 02 and 03 still match 87213fe.
Verified the pre-refactor Git blobs 4859fa7 and 271e2c2 and read
both independent Drive backup notebooks. Each historical file had
43 cells versus 49 in its standalone candidate. Before replacing
either candidate, preserved both exact pre-sync byte streams as JSON
in one archive in the refactored folder, Drive ID
`1-OK0pbA6rk533ut4InJAOmn_TB1ulGYT`. Downloaded and verified SHA-256
`cbd1d0eff838033ec8c1fb2f14fcffd31e9905e3f5a2cb7082d581db501a5da1`.
It retains 44 and 67 outputs respectively, including the stale weather
AssertionError. Rechecked each source against its snapshot before writing.

Updated the two existing refactored Drive IDs in place using the clean
Git notebooks. After stripping outer whitespace, the only source changes
were NOTEBOOK_ID 1 to 2 in the pipes notebook and ROOT_DIR to candidate_root
for the weather.py check. Downloaded both files again and verified:

| Notebook | Drive ID | SHA-256 matching Git |
|---|---|---|
| 02 | 1IHVt6BAaTFdarGbFR1udRtGvzYdPKH5n | 2cdabb2fdf75c2b7e31d7e06d4e49dd9ad9e125aeb4c5621334aa83d52d61300 |
| 03 | 1yXvKhSxG1j_7Gz6EYvo0dW_lcy1FbWPb | 6896b1b76225e9a14a1ffc25bd448136430c5cf959635853f250c416f3b71f65 |

All 98 ordered cell types and normalized sources matched after accounting
for those two corrections. All 74 code cells compiled without execution.
The folder contains one copy of each notebook. No old outputs are attached
to corrected code. Original Drive, course-v1 and training caches were
untouched. This resolves the two source differences. Historical RF
attribution and full V4 feature provenance remain open under 7.7.

### 2026-12-30 — Phase 7.7 comparison complete with documented differences

Base 4919b87. This completes the requested comparison and investigation
of 01–14, including the earlier source, V1–V3, seed, fold, EBM and ranking
checks and standalone 02/03 correction. Exact historical result parity
was **not** achieved. Keep the historical and candidate reports separate.
No waiver of scientific differences, release approval or 7.9 clearance
is implied. The previous limits on truncated 07 output still apply.

#### Development feature provenance

Used read-only Drive copies of the locked inputs. No R2 requests.
Python 3.13.18, pandas 2.2.3, NumPy 2.4.6, PyArrow 26.0.1, SciPy 1.18.1,
scikit-learn 1.10.0 and joblib 1.6.0. To reproduce on local copies,
place features_canonical.parquet, history.csv (breaks_by_sector_month.csv),
grid.geojson, pipes.jsonl, recent.csv (the 2010–2026 weather snapshot)
and nb14.json (b807c52 development evidence) together. The script checks
all six digests. Only development forecast rows are read from Parquet.

```bash
PYTHONPATH=src python scripts/audit_development_provenance.py "$INPUTS"
PYTHONPATH=src python scripts/audit_nb13_history.py "$HISTORICAL_13" "$COURSE_13"
```

- Direct interval sums across the grid verified all seven recent lags,
  both older blocks, both neighbor counts and all six-month targets on
  228,956 rows. Spatial neighbors came from an independent 500 m
  Chebyshev distance query. Only Jan 2000–Dec 2023 counts were used.
  This covers the last six origins that the panel-only check could not.
- For each of 91 forecast dates, removed all weather records from that
  date onward before interpolation. All 12 weather values per date
  matched the reconstruction using the complete development history
  exactly. An initial direct comparison without the pipeline JSON
  interchange exposed float differences. With the actual interchange,
  comparison to stored values found one month each for minimum temperature,
  precipitation and mean temperature with maximum errors 2.22e-16,
  1.78e-15 and 4.44e-16 respectively. The audit bounds these observed
  differences only. No data or scores were rounded.
- Rebuilt the separate retrospective pipe study from 60,706 pipes,
  including pre-2000 installations. The 54,335 pre-2016 pipes and 174
  unmapped sectors reproduce the study context. The two V4 blocks
  match the Notebook 14 rolling calculation exactly. The reconstructed
  full study panel reproduces the exported dataset fingerprint
  67a7616909dfa934e1441afeaf2bc05a73fe44e3c80b7fbb9b16ce87b3de34a0.
  No inventory columns enter the selected 23-predictor V4 panel.
- Independently reconstructed the existing Notebook 14 cache keys
  using only declared settings, training rows, labels and versions.
  All 21 RF and 24 CatBoost panel/fold lookups matched the 171-name
  b807c52 inventory. H21 and E13 share RF keys. No joblib file was
  deserialized. These are provenance checks, not additional fits.

#### Historical versus course Notebook 13 ranking

Read the original nb13_parallel folder and b807c52 export, each with
development.parquet and eight NPZs. The latter also supplies the six
reviewed fold_predictions files for RF E16. Original and candidate
Parquet SHA-256 prefixes fb6ebea3 and a875147d differ, explaining the
different protocol digests b5e19af7 and 6c980f25. Decoded frames including
row order and dtypes are identical. All signatures, ordered samples
(8 × 50) and validation key/label hashes matched their contracts.
The 16 recomputed winner recalls agreed with their respective saved
values within 1e-12. Count each replacement once, by sector and month.

| Job | Changed rank positions | Months with changed top 252 | Replacements | Hit change by fold |
|---|---:|---:|---:|---|
| RF E00 | 2337 | 2 | 5 | +1, 0, 0 |
| RF E13 | 0 | 0 | 0 | 0, 0, 0 |
| RF E16 | 81680 | 36 | 493 | +6, +3, -10 |
| RF E21 | 5660 | 6 | 7 | 0, 0, 0 |
| XGB E13 | 3 | 0 | 0 | 0, 0, 0 |
| XGB E00, E16, E21 | 0 each | 0 each | 0 each | 0, 0, 0 each |

72,071 of 72,576 selected sector-months across jobs were retained.
The operationally relevant counterexample is RF E21: equal recall
does not imply identical selection. XGB 3.4.1 and 3.5.0 kept all
top sets despite probability changes. Seven of eight winners retained
their settings. RF E16 alone changed from the historical first choice
to its runner-up. The historical winner ranked third in the new run.

Using the 46bf837 development input with its original index and the
saved diameter, the two existing RF E16 parameter records matched six
checkpoint names with two workers per fold. The new winner scores
agree exactly with the NPZ, and the former winner's current
scores reproduce all three stored trial recalls. No trial was run.

| RF E16 captured positives | Fold 1 | Fold 2 | Fold 3 | Total |
|---|---:|---:|---:|---:|
| Historical winner in original run | 354 | 362 | 422 | 1138 |
| Same settings in course run | 354 | 358 | 421 | 1133 |
| Course winner in course run | 360 | 365 | 412 | 1137 |

The same settings changed 26 selections and lost five hits. The change
of winner then replaced 485 selections and recovered four hits. The
sets overlap, so the direct difference is 493 replacements and one
fewer hit. These totals explain the direction of change without
replacing the equal-fold recall metric. Both runs used scikit-learn
1.10.0, with arm64 versus x86_64 and different execution paths.
Architecture alone cannot be isolated. RF E00 used 1.6.1 versus 1.10.0.

#### Interpretation and handoff

For Notebook 14 the earlier 1.8.0 replay matched all seven archived
RF summaries. The current 1.10.0 cache keys bind the same declared
balanced RF settings to the reconstructed inputs. Inspection of the
installed sklearn.ensemble._forest implementations identified a material
difference. In 1.8.0 uniform bootstrap counts multiply class weights.
In 1.10.0 expanded balanced weights affect the bootstrap draw itself.
The same seed therefore does not guarantee the same sampled rows.
This is a concrete mechanism consistent with the seven differences,
not proof of the original CSV's runtime or sole cause. It does not
explain the same-version E16 comparison. The earlier Notebook 14
conditional bounds remain bounds. Monthly identities cannot be
recovered from that CSV alone. The eight matching EBM summaries stand.

Both audit scripts ran on the real exports. Negative checks rejected
missing E16 checkpoints and a mismatched feature digest. No fitting,
tuning, rescoring with estimators, reserved evaluation or cache edits.
Preserve the selected CatBoost and all historical evidence. Carry the
numerical and membership differences into 7.8 regression review.
Do not treat this comparison as approval of operational equivalence.

### 2026-12-30 — Phase 7.8 locked regression passed; Docker integration handoff

Base a4262e1a21dad3bdd41025ba721e7903da99963d. Confirmed the
remote candidate HEAD and used a new local clone with its origin
removed, empty HOME, no local DVC configuration or cache, and a
separate Python 3.13.18 environment. Installed the exact uv.lock
with uv 0.13.15 (261 resolved, 238 installed). The offline-only
installation attempt lacked pyasn1-modules in the package cache;
the subsequent locked installation succeeded. No application or
scientific dependencies changed.

The strict environment verifier and uv pip check passed. The
candidate workflow's regression selection passed **557 tests and
72 subtests, with 2 skips, 2 warnings, and no failures** in 147.26 s.
The two skipped tests are the optional development monitoring and
within-fold drift replays, whose prior evidence is preserved. The
reserved-evaluation module tests/test_final_validation.py was
explicitly excluded. Notebook review and estimator tests used
isolated fixtures, not actual training, additional hyperparameter
searches or reserved outcomes. The warnings concern IPython's
SQLite adapter and pandas fillna downcasting in the Notebook 09
fixture. No defect requiring a scientific code change was found.
The tested clone remained clean.

The real local DVC/MLflow/PostgreSQL evidence from 44c3d15 stands.
The RF ranking differences and historical non-equivalence documented
in 7.7 remain unchanged; a passing test suite does not establish
historical equivalence, operational approval or release eligibility.

Added a dedicated Mac integration runner for the remaining Docker
check. It uses the existing local candidate AMD64 image and local
PostgreSQL 17 image by immutable IDs, a read-only committed checkout,
a new internal network and disposable database/artifact storage.
It runs the candidate regression with networking disabled, then
tracks and recovers the pinned course-v1 JSON in a new local DVC
repository, imports into a new loopback MLflow server with PostgreSQL,
checks all 64 runs, 1,664 metrics, 2,016 parameters, tags and JSON
artifacts, and repeats the recovery/import to verify stable run IDs
and no registered models or versions. No existing credentials,
ports, services, caches, DVC remotes or persistent volumes are
used. A fresh temporary database password is generated automatically.
Only the disposable containers and network are removed. The pinned
export remains read-only and is verified again at the end.

Shell syntax, Python syntax, the actual pinned export's schema,
digest, counts and independent inventory classification passed.
Negative checks rejected an incorrect evidence digest and a missing
disposable database context. The Docker executable and daemon socket
are absent in this execution environment, so the new runner's live
container path is **not yet verified**. Do not close 7.8 from its
preflight checks or the local regression alone.

On the Mac, download the existing b807c52 course-v1 JSON (Drive file
ID 1VwOoyK-rP3-1E72QhG2KNfLjJM3jvERm) outside the checkout as
~/Downloads/nb14_mlflow_evidence.json. From the candidate checkout:

```bash
git pull --ff-only origin refactor/course-simplification
bash scripts/check_candidate_integration.sh "$HOME/Downloads/nb14_mlflow_evidence.json"
```

The file must match the SHA-256 pinned in the 44c3d15 checkpoint.
Return the complete terminal output including revision, test counts,
PostgreSQL version and recovery/import PASS lines. A digest failure
must stop the check, not lead to a new notebook execution. Do not
use the real-data Docker runner, which accesses the historical DVC
remote beyond the narrow authorization. No reboot is needed.

7.8 remains open for the actual Docker integration. Full real-data
container pipeline replay is not authorized by this check; the 7.2
accepted comparison and historical DVC lock are preserved. 7.4,
7.5 and the operational drift gate retain their previous outstanding
requirements. No changes to main, backup, original Drive, R2,
historical MLflow, models, notebooks, data, protocol, caches or
production. No merge, deployment, promotion, publication, 7.9 or
phase 8.

### 2026-12-30 — Phase 7.8 Mac regression passed and DVC site cache corrected

The user supplied Mac Docker output for a9b43360e18866e0ba594e8ce9ff0a3131407524.
The executable test fixtures now worked. Python 3.13.18 verified 238 locked
distributions. In 102.11 s, 557 tests and 72 subtests passed, with two skips
and two warnings. PostgreSQL reported 17.11. The integration client stopped
at dvc init with errno 30 on /var/tmp/dvc before MLflow import.

- Workspace image sha256:b8dabe7639a9392d7d0ee302c79120b66b4437163a404395c83b3ebf631226c2
- PostgreSQL image sha256:b8faeff7712663c2773a190181e1246e37e364b887611c04658c28b44e2408fe

Reproduced errno 30 locally with locked DVC 3.68.0, UID 1000, read-only
/var and writable tmpfs /tmp in Bubblewrap. The integration client now
sets DVC_SITE_CACHE_DIR=/tmp/dvc-site-cache. With that setting, a fresh
local repository initialized, added the pinned JSON and recovered it
twice by checkout. Both byte comparisons passed with the MD5 and SHA-256
recorded in 44c3d15. The root filesystem remains read-only. Shell syntax,
missing argument and incorrect digest checks passed. No Docker engine
was available here to validate the combined service path.

The default still includes regression. Resume only the pending Mac check
with the same local images and unchanged scientific code using:

```bash
bash scripts/check_candidate_integration.sh --integration-only "$HOME/Downloads/nb14_mlflow_evidence.json"
```

This verifies locked dependencies again and reports regression separately.
Keep 7.8 pending until the Docker recovery, MLflow import, readback,
idempotency and cleanup succeed. No new scientific evaluation.

### 2026-12-30 — Phase 7.8 Docker integration passed on Mac

User-supplied terminal transcript SHA-256
9c968341d9ca55b49d2cd592709114d1dbf515bca68c8e185e0906e6fd634cb6.
The integration-only run at f729772f6a7b91cfeed7806455a031e382bce4ed
used the same two image IDs as the successful a9b4336 regression.
Python 3.13.18 verified 238 locked distributions and PostgreSQL reported
17.11. Retain the earlier test counts separately.

Offline DVC recovery and SHA-256 passed. The transcript contains 64
distinct run IDs and 128 completed artifact downloads. The importer
created 64 runs and reused all 64 after a second checkout. The success
path requires unchanged IDs, matching JSON, metrics, parameters and
checked tags, 1,664 metric rows, 2,016 parameter rows and zero registered
models or versions. No scientific evaluation or release approval.

No cleanup error appears in the transcript. The shell prints PASS before
the EXIT trap and the transcript omits the exit status. Confirm that no
hydrosight-integration-* containers or networks remain on the Mac before
closing 7.8. No regression or import rerun needed.

### 2026-12-30 — Phase 7.8 closed for authorized regression and Docker integration

After the f729772 integration, the user supplied the following read-only
checks from the Mac. Both returned to the prompt without names or errors.

```bash
docker ps -a --filter "name=hydrosight-integration-" --format '{{.Names}}'
docker network ls --filter "name=hydrosight-integration-" --format '{{.Name}}'
```

The prefix covers the client, database and network created by the runner.
No matching running or stopped containers or networks remained at inspection.
This resolves the cleanup check recorded in 0bc7e24.

Retain the a9b4336 regression (557 passed, 72 subtests passed, two skips
and two warnings) and the f729772 DVC recovery and PostgreSQL-backed
MLflow exchange (64 created, 64 reused with unchanged IDs). Only the
runner and plan changed between those revisions. No rerun was needed.
The historical ranking differences, 7.4 and 7.5 dependencies and operational
drift review remain open before 7.9. No reserved evaluation, full remote
pipeline replay or production approval is implied.

### 2026-12-30 — Phase 7.4 saved probability quality check

Base bc7d26e. A synthetic batch with valid ranks and a boolean or
complex score column reached measured recall of 100% after maturity.
Text scores caused an unhandled comparison error. The saved forecast
and reference series now share the same real numeric range check
before coverage or model access. No score conversion, rounding, change
to ranking, horizon, review threshold or estimator configuration.

With Python 3.13.18, the following new check had six failures and two
passing controls before the fix. All eight passed after the change.

```bash
PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/test_saved_forecast_integrity.py -k probability_type
```

The new validator also accepted all three float32 score arrays (30,192
each) in the isolated b807c52 XGB_E16.npz development export. Its
SHA-256 matched the original 7.4 pin before and after inspection.
No labels, estimator, reserved data or drift calculation were needed.
This does not establish corruption in any saved forecast. The Mac
regression and integration results remain scoped to their tested
revisions. Real training, approved scoring and operational evidence
remain subject to the existing 7.4 requirements. Notebook 15 is complete.
Notebook 16 remains under review.

### 2026-12-30 — 7.4 standalone Notebook 16 correction

Base 5b90c63. Checked the Git backup at 70ca11f and saved the previous
Drive bytes locally (SHA-256 53f524609828aaa5fc8d650ce3246081f8fec76eb4815e48d705a65ef31c3578).
All seven cell sources matched Git. The saved output only showed review mode.
The user confirmed that the Notebook 13 rerun excluded the reserved interval.
The standalone Colab worker now checks the original six Notebook 15 outputs,
asks for VALIDATE interactively and reopens verified completed results.
It stops on partial evidence. No R2 access. The previous manual environment
instructions are superseded by the notebook.

Locked Python 3.13.18, tests/test_notebook16.py, eight passed including
synthetic ranking and mocked fit. The review command independently verified
the Drive completion marker and ordered cell hash recorded above, reading
44.771% and 44.046% from the actual development table. No real fit,
reserved scoring, hosted Colab execution or production decision.
The verified features.parquet must be available in an existing candidate
snapshot or in My Drive/hydrosight-candidate/nb16-inputs. The inspected
Drive DVC archive contained the break history but lacked the 5b directory.
Phase 7.4 still requires the separately authorized real run.

### 2026-12-30 — 7.4 simplify final validation through controller 00

Supersedes the standalone instructions at cf084f6. Backed up the Drive
copies of 00 and 16 before editing (SHA-256 prefixes 86ea70bf and
074b2f64). Retain the user's CPU inspection cell and GPU/RF settings
in Drive. The saved 16 showed a failed subprocess. Its private runner,
manual input staging and dependency on the six development logs are removed.

Run all in 00 and select 16 only after confirming final evaluation.
The same read-only DVC retrieval as 15 supplies the two pipeline inputs.
The notebook shows the temporal split, frozen CPU CatBoost fit, scores,
B05 comparison, monthly rankings, pooled metrics and plot. The existing
output directory blocks repeat fits. No changes to notebooks 01–15.

Locked Python 3.13.18, tests/test_notebook16.py and tests/test_colab_controller.py:
nine passed with one IPython deprecation warning. Tested cells with synthetic
data and a mock estimator, including the duplicate fit guard and the menu
confirmation. Compiled the Drive controller cells. No hosted Colab, remote
DVC retrieval, real fit or reserved evaluation performed in this cycle.

### 2026-12-31 — 7.4 independent audit of the saved Notebook 16 run

Verified the user's completed run in private Drive, without training,
inference or another holdout run. Controller 00 recorded candidate code
457619567b3c3743b1d84169dc1fbd385d3a6693 in course-v1 under the matching
uv.lock digest a17312de8f6bcf0b61fca3b584f5ea3006690e1412b349aa43a8e5413c22033a
and gpu/16/20261231T043402460409Z. Its first cell reports Python 3.13.18
and 259 locked distributions. The protocol revision cc2b794 identifies
the data snapshot, distinct from the code commit. Both input MD5s match
that revision's dvc.lock. The six ordered cell files match the controller
completion digest. The final cell reports 43.886% and a +5.822 pp gap.

| Saved evidence | SHA-256 |
|---|---|
| Ordered controller cells | 1e6e90b9941398b5abf86670c1fe8ea171e8846b8e1c770de2d22a20a3c9ea35 |
| nb16-cat-v1/complete.json | 51cc5da763eba9713abdc0e9c4fd04aed859b19f1498f45878a65a013d62f50d |
| protocol.json | 26f0693ce72a80492a8782edd12bdec14da14cef036f2d92e1f8c14f12869065 |
| catboost.cbm | 5f7ac88db36e544fbda6dab642399c61a0762f3deb5eb8be700b5c01d40231c2 |
| ranking.parquet | b63b7b0be28462d3a4086e78a9d7079c162283124e22f2832621d3ca30c7b69f |

Local audit with Python 3.12.16 and CatBoost 1.2.10 verified all three
manifest hashes before inspecting the native model. Its 500 trees, binary
classes, CPU parameters and 23 ordered inventory-free features match the
frozen Notebook 15 choice, protocol and logged inputs. Training covered
228,956 rows. The six-month horizon ends in December 2025 for the last
test reference. The current 13 rerun excluded the test period.

Independent pandas checks on all 95,608 saved ranking rows passed.
Both methods share 47,804 unique sector-month keys and identical binary
labels. No missing values, nonfinite scores or invalid probabilities.
Sorting each month by descending score then ascending sector ID reproduced
every rank and selection flag. All 38 lists select 252 of 2,516 sectors.
B05 had 13 ties across the cutoff, CatBoost had none. Recounting positives,
selections and hits from saved flags matched all 44 monthly, yearly and
pooled records including recall and precision without rounding.

| Reference months | Positive sector-months | CatBoost hits | B05 hits | CatBoost recall | B05 recall |
|---|---:|---:|---:|---:|---:|
| Jan–Dec 2024 | 959 | 435 | 377 | 45.360% | 39.312% |
| Jan–Jul 2025 | 415 | 168 | 146 | 40.482% | 35.181% |
| Overall | 1,374 | 603 | 523 | 43.886% | 38.064% |

CatBoost led in 17 months, tied in one and trailed by one hit in June
2024. Pooled precision was 12.594% versus 10.923% at 4,788 selections
each. The overall 40% objective was met. Overlapping windows count
sector-months, so the 80 additional hits do not imply 80 unique breaks.

This closes the saved-result audit only. Next, reconcile operational
compatibility with the native artifact and its ordered inputs in isolation.
The evidence is retrospective only. No production approval, hosted CI
result, deployment or merge is implied. Drift is outside the revised scope.

### 2026-12-31 — 7.4 native CatBoost operational compatibility

Base 905ade6. The prior audit stands. Added explicit CatBoost support to
the frozen estimator factory, approved forecast path and delayed review.
The 23 features use the established V4 order without inventory. Preserve
the original XGB E16 and RF E13 comparison and legacy joblib readers.
Selection requires an explicit candidate and independent approval with
an exact model digest. No release decision is inferred from Notebook 16.

Two initial synthetic tests failed. CatBoost 1.2.10 returned empty
get_params() for both blob and stream loads of the verified CBM. Loading
an isolated temporary copy of the same bytes by filename restored the
configuration. MLflow 3.19.0 save_model also reserialized the original
303,696 bytes to 303,680 bytes with a different digest. package_catboost
therefore wraps the unmodified native bytes in the MLflow CatBoost flavor.
The package records the digest and production_approved=false.

Validated in a fresh locked Python 3.13.18 environment. The following
targeted checks passed (12 plus 5). The synthetic estimator and approval
exist only inside tests. The forecast test bypasses the distance
calculation and checks 252 selections, invalid input and approval refusal.
Review remained pending on June 29 for January references and became
measurable on June 30. Recall of 39% requested review and 40% did not.

```bash
PYTHONPATH=src python -m pytest -q tests/test_operational_catboost.py \
  tests/test_modeling_final_config.py \
  tests/test_operational_prediction.py::test_approval_before_deserialization
PYTHONPATH=src python -m pytest -q \
  tests/test_modeling_operational_dvc.py::test_dvc_stage_contract \
  tests/test_modeling_operational_dvc.py::test_serial_parameters_do_not_change_frozen_hyperparameters \
  tests/test_modeling_training_operational.py::TestOperationalTraining
```

Independent real artifact check against the prior CBM SHA-256 pin.
Disposable loopback MLflow with a temporary SQLite backend, run
f4c8f27df304448496300bf3079858a5. The existing registered_version helper
returned REGISTERED then SKIP for version 1. Verified no aliases, exact
downloaded CBM bytes and all 23 ordered names on native MLflow reload.
Stopped the service. No real fit, inference on saved data, reserved
evaluation, remote tracking, publication or promotion.

Remaining work includes operational V4 input assembly and integration
with the approved execution path, followed by affected regression and
container checks. The historical DVC comparison still uses its original
two estimators. This registry check does not establish PostgreSQL or
Docker compatibility for the new path. Docker was unavailable here.
No live performance or production approval is claimed.

### 2026-12-31 — 7.4 operational V4 forecast inputs

Base 149de87. The saved-result audit at 905ade6 and native CBM checks
at 149de87 stand. No hosted workflow run was recorded for 149de87.
The approved scoring API previously required a fully assembled panel.
data_preparation.load_catboost_forecast() now reads the local processed
snapshot, validates its mature panel and adjacent report, and returns
the unlabeled input for operational.predict_approved. Use the first
month after the provisional observation cutoff. Outcome confirmation
still comes separately at the end of the six-month horizon.

The loader checks sector identities against the mature panel, uses
positive pipe length regardless of installation year and keeps the
entire grid for neighboring counts. It excludes pre-2000 and forecast
month events before constructing predictors. Existing feature builders
apply the weather availability rule and the V4 history blocks. The
returned columns are the two row keys plus 23 ordered CatBoost inputs.
No changes to notebooks, model parameters or approval requirements.

Locked Python 3.13.18. Two new tests passed. The integration fixture
wrote temporary Parquet, JSON, GeoJSON, JSONL and CSV inputs and passed
the resulting 2,516-row panel to the approved prediction API using a
test-only estimator and approval. Exactly 252 rows were selected.
Checks covered lags 1, 60, 61, 120, 121, 192 and 193, future data,
late weather observations, non-eligible neighbors, old pipes, swapped
sector membership, incomplete weather and stale history. Distance
calculation was bypassed in the test only. The affected feature and
calendar suites passed 41 tests plus 34 subtests.

```bash
PYTHONPATH=src python -m pytest -q tests/test_operational_catboost.py -k 'unlabeled or misaligned'
PYTHONPATH=src python -m pytest -q tests/test_modeling_operational_calendar.py \
  tests/test_feature_engineering_v4.py tests/test_feature_neighbors.py \
  tests/test_feature_temporal.py tests/test_feature_weather.py
```

No real training, reserved inference, new model approval or live forecast.
Docker CLI and socket were absent. Next check the affected path in the
isolated candidate container and verify the native package against a
disposable PostgreSQL-backed MLflow instance. The legacy DVC comparison
and previous acceptance evidence remain scoped to their original inputs.

### 2026-12-31 — 7.4 real native model exchange with disposable PostgreSQL

Base f6b020f. Added --catboost to the existing isolated integration check.
The mode accepts only the pinned Notebook 16 CBM, runs the focused
operational tests in Docker and reuses the disposable database lifecycle.
It does not replay the Notebook 14 import. The original JSON modes retain
their separate digest and 64-run checks.

Executed the Python integration path with Python 3.13.18, DVC 3.68.0,
CatBoost 1.2.10, MLflow 3.19.0 and psycopg2-binary 2.9.13. The database
was an empty local PostgreSQL 16.2 cluster with SCRAM and loopback only
(PGHOSTADDR=127.0.0.1). Local DVC add, removal of the temporary working
copy and checkout recovered the original bytes, MD5
c8b06d6f56c3049768af104aa8070ce9. Input SHA-256 before and after matched
5f7ac88db36e544fbda6dab642399c61a0762f3deb5eb8be700b5c01d40231c2.

Disposable run ab7ba6a761b7428d8e0822e6dc793fd6 finished. Registry
returned REGISTERED then SKIP for version 1. SQL confirmed one run,
one registered model and one version. The approval tag remained false
and there were no aliases. Downloaded CBM and MLmodel matched the local
package byte for byte. Native reload verified all 23 ordered features.
Both services stopped. No training, inference, external artifact upload,
R2 access, historical tracking access, release or promotion.

Bash syntax, Python compilation, git diff --check and wrong-digest
rejection in all three shell modes passed. Docker CLI and socket were
absent. The remaining Mac check uses local images and PostgreSQL 17
and requires a successful exit after disposable cleanup. Run from the
clean candidate checkout with the original private Drive CBM in Downloads.

```bash
bash scripts/check_candidate_integration.sh --catboost "$HOME/Downloads/catboost.cbm"
```

Keep the Docker result pending until verified. Continue independent
7.5 hosted CI and permissions checks without repeating this exchange.

### 7.5 hosted CI preparation after 2bcd295

The branch had no matching PR or hosted run at the inspected head.
The lightweight dependencies omit CatBoost. A local Python 3.13.18
environment without it reproduced two setup import failures in
test_notebook16.py (review and synthetic run). One test passed.
The test fixture now supplies an import placeholder only when the
package is absent outside strict mode. Unexpected construction fails.
The synthetic test still checks the exact constructor and fake fit.
No notebook, model or saved result changed.

The three offline tests and the new PR path/permissions test passed
(4 passed, 13 deselected). A negative control with
HYDROSIGHT_REQUIRE_RESEARCH_MODELS=1 still failed on the missing
CatBoost import as intended. Candidate PR paths now cover controller
and operational changes. Branch push and PR validation use read-only
permissions with no publication step. The local checks do not establish
hosted success. Verify both PR workflows, required checks and protections
before merge. The separate Docker 17 integration result remains pending.

### 7.5 draft PR #112 first hosted results at d8b0e9a

GitHub Actions run 52975506633 had 522 passes and 12 failures.
Run 52975506749 built the locked image and had 556 passes and 13
failures. Both failed the obsolete CatBoost rejection assertion and
eleven shell fixture cases with missing command traces. The strict
image also reported dubious Git ownership at /workspace.

Check the distinct frozen 23-feature CatBoost schema and rejection of
unknown names. Invoke shell doubles through Bash with a fixture-local
BASH_ENV so temporary files need no execute permission. Keep the Git
ownership check and run candidate validation as the checkout owner.
Local checks passed for 13 shell/schema cases and three workflow and
Git checks. Hosted confirmation is required on the replacement head.
No release or changes to model logic.

### 7.5 hosted validation confirmed on PR #112 at 7a46dfc

- [HYDROSIGHT CI](https://github.com/cpoiato/HYDROSIGHT/actions/runs/52976073898)
  passed in isolated Docker with 534 passed, 21 skipped and 69 subtests passed.
- [Candidate Python environment](https://github.com/cpoiato/HYDROSIGHT/actions/runs/52976073902)
  built the image and passed locked verification and offline regression
  with 569 passed, 2 skipped, 2 warnings and 72 subtests passed.

Both hosted jobs completed successfully. The first-run failures above
were resolved. These jobs do not demonstrate approval of a delivery,
branch protection settings or the separate Mac PostgreSQL 17 exchange.
Keep PR #112 in draft pending the remaining prerequisites and verify
the final head before merge. No data or publication workflow was requested.

### 7.5 hosted permissions, image provenance and merge effects at 588ef48

On 2026-12-31 PR #112 was open, draft and conflict-free with no
submitted reviews. Base 30f80fa was an ancestor of the head. The
92-file diff passed git diff --check. The active GitHub
[protect main ruleset](https://github.com/cpoiato/HYDROSIGHT/rules/29419455?ref=refs%2Fheads%2Fmain)
restricts deletion, blocks force pushes and requires a PR with zero
required approvals. It lists the up-to-date requirement and
"Validate source code, tests and notebooks". GitHub displayed the
check source as Unknown. Recheck the final head and GitHub merge
eligibility before proceeding.

- [Required job](https://github.com/cpoiato/HYDROSIGHT/actions/runs/52976465717/job/164024833967)
  reported read access to contents and packages, successful GHCR login
  and use of the exact approved image after pull. It passed 534 tests
  and 69 subtests with 21 skips. The
  [candidate job](https://github.com/cpoiato/HYDROSIGHT/actions/runs/52976465738/job/164024833932)
  reported read access to contents and passed 569 tests and 72 subtests
  with two skips and two warnings. Both recovered on corrected commits
  after the failed jobs at d8b0e9a. These were fresh jobs, not retries
  of an unchanged revision.
- The immutable digest matched docker/approved-image.json and the
  [historical delivery log](https://github.com/cpoiato/HYDROSIGHT/actions/runs/49832100606/job/153542556792)
  for source 255a27e. The strict validation and publication steps in
  that historical job succeeded. [PR #51](https://github.com/cpoiato/HYDROSIGHT/pull/51)
  merged the record at 5629485 via 8e836a2. This verifies consumption
  of the existing development image only. No new release was run.
- The prospective main push matches EDA and DVC paths, including
  feature_engineering.py. EDA attempts reviewed R2 reads because
  feature_engineering_v4 is in dvc.lock. DVC preview is conditional on
  HYDROSIGHT_DVC_ENABLED. Both use read bindings and data-only targets.
  Neither the manual image release nor DVC publication is a push job.
  No R2 operation was performed. Do not use merge as a data access test.

Effective PR token scopes do not prove backend secret policies or the
current DVC variable value. Check those settings before a real-data
run. The separate Mac exchange and operational prerequisites remain
independent of these checks. Retain the draft and existing controls.

### 7.5 read credential isolation after f0da172

Both hosted runs at f0da172 passed (52984207842 and 52984207898).
A separate local regression with dummy values reproduced AWS access
key, secret key and session token inheritance by local DVC validation
and EDA gate children. There is no evidence here of disclosure.

In verify_dvc_pipeline.sh and retrieve_reviewed_eda_data.sh remove the
export attribute and restore it only in subshells for remote pulls and
the strict remote status check. Targets and validation order are unchanged.
A child-process test with command doubles observed all three markers for
remote commands and zero for local Python and DVC commands in strict,
selective and EDA push paths. No real credentials or remote data were used.

Bash syntax and git diff --check passed. After adding missing local test
dependencies, 42 targeted tests passed in an isolated Python 3.12.16
environment including DVC 3.67.1 and pandas 3.1.2. This includes the local
DVC status test. Hosted CI on the new head remains a separate check.

The GitHub connection does not expose Actions settings and the local
GitHub CLI has no authenticated session. Verify repository-level R2
secret names and the DVC preview flag from an authorized account.
Presence alone cannot attest to the permissions of an R2 credential.

### 7.4 monthly count integrity in operational forecasts and baselines

Base 3078e22. Both previous hosted jobs passed (52994032185 and
52994032170). The independent operational check used only synthetic
inputs. A first-of-month timestamp at noon passed is_month_start but
failed to match a midnight lag key. Moving one count to noon changed
the one-month count from 1 to 0. Moving the month 121 observation
instead changed the 121–192 month count from 5 to 2. The baseline
builder also accepted two timestamps in the same sector-month.

Three regression cases reproduced these failures. The shared modeling
validator now rejects non-midnight monthly keys without rewriting
timestamps or counts. It applies to the operational CatBoost input
builder and comparison rules. No changes to source history, EDA,
feature definitions, ranking, training parameters or saved results.
This fixture does not establish that any real snapshot had this defect.

Python 3.13.18 with constrained dependencies passed 24 tests and 31
subtests across the operational calendar, baselines and affected
CatBoost input checks. A valid synthetic control returned 2,516 rows,
two keys and 23 inputs, with counts 1 and 5. git diff --check passed.
No model fit, scoring, reserved evaluation or remote data access.
This input check does not replace the pending Mac integration evidence.

### 7.4 disposable PostgreSQL version and cleanup evidence

Base 90702b0. Hosted checks 53002638329 and 53002638297 passed.
Before the Mac exchange, shell fault injection reproduced four
failures in the native runner. A simulated version 16 passed, a
database or network removal failure left a misleading final PASS,
and combined failure replaced the exchange exit code 23 with 1.

The runner now reads server_version_num from the running disposable
database and requires major 17 before exchange. The final success
message follows cleanup. Cleanup failure is reported separately,
fails an otherwise successful run and preserves an earlier error code.
The expected final line is
`PASS: disposable Docker DVC/MLflow/PostgreSQL integration and cleanup.`

Bash syntax and git diff --check passed. Python 3.13.18 ran 15
shell regression cases across the three modes with simulated commands,
including five native cases. They checked version rejection, cleanup
order, status propagation, temporary directory removal and fixture
preservation. These cases did not start Docker, use private evidence
or repeat the accepted Notebook 14 exchange. The real PostgreSQL 17
Mac check still requires the pinned CBM and a successful exit.

### 7.4 hosted PostgreSQL 17 integration with a synthetic test model

Base b75ed10. Previous hosted runs 53010640243 and 53010640079
passed the shell tests but did not exercise a PostgreSQL 17 server.
The candidate workflow now runs the existing disposable exchange
after its offline regression. The CI-only mode requires a GitHub-hosted
checkout matching GITHUB_SHA and accepts no file argument. It uses the
same Docker network, PostgreSQL version check, DVC recovery, MLflow
registry, SQL counts and cleanup as the Mac runner.

Only the explicit pytest process substitutes the synthetic fixture's
hashes. The private Notebook 16 artifact is never sent to CI. The Mac
mode retains the original SHA-256 and MD5. Verify false approval tags
on both the run and version. No real training, inference, publication
or external registry access is part of the integration.

Local Bash syntax, git diff --check and 20 runner and workflow tests
passed. These include rejection of extra input, wrong revision and
self-hosted execution. Hosted execution must be checked independently.

### 7.4 hosted exchange verified on PR #112 at 29f05e0

The [candidate job](https://github.com/cpoiato/HYDROSIGHT/actions/runs/53019800862/job/164169918043)
tested GitHub's temporary PR merge revision bd7725a9bc6d1aea2255b1a09d3718ccc069a7b6.
Regression passed 591 tests and 72 subtests with two skips and two warnings.
The [lightweight job](https://github.com/cpoiato/HYDROSIGHT/actions/runs/53019800873/job/164169918193)
passed 556 tests and 69 subtests with 21 skips.

The separate integration test passed in 31.50 seconds. Docker ran
PostgreSQL 17.12 (170012). Local DVC restored the synthetic native CBM.
MLflow returned REGISTERED then SKIP for version 1. SQL counts verified
one run, one registered model and one version. Approval tags remained
false and there were no aliases. Native reload, feature order, byte
comparisons and cleanup passed. This verifies the hosted container
path. The original private CBM was verified separately on PostgreSQL
16.2 at 2bcd295. No claim of Mac execution or private CBM on version
17 follows from either check. No merge or promotion occurred.

### 2026-12-31 — final scope reconciliation before 7.9

The user supplied the following Mac evidence after the latest branch update.
It is recorded as supplied evidence, not independently replayed here:

- `git pull --ff-only` reached `4e98aa2` on
  `refactor/course-simplification`.
- `scripts/check_candidate_integration.sh --catboost .../catboost.cbm`
  passed the candidate integration checks: Python 3.13.18, 238 locked
  distributions, 8 tests, PostgreSQL `170011`, offline DVC recovery, native
  MLflow registration followed by idempotent `SKIP`, exact CBM and metadata
  reload, no aliases, and disposable cleanup.
- GitHub CLI showed `HYDROSIGHT_DVC_ENABLED=true` and the four R2 secret names
  configured for the repository. Secret values were not displayed or recorded.

The supplied logs cover the disposable local exchange and the repository
configuration checks. They do not prove a new real-data pull, a new training
run, a reserved evaluation, deployment, publication, promotion, or drift
measurement. Notebook 13, 15 and 16 were not rerun during this reconciliation.
The saved Notebook 16 result remains the reviewed source for the operational
compatibility work. The user-excluded drift control is intentionally not
measured, changed, or declared valid.

The operational path is now documented against the existing CatBoost artifact
and its six-month delayed-performance contract. The existing horizon,
ordering, pre-2000 rupture handling, feature contract, isolated prediction,
quality checks and conditional retraining review remain unchanged. No
production approval is inferred.

### 2026-12-31 — 7.9 documentation closeout and merge gate

The README and candidate environment guide point to the locked Docker and
Colab workflow. The course demonstration route is recorded in
`docs/course-demonstration.md`. Jira HYD-6 and HYD-7 and the relevant
Confluence pages were read before this closeout. Their statuses remain
`En cours` because the project record still describes future deployment and
release work. PR #112 was merged as `eb8c414e` and the protected correction PR
#113 was merged as `b032b116`. No false completion status was written.

The repository merge action is complete. Drift remains outside this action and
outside the merge claim.

### 2026-12-31 — post-merge DVC preview defect

The post-merge read-only DVC preview reached the feature-engineering stages,
then failed one offline unit test. The failure was in
`tests/test_read_r2_references.py`: the test read the mutable working
`dvc.lock` after `dvc repro`, although the reader itself correctly uses the
immutable Notebook 14 revision `cc2b794ec49b633cd46a77f39e291c8072fac882`.
The test therefore reported a false missing-reference error for
`features.parquet`.

The correction first exposed that the code revision is not a reliable lock
locator in a squash-merged checkout. The reader and test now use
`git show HEAD:dvc.lock` from the pinned, clean checkout, rather than the
mutable working-tree lock after `dvc repro`. This does not access R2, change
any DVC object, rerun a notebook or alter the model. The protected correction
PR passed protected CI and merged as `b032b116f580d7f731d1573b572445fc54c12bb8`.

### 2026-12-31 — final closeout

PR #112 and PR #113 are merged into `main`. The final post-merge CI run 644
passed. The earlier read-only DVC preview failure is retained as evidence of
the discovered test defect and its correction. No R2 write, publication,
deployment, model promotion, reserved evaluation or notebook rerun occurred.
Drift remains explicitly excluded from this closeout.

### 2027-01-01 — Return to the main checkout

Read-only DVC preview 53175922957 passed on 4a86a789. The Mac owner
confirmed a clean main checkout at that revision, stopped the three candidate
containers and retained their named volumes. Both historical services stayed healthy.

Use main for startup, local integration and notebooks 00–14. Keep isolated
Compose names, credentials, historical snapshot pins and cache namespaces.
All 17 notebook files were compared against 4a86a789. Only the branch literal
changed in 00–14. No training or reserved evaluation was run. Local Python 3.12
launcher, integration runner and controller tests passed (33 tests with test
doubles). Bash syntax and git diff checks passed. Real Mac remount and startup
still require confirmation before retiring the old checkout.

### 2027-01-01 — Industrialization package 1 (HYD-18 / HYD-55)

Scientific experimentation closed. The next operational work is separate from
the historical refactor. See [source refresh implementation and evidence](industrialization-source-refresh.md)
for the isolated acquisition, verified comparisons and explicit review gates.
The main branch, historical data and research artifacts stay unchanged.

### 2027-01-01 — Source review and HYD-60 input handoff

[Evidence and commands](industrialization-source-refresh.md#review-handoff-to-hyd-60--1-january-2027).
PR #117 at 84d1826 passed hosted CI 53200291971. New hospital and pipe
comparisons produced no downstream work. Keep the approved school selection
and the partial capture separate. The new read-only stage plan and disposable
DVC weather replay passed local checks. HYD-21 remains closed. No operational
input or lock changed. Next verify point-in-time availability, key coverage
and label maturity in isolation. A real changed-period reproduction still
needs reviewed inputs. Check hosted CI for this revision before acceptance.

### 2027-01-01 — HYD-60 data readiness before manual training

[Hosted CI 53206218638](https://github.com/cpoiato/HYDROSIGHT/actions/runs/53206218638)
passed on a580682. The read-only entry point for a checkout with materialized,
reviewed data is `PYTHONPATH=src python -m hydrosight.modeling.readiness`.
It never runs DVC, trains, registers, scores or promotes a model. Do not use
the historical DVC training stage as a shortcut for a first operational fit.

The gate verifies acquisition bytes, run-time snapshot bounds, grid identity
and eligible sectors, both panel reports, sector-month uniqueness and the
ordered finite CatBoost schema. It reuses canonical builders to compare
six-month labels, lag and neighbor counts, weather availability and both
long-history blocks exactly. Pre-2000 breaks stay in history only. Older
pipes remain eligible. An input PASS retains provisional coverage. Snapshot
time bounds when a file was available to the job. It cannot prove original
publication times for individual historical reports or certify outcomes.

Local Python 3.13.5, 43 tests and 34 subtests passed across operational
readiness, V4 features, the operational calendar, temporal and neighborhood
features. A disposable file-based test exercised actual GeoJSON, JSONL, CSV,
Parquet, YAML and report loading. It rejected changed grid bytes, changed
grid metadata and incompatible inventory settings. No fit or inference.
The six committed source selections resolved. The committed grid manifest
(version 189e648512e59325) and grid pointer matched the six-stage lock.
The clean checkout correctly stopped on missing raw break bytes. No remote
fetch, real changed-input replay, Docker acceptance or source approval is
claimed. Keep HYD-60 open for reviewed data and batch integration. HYD-21
remains closed. Preserve the quarantined school capture.

Next independent work is HYD-28 after checking CI. Only Christiano initiates
the first real fit. Its eventual command ends at staging and challenger.
A separate detector must act only on a new manual champion assignment by
Christiano in MLflow, never a pre-existing alias or a training completion.
No live alias, deployment or production changes are authorized in CI or
industrialization cycles.

### 2027-01-01 — HYD-28 manual native training checkpoint

[Hosted CI 53213916861](https://github.com/cpoiato/HYDROSIGHT/actions/runs/53213916861)
passed on 42afc74. Continue the independent native model package in PR #117;
HYD-60 still requires reviewed real data. See
[manual training contract](industrialization-manual-training.md).

Added a manual-only Python entry point reusing the frozen 23-predictor CPU
CatBoost estimator, canonical readiness and native reload validation. It
selects available mature references in the trailing 192-month interval,
retains the distinct 192-month history feature contract, fits once and writes
a new atomic CBM/manifest bundle outside the checkout. Direct DVC file pins,
actual input hashes, code/lock identity, selected coverage, schema and
environment are recorded and checked before completion. In-sample log loss
and exact native reload parity are diagnostics, not independent evaluation.
The command refuses CI/non-container execution and checks locked dependencies.
It neither registers nor promotes. Staging and registration remain pending;
do not start the first real fit until the full manual workflow is ready.

Local Python 3.13.5 / CatBoost 1.2.10: 27 tests passed across the native fit
contract and prior readiness gate. Synthetic tests covered window selection,
maturity and malformed inputs, a single native fit, reload parity, digest,
DVC dependency checks, failure cleanup, CI and container guards. No real
input acquisition, fitting, reserved evaluation, alias, deployment or drift.
The real Docker environment and end-to-end staging acceptance remain pending.

### 2027-01-01 — HYD-28 / HYD-58 native registry staging checkpoint

Hosted CI 53233337439 and push CI 53233332981 succeeded on d13b366. The
standalone notebook fix (#118) has independently reached main (15099a4);
this package does not modify notebooks, research results, or the main branch.

The manual training CLI now preflights the explicit local registry before
the single fit and ends after verified staging and challenger assignment.
A resume-staging action reuses the immutable completed native bundle without
refitting. The existing native package, tracking and recovery functions
are reused. Registration binds one run and version to the fit identity,
checks exact remote CBM and manifest bytes, and records staging evidence.
The explicit client resolves the registry version download URI, avoiding
MLflow's process-global registry fallback. It never promotes champion,
sets an active version, publishes data or deploys.

57 targeted local tests passed on Python 3.13.5. Real MLflow 3.19.0 HTTP
integration against a disposable test-only SQLite backend passed using
only synthetic fixtures: interrupted challenger assignment and recovery,
idempotent replay, two distinct fit identities, preservation of a fixture
champion, rejection of remote corruption. The isolated PostgreSQL 17 CI
now includes these scenarios; its results remain pending. Telemetry was
disabled; no remote or historical registry was used. See
[manual training and staging](industrialization-manual-training.md).

HYD-28 and HYD-58 still require the complete local Mac workflow, reviewed
real inputs, independent approval/activation gate and hosted integration.
The next package is application persistence and the separate promotion
detector, after confirming the new CI. The first operational fit remains
manual by Christiano only. No drift work or real evaluation was performed.

### 2027-01-01 — HYD-32 immutable application forecast storage checkpoint

Hosted [CI 53240520068](https://github.com/cpoiato/HYDROSIGHT/actions/runs/53240520068),
[locked Docker/PostgreSQL integration 53240520064](https://github.com/cpoiato/HYDROSIGHT/actions/runs/53240520064)
and push CI 53240512922 passed on d6385e3. No repeat of the preceding
registry tests was required locally. Main 15099a4 remains unchanged.

Added isolated PostgreSQL/PostGIS application schema and transactional
persistence for precomputed forecasts, using canonical sector eligibility
and monthly rank. A complete batch freezes its geometry, reference,
source/model/grid/processing identity, scores and selection; retries are
idempotent, corrections require the expected predecessor and preserve
as-issued history. A header seal and constraints reject incomplete or
incorrectly ranked writes. No inference, activation or promotion is included.
See [application forecast storage](industrialization-forecast-store.md).

48 targeted local checks passed (Python 3.13.5, locked direct dependencies).
A new candidate CI step reuses the disposable Docker integration runner
with a separate PostgreSQL 17/PostGIS 3.7 database, synthetic fixtures and
no published ports; the actual database integration is pending hosted CI.
No Docker/PostGIS server is available locally. HYD-32 is in progress.
No real data, service, role or production artifact has been provisioned.
Continue with the scoring/activation boundary only after hosted checks,
and keep the open real input/readiness gates. The first manual operational
fit is not yet ready for Christiano; no drift work was performed.

Follow-up on the same package: general CI 53245749507 and 53245743379
failed during collection on 2c3a30e because the immutable historical
development image lacks psycopg2-binary. Moved driver imports to explicit
database operations without skipping pure tests or changing the approved
image. All 48 focused tests passed both with and without the driver in the
isolated local environment. The candidate real database integration remains
mandatory. Recheck both general and candidate hosted CI on the follow-up.

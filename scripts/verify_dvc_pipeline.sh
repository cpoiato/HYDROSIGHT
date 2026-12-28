#!/usr/bin/env bash
# Validate the committed real-data pipeline. Never download synthetic production data.
set -euo pipefail
source scripts/dvc_data_targets.sh

if [[ ! -f dvc.yaml || ! -f .dvc/config ]]; then
  echo "Run this script from the HYDROSIGHT repository root." >&2
  exit 1
fi

# CI uses bucket-scoped S3 credentials; local execution uses the operator's
# DVC local configuration or AWS credentials. Do not print or persist secrets.
mode="${1:-validate}"
force_reproduction="${2:-}"
if [[ "$#" -gt 2 || ( "$mode" != "validate" && "$mode" != "publish" ) || ( -n "$force_reproduction" && ( "$mode" != "validate" || "$force_reproduction" != "--force-reproduce" ) ) ]]; then
  echo "Usage: bash scripts/verify_dvc_pipeline.sh [validate|publish] [--force-reproduce (validate only)]" >&2
  exit 2
fi

if [[ "${GITHUB_ACTIONS:-}" == "true" ]]; then
  if [[ -z "${AWS_ACCESS_KEY_ID:-}" || -z "${AWS_SECRET_ACCESS_KEY:-}" ]]; then
    echo "Missing GitHub secrets HYDROSIGHT_R2_READ_ACCESS_KEY_ID or HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY" >&2
    exit 1
  fi
fi

# A new pipeline stage may have no published output yet; fetch existing snapshots
# but let DVC regenerate only genuinely missing/changed derived stages.
repro_args=()
if [[ "$force_reproduction" == "--force-reproduce" ]]; then
  # This acceptance mode is strict: the reviewed baseline must be complete
  # before recomputing, and the command must never use cached stage runs.
  if ! git diff --quiet HEAD --; then
    echo "Forced reproduction requires a clean, disposable checkout." >&2
    exit 1
  fi
  dvc pull -r r2 "${DATA_TARGETS[@]}"
  dvc status --json "${DATA_TARGETS[@]}" | python -c 'import json,sys; status=json.load(sys.stdin); sys.exit(f"Reviewed baseline is not current: {status}" if status else 0)'
  repro_args=(--force --no-run-cache)
else
  dvc pull --allow-missing "${DATA_TARGETS[@]}"
fi
# Missing derived outputs may be rebuilt; missing approved source files may not.
PYTHONPATH=src python -c 'from hydrosight.source_snapshots import approved_sources; approved_sources(verify_files=True)'
if [[ "$force_reproduction" == "--force-reproduce" ]]; then
  # Preserve independent copies of reviewed outputs before DVC replaces them.
  baseline_dir="$(mktemp -d "${TMPDIR:-/tmp}/hydrosight-dvc-baseline.XXXXXXXX")"
  trap 'rm -rf -- "$baseline_dir"' EXIT
  PYTHONPATH=src:. python scripts/compare_dvc_artifacts.py snapshot "$baseline_dir"
fi
dvc repro "${repro_args[@]}" "$DATA_TERMINAL_STAGE"
if [[ "$force_reproduction" == "--force-reproduce" ]]; then
  # A new lock hash is a failure of strict equivalence, not approval to publish.
  if ! git diff --quiet HEAD --; then
    echo "Forced reproduction differs from the reviewed revision. No publication is permitted." >&2
    git diff -- dvc.lock dvc.yaml
    git diff --stat HEAD --
    PYTHONPATH=src:. python scripts/compare_dvc_artifacts.py compare "$baseline_dir" || echo "Artifact diagnostic failed; inspect the error above." >&2
    exit 1
  fi
  echo "PASS: forced execution of reviewed DVC stages; tracked metadata unchanged"
fi
PYTHONPATH=src python -m pytest -q

python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("data/processed/spatial_grid_manifest.json").read_text(encoding="utf-8"))
quality = json.loads(Path("data/pipeline/break_history/break_history_quality.json").read_text(encoding="utf-8"))
if manifest["grid_size_meters"] != 500:
    raise SystemExit("Only the approved 500 m spatial grid can be used")
if quality["grid_version"] != manifest["active_version"]:
    raise SystemExit("Break history was built against a different grid version")
if quality["grid_cells"] != manifest["cell_count"]:
    raise SystemExit("Break history grid size does not match the active grid")
if quality["source_records"] != quality["assigned_records"] + quality["unassigned_records"]:
    raise SystemExit("Observed water-break counts do not reconcile")
if not Path("data/pipeline/break_history/breaks_by_sector_month.csv").is_file():
    raise SystemExit("Observed break history CSV was not produced")
print("PASS: real-data DVC history and spatial-grid consistency")
PY

# Verify persisted outputs against a fresh canonical calculation in temporary
# storage. Never overwrite the just-produced DVC-managed artifacts.
if [[ "$force_reproduction" == "--force-reproduce" ]]; then
  # Reuse the full read-only scientific audit (includes feature validation).
  PYTHONPATH=src:. python scripts/verify_eda_parity.py --scope all
else
  PYTHONPATH=src:. python -c 'from scripts.verify_eda_parity import verify_features; verify_features()'
fi
dvc status "${DATA_TARGETS[@]}"
dvc status --json "${DATA_TARGETS[@]}" | python -c 'import json,sys; status=json.load(sys.stdin); sys.exit(f"Pipeline remains dirty: {status}" if status else 0)'
if [[ "$force_reproduction" == "--force-reproduce" ]]; then
  git diff --exit-code HEAD --
  dvc status -c -r r2 "${DATA_TARGETS[@]}"
  echo "PASS: strict real-data DVC reproduction and full EDA parity"
fi

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  python - <<'PY' >> "$GITHUB_STEP_SUMMARY"
import json
from pathlib import Path

quality = json.loads(Path("data/pipeline/break_history/break_history_quality.json").read_text(encoding="utf-8"))
print("### Real-data pipeline validation")
print("\n| Metric | Value |\n|---|---:|")
for key in ("grid_version", "grid_cells", "source_records", "assigned_records", "unassigned_records", "border_ties_resolved", "sector_month_records"):
    print(f"| {key} | {quality[key]} |")
features = json.loads(Path("data/pipeline/feature_engineering/validation_report.json").read_text(encoding="utf-8"))["features"]
print("\\n### Validated feature artifacts")
print("\\n| Metric | Value |\\n|---|---:|")
for key in ("status", "rows", "columns", "predictor_columns", "unique_sectors", "reference_dates", "target_positive", "target_negative"):
    print(f"| {key} | {features[key]} |")
print("\\nDataset: official Calgary source snapshots already committed in DVC metadata. No new source extraction was performed.")
PY
fi

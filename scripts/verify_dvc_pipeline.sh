#!/usr/bin/env bash
# Validate the committed real-data pipeline. Never download synthetic production data.
set -euo pipefail
if [[ ! -f dvc.yaml || ! -f .dvc/config ]]; then
  echo "Run this script from the HYDROSIGHT repository root." >&2
  exit 1
fi

# Only remote DVC commands need to inherit the read credentials.
export -n AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
source scripts/dvc_data_targets.sh

# Both entry points are read-only. Only run_dvc_ci.sh can publish.
strict=false
case "$#:${1:-}:${2:-}" in
  0::|1:validate:|1:publish:) ;;
  2:validate:--force-reproduce) strict=true ;;
  *) echo "Usage: verify_dvc_pipeline.sh [validate [--force-reproduce] | publish]" >&2; exit 2 ;;
esac

if [[ "${GITHUB_ACTIONS:-}" == true && ( -z "${AWS_ACCESS_KEY_ID:-}" || -z "${AWS_SECRET_ACCESS_KEY:-}" ) ]]; then
  echo "Missing GitHub secrets HYDROSIGHT_R2_READ_ACCESS_KEY_ID or HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY" >&2
  exit 1
fi

repro_args=()
if "$strict"; then
  git diff --quiet HEAD -- || { echo "Forced reproduction requires a clean checkout." >&2; exit 1; }
  (export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; dvc pull -r r2 "${DATA_TARGETS[@]}")
  dvc status --quiet "${DATA_TARGETS[@]}" || { echo "Reviewed baseline is not current." >&2; exit 1; }
  repro_args=(--force --no-run-cache)
else
  (export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; dvc pull --allow-missing "${DATA_TARGETS[@]}")
fi
# Missing derived outputs may be rebuilt; missing approved source files may not.
PYTHONPATH=src python -c 'from hydrosight.source_snapshots import approved_sources; approved_sources(verify_files=True)'
if "$strict"; then
  # Preserve independent copies of reviewed outputs before DVC replaces them.
  baseline_dir="$(mktemp -d "${TMPDIR:-/tmp}/hydrosight-dvc-baseline.XXXXXXXX")"
  trap 'rm -rf -- "$baseline_dir"' EXIT
  PYTHONPATH=src:. python scripts/compare_dvc_artifacts.py snapshot "$baseline_dir"
fi
dvc repro "${repro_args[@]}" "$DATA_TERMINAL_STAGE"
if "$strict" && ! git diff --quiet HEAD --; then
  echo "Forced reproduction differs from the reviewed revision. No publication is permitted." >&2
  git diff -- dvc.lock dvc.yaml
  git diff --stat HEAD --
  PYTHONPATH=src:. python scripts/compare_dvc_artifacts.py compare "$baseline_dir" || echo "Artifact diagnostic failed." >&2
  exit 1
fi
PYTHONPATH=src python -m pytest -q

# The full audit already verifies the local DVC state before and after execution.
if "$strict"; then
  PYTHONPATH=src:. python scripts/verify_eda_parity.py --scope all
  git diff --exit-code HEAD --
  (
    export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
    dvc status -c -r r2 "${DATA_TARGETS[@]}"
  )
else
  PYTHONPATH=src:. python -c 'from scripts.verify_eda_parity import verify_features; verify_features()'
  dvc status --quiet "${DATA_TARGETS[@]}" || {
    dvc status "${DATA_TARGETS[@]}" >&2
    exit 1
  }
fi

python - <<'PY'
import json
import os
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

if os.getenv("GITHUB_STEP_SUMMARY"):
    features = json.loads(Path("data/pipeline/feature_engineering/validation_report.json").read_text())["features"]
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as report:
        for title, values, keys in (
            ("Real-data pipeline validation", quality,
             "grid_version grid_cells source_records assigned_records unassigned_records border_ties_resolved sector_month_records"),
            ("Validated feature artifacts", features,
             "status rows columns predictor_columns unique_sectors reference_dates target_positive target_negative"),
        ):
            print(f"### {title}\n\n| Metric | Value |\n|---|---:|", file=report)
            for key in keys.split():
                print(f"| {key} | {values[key]} |", file=report)
            print(file=report)
        print("Source: approved Calgary snapshots from DVC. No new extraction.", file=report)
PY
if "$strict"; then echo "PASS: strict real-data DVC reproduction and full EDA parity"; fi

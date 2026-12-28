"""HYDROSIGHT application entry point."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd

from hydrosight.preprocessing.spatial_grid import (
    BOUNDARY_PATH,
    GRID_PATH,
    activate_grid,
    boundaries_equal,
    generate_grid,
    grid_version,
    grids_equal,
    load_manifest,
    load_official_boundary,
    load_saved_boundary,
    show_grid,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PIPELINE_FILENAMES = {
    "water_breaks": "water_breaks.jsonl",
    "pipes": "pipes.jsonl",
    "weather": "weather.jsonl",
    "hospitals": "hospitals.jsonl",
    "schools": "schools.jsonl",
}


def run_grid() -> None:
    """Manage the versioned Calgary spatial grid."""
    print("=== HYDROSIGHT — SPATIAL GRID ===")
    print("Checking official Calgary boundary...")

    try:
        current = load_official_boundary()
    except Exception as exc:
        if not BOUNDARY_PATH.exists() or not GRID_PATH.exists():
            raise RuntimeError(
                "Official boundary unavailable and no saved grid exists."
            ) from exc

        print(f"Official boundary unavailable: {exc}")
        print("Displaying saved grid without verifying its freshness.")
        show_grid(
            gpd.read_file(BOUNDARY_PATH),
            gpd.read_file(GRID_PATH),
        )
        return

    saved = load_saved_boundary()
    existing_grid = (
        gpd.read_file(GRID_PATH)
        if GRID_PATH.exists()
        else None
    )
    manifest = load_manifest()
    candidate = generate_grid(current)

    boundary_matches = (
        saved is not None
        and boundaries_equal(saved, current)
    )
    grid_matches = (
        existing_grid is not None
        and grids_equal(existing_grid, candidate)
    )
    version_matches = (
        manifest is not None
        and manifest.get("active_version") == grid_version(current)
    )

    if boundary_matches and grid_matches and version_matches:
        print("Boundary status: UNCHANGED")
        print("Grid status: CURRENT")
        print(f"Grid cells: {len(existing_grid)}")
        print("Displaying existing spatial grid.")
        show_grid(saved, existing_grid)
        return

    if saved is None:
        print("No saved boundary snapshot exists.")
    elif not boundary_matches:
        print("Boundary status: CHANGED")
    else:
        print("Boundary status: UNCHANGED")

    if existing_grid is None:
        print("Grid status: MISSING")
    elif not grid_matches:
        print("Grid status: OUTDATED OR MODIFIED")
    else:
        print(
            "Grid geometry matches; version metadata "
            "needs initialization or update."
        )

    print(
        f"Existing grid cells: "
        f"{len(existing_grid) if existing_grid is not None else 0}"
    )
    print(f"Proposed grid cells: {len(candidate)}")

    response = input(
        "Archive existing files and activate the proposed grid? [y/N]: "
    ).strip().lower()

    if response != "y":
        print("No changes applied. Existing files were preserved.")
        if saved is not None and existing_grid is not None:
            show_grid(saved, existing_grid)
        return

    version = activate_grid(current, candidate)
    print(f"Grid activated. Version: {version}")
    print(f"Grid cells: {len(candidate)}")
    print(f"Saved to: {GRID_PATH}")
    show_grid(current, candidate)


def run_preprocessing(args: argparse.Namespace) -> None:
    """Execute existing preprocessing functions on explicit real sources."""
    from hydrosight.preprocessing.hospitals import process_hospitals
    from hydrosight.preprocessing.pipes import process_pipes
    from hydrosight.preprocessing.schools import process_schools
    from hydrosight.preprocessing.water_breaks import process_water_breaks
    from hydrosight.preprocessing.weather import process_weather

    sources = {
        "water_breaks": args.water_breaks,
        "pipes": args.pipes,
        "weather_historical": args.weather_historical,
        "weather_recent": args.weather_recent,
        "hospitals": args.hospitals,
        "schools": args.schools,
        "boundary": args.boundary,
    }

    missing = [
        f"{name}: {path}"
        for name, path in sources.items()
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required source files are missing:\n"
            + "\n".join(missing)
        )

    if args.pipeline_output_dir is not None:
        from hydrosight.source_snapshots import approved_sources

        approved = approved_sources(PROJECT_ROOT, verify_files=True)
        for name, snapshot in approved.items():
            if sources[name].resolve() != snapshot.path:
                raise ValueError(f"Pipeline input is not the approved snapshot: {name}")

    def process_all(output_root: Path | None) -> dict[str, Path]:
        """Call each canonical preprocessing implementation once."""

        def output_options(name: str) -> dict[str, Path]:
            if output_root is None:
                return {}
            return {"output_dir": output_root / name}

        return {
            "water_breaks": process_water_breaks(
                args.water_breaks,
                **output_options("water_breaks"),
            ),
            "pipes": process_pipes(
                args.pipes,
                boundary_file=args.boundary,
                **output_options("pipes"),
            ),
            "weather": process_weather(
                args.weather_historical,
                args.weather_recent,
                **output_options("weather"),
            ),
            "hospitals": process_hospitals(
                args.hospitals,
                boundary_file=args.boundary,
                **output_options("hospitals"),
            ),
            "schools": process_schools(
                args.schools,
                boundary_file=args.boundary,
                **output_options("schools"),
            ),
        }

    print("=== HYDROSIGHT — PREPROCESSING ===")

    if args.pipeline_output_dir is None:
        outputs = process_all(output_root=None)
    else:
        destination = args.pipeline_output_dir

        with TemporaryDirectory(
            prefix="hydrosight-preprocessing-"
        ) as temporary_directory:
            generated = process_all(
                output_root=Path(temporary_directory)
            )

            destination.mkdir(parents=True, exist_ok=True)
            outputs = {}

            for name, source in generated.items():
                target = destination / PIPELINE_FILENAMES[name]
                temporary_target = target.with_name(
                    f".{target.name}.tmp"
                )

                try:
                    shutil.copyfile(source, temporary_target)
                    temporary_target.replace(target)
                finally:
                    temporary_target.unlink(missing_ok=True)

                outputs[name] = target

    print("=== PREPROCESSING COMPLETED ===")

    for name, output in outputs.items():
        print(f"{name}: {output}")


def run_break_history(args: argparse.Namespace) -> None:
    """Delegate to the canonical sector-level break history implementation."""
    from hydrosight.preprocessing.break_history import build_and_save_break_history

    summary = build_and_save_break_history(
        args.water_breaks,
        args.grid,
        args.grid_manifest,
        args.output_dir,
    )
    print("=== SECTOR BREAK HISTORY COMPLETED ===")
    for key, value in summary.items():
        print(f"{key}: {value}")


def run_spatial_relationships(args: argparse.Namespace) -> None:
    """Delegate to the canonical spatial relationship exporter."""
    from hydrosight.preprocessing.spatial_relationships import export_sector_summary

    count = export_sector_summary(
        args.pipes,
        args.breaks,
        args.grid,
        args.manifest,
        args.history_dir,
        args.output,
    )
    print(f"Saved {count:,} sectors to {args.output}")


def run_feature_engineering() -> None:
    """Delegate to the canonical feature engineering implementation."""
    from hydrosight.features.feature_engineering import main as build_features

    build_features()


def run_operational_training() -> None:
    """Execute the DVC evidence stage without publishing or promoting."""
    from hydrosight.modeling import operational

    manifest = operational.prepare_operational_run(
        PROJECT_ROOT, PROJECT_ROOT / operational.DVC_OUTPUT, dvc_managed=True
    )
    print("Prepared evidence:", manifest["execution_id"])


def run_inspection() -> None:
    """Inspect real processed datasets and the saved spatial grid."""
    import pandas as pd

    print("=== HYDROSIGHT — DATA INSPECTION ===")

    base = PROJECT_ROOT / "data" / "pipeline" / "preprocessed"

    datasets = {
        "water_breaks": base / "water_breaks.jsonl",
        "pipes": base / "pipes.jsonl",
        "weather": base / "weather.jsonl",
        "hospitals": base / "hospitals.jsonl",
        "schools": base / "schools.jsonl",
    }

    grid_path = PROJECT_ROOT / "data" / "processed" / "spatial_grid.geojson"

    required_files = list(datasets.values()) + [grid_path]
    missing = [path for path in required_files if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Required inspection files are missing:\n"
            + "\n".join(str(path) for path in missing)
        )

    for name, path in datasets.items():
        print(f"\n=== {name.upper()} ===")
        print(f"Source: {path}")

        # All operational preprocessed datasets use newline-delimited JSON.
        df = pd.read_json(path, lines=True, nrows=2)

        print(f"Columns: {df.columns.tolist()}")
        print(f"Types: {df.dtypes.astype(str).to_dict()}")

    print("\n=== SPATIAL GRID ===")
    print(f"Source: {grid_path}")

    grid = gpd.read_file(grid_path, rows=2)

    print(f"Columns: {grid.columns.tolist()}")
    print(f"Types: {grid.dtypes.astype(str).to_dict()}")
    print(f"CRS: {grid.crs}")

    sample_attributes = (
        grid.drop(columns="geometry", errors="ignore")
        .head(1)
        .to_dict("records")
    )

    print(f"Sample attributes: {sample_attributes}")

    print("\n=== DATA INSPECTION COMPLETED ===")


def main() -> None:
    """Dispatch application commands."""
    parser = argparse.ArgumentParser(
        description="HYDROSIGHT application."
    )

    commands = parser.add_subparsers(dest="command")

    commands.add_parser(
        "grid",
        help="Manage the Calgary spatial grid.",
    )

    preprocessing = commands.add_parser(
        "preprocess",
        help="Process real source datasets.",
    )

    preprocessing.add_argument(
        "--water-breaks",
        type=Path,
        required=True,
    )
    preprocessing.add_argument(
        "--pipes",
        type=Path,
        required=True,
    )
    preprocessing.add_argument(
        "--weather-historical",
        type=Path,
        required=True,
    )
    preprocessing.add_argument(
        "--weather-recent",
        type=Path,
        required=True,
    )
    preprocessing.add_argument(
        "--hospitals",
        type=Path,
        required=True,
    )
    preprocessing.add_argument(
        "--schools",
        type=Path,
        required=True,
    )
    preprocessing.add_argument(
        "--boundary",
        type=Path,
        default=BOUNDARY_PATH,
    )
    preprocessing.add_argument(
        "--pipeline-output-dir",
        type=Path,
        default=None,
        help="Write stable outputs for a reproducible DVC pipeline.",
    )

    # Expose canonical DVC stages through the project entry point.
    # Their implementations and output contracts remain in preprocessing modules.
    from hydrosight.preprocessing import break_history as history_module

    history = commands.add_parser(
        "break-history",
        help="Build observed breaks by sector and month.",
    )
    history.add_argument(
        "--water-breaks", type=Path, default=history_module.WATER_BREAKS_PATH
    )
    history.add_argument(
        "--grid", type=Path, default=history_module.GRID_PATH
    )
    history.add_argument(
        "--grid-manifest", type=Path, default=history_module.GRID_MANIFEST_PATH
    )
    history.add_argument(
        "--output-dir", type=Path, default=history_module.OUTPUT_DIR
    )

    relationships = commands.add_parser(
        "spatial-relationships",
        help="Export current pipe coverage and observed breaks by sector.",
    )
    for name in (
        "--pipes",
        "--breaks",
        "--grid",
        "--manifest",
        "--history-dir",
        "--output",
    ):
        relationships.add_argument(name, type=Path, required=True)

    commands.add_parser(
        "feature-engineering",
        help="Build, validate and save machine learning features.",
    )

    commands.add_parser(
        "operational-training",
        help="Train and evaluate operational CV candidates; save local DVC evidence.",
    )

    commands.add_parser(
        "inspect",
        help="Inspect processed datasets and spatial grid schemas.",
    )

    args = parser.parse_args()

    if args.command in (None, "grid"):
        run_grid()
    elif args.command == "preprocess":
        run_preprocessing(args)
    elif args.command == "inspect":
        run_inspection()
    elif args.command == "break-history":
        run_break_history(args)
    elif args.command == "spatial-relationships":
        run_spatial_relationships(args)
    elif args.command == "feature-engineering":
        run_feature_engineering()
    elif args.command == "operational-training":
        run_operational_training()


if __name__ == "__main__":
    main()

# Source from the existing data-only CI entry points.
# Never include operational_training in automatic data reproduction or transfer.
DATA_TERMINAL_STAGE=feature_engineering_v4
DATA_TARGETS=(
    preprocess break_history spatial_relationships feature_engineering feature_engineering_v4
    data/raw.dvc
    data/processed/calgary_boundary.geojson.dvc
    data/processed/spatial_grid.geojson.dvc
    data/processed/spatial_grid_versions.dvc
)

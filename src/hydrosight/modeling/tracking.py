"""Centralized MLflow integration for HYDROSIGHT."""

from __future__ import annotations

import logging
import math
import os
import re

from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse


LOGGER = logging.getLogger(__name__)

IMPORT_ID_TAG = "hydrosight.import_id"


class Tracking:
    """Manage experiment tracking and model registration."""

    def __init__(self, tracking_uri=None):
        from mlflow import MlflowClient

        uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")

        if not uri:
            raise ValueError("MLFLOW_TRACKING_URI is required.")

        parsed = urlparse(uri)

        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("An HTTP or HTTPS tracking URI is required.")

        self.client = MlflowClient(
            tracking_uri=uri,
            registry_uri=uri,
        )

    def get_or_create_experiment(self, name):
        """Return the identifier of an active experiment."""
        from mlflow.exceptions import MlflowException

        experiment = self.client.get_experiment_by_name(name)

        if experiment is None:
            try:
                return self.client.create_experiment(name)
            except MlflowException as error:
                if error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise

                experiment = self.client.get_experiment_by_name(name)

                if experiment is None:
                    raise

        if experiment.lifecycle_stage != "active":
            raise ValueError(f"Experiment is not active: {name}")

        return experiment.experiment_id

    def find_import(self, experiment_id, import_id):
        """Find a previously imported historical execution."""
        if not re.fullmatch(r"[a-f0-9]{64}", import_id):
            raise ValueError("Import identifier must be a SHA-256 digest.")

        runs = self.client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                f"tags.`{IMPORT_ID_TAG}` = '{import_id}'"
            ),
            max_results=2,
        )

        if len(runs) > 1:
            raise RuntimeError(
                f"Duplicate historical imports detected: {import_id}"
            )

        return runs[0] if runs else None

    @contextmanager
    def run(self, experiment_id, name, *, tags=None):
        """Manage the lifecycle of an MLflow run."""
        run = self.client.create_run(
            experiment_id=experiment_id,
            run_name=name,
            tags={
                key: str(value)
                for key, value in (tags or {}).items()
            },
        )

        run_id = run.info.run_id

        try:
            yield run_id
        except BaseException:
            try:
                self.client.set_terminated(
                    run_id,
                    status="FAILED",
                )
            except Exception:
                LOGGER.exception(
                    "Unable to mark MLflow run as failed: %s",
                    run_id,
                )
            raise
        else:
            self.client.set_terminated(
                run_id,
                status="FINISHED",
            )

    def log_parameters(self, run_id, parameters):
        """Record model and execution parameters."""
        from mlflow.entities import Param

        self.client.log_batch(
            run_id,
            params=[
                Param(str(key), str(value))
                for key, value in parameters.items()
            ],
        )

    def log_metrics(self, run_id, metrics, *, step=0):
        """Record finite numeric metrics."""
        from mlflow.entities import Metric
        from time import time

        timestamp = int(time() * 1000)
        entries = []

        for key, value in metrics.items():
            if isinstance(value, bool):
                raise ValueError(f"Invalid metric: {key}")

            number = float(value)

            if not math.isfinite(number):
                raise ValueError(f"Non-finite metric: {key}")

            entries.append(
                Metric(str(key), number, timestamp, step)
            )

        self.client.log_batch(run_id, metrics=entries)

    def log_tags(self, run_id, tags):
        """Record provenance and lifecycle metadata."""
        from mlflow.entities import RunTag

        self.client.log_batch(
            run_id,
            tags=[
                RunTag(str(key), str(value))
                for key, value in tags.items()
            ],
        )

    def log_artifact(self, run_id, path, *, artifact_path=None):
        """Upload an existing file without modifying it."""
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        self.client.log_artifact(
            run_id,
            str(path),
            artifact_path=artifact_path,
        )

    def log_artifacts(self, run_id, directory, *, artifact_path=None):
        """Upload an existing artifact directory."""
        directory = Path(directory)

        if not directory.is_dir():
            raise NotADirectoryError(directory)

        self.client.log_artifacts(
            run_id,
            str(directory),
            artifact_path=artifact_path,
        )

    def register_model(self, name, source, run_id, *, tags=None):
        """Register a model version without promoting it."""
        from mlflow.exceptions import MlflowException

        try:
            self.client.get_registered_model(name)
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise

            try:
                self.client.create_registered_model(name)
            except MlflowException as creation_error:
                if creation_error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise

        return self.client.create_model_version(
            name=name,
            source=source,
            run_id=run_id,
            tags={
                key: str(value)
                for key, value in (tags or {}).items()
            },
            await_creation_for=300,
        )

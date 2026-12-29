"""Publish reviewed evidence once and verify MLflow readback without training."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import operational
else:
    import operational


def publish_and_check(bundle, verified_execution_id):
    """Reuse the canonical publisher, including its import ID and integrity checks."""
    bundle = Path(bundle)
    run_id, created = operational.publish_operational_run(
        bundle, verified_execution_id=verified_execution_id)
    _, tracking = operational._tracking()
    client = tracking().client
    run = client.get_run(run_id)
    if (run.info.status != "FINISHED"
            or run.data.tags.get("hydrosight.evidence_sha256") != verified_execution_id
            or run.data.tags.get("hydrosight.production_approved") != "false"
            or run.data.tags.get("hydrosight.phase") != "operational_cross_validation"):
        raise RuntimeError(f"Unexpected MLflow status or provenance for {run_id}.")
    metrics = operational._metrics(operational._read_json(bundle / "comparison.json"))
    metrics.update(operational._metrics(operational._read_json(bundle / "folds.json"), fold=True))
    for key, value in metrics.items():
        if run.data.metrics.get(key) != value:
            raise RuntimeError(f"MLflow metric mismatch for {run_id}: {key}")
    with TemporaryDirectory() as directory:
        downloaded = client.download_artifacts(run_id, "evidence", directory)
        remote = operational.verify_bundle(Path(downloaded))
        if (remote["execution_id"] != verified_execution_id
                or remote != operational.verify_bundle(bundle)):
            raise RuntimeError(f"MLflow evidence mismatch for {run_id}.")
    return run_id, created


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(operational.DVC_OUTPUT))
    parser.add_argument("--verified-execution-id", required=True)
    run_id, created = publish_and_check(**vars(parser.parse_args()))
    print("PUBLISHED" if created else "REUSED", run_id, "READBACK VERIFIED")

#!/usr/bin/env python3
"""Record actual reviewed feature provenance and verify the artifact round trip."""
from pathlib import Path

from hydrosight.mlops.tracking import collect_provenance, record_tracking_evidence, tracking_client


def main():
    root = Path(__file__).resolve().parents[1]
    payload = collect_provenance(root)
    run_id = record_tracking_evidence(tracking_client(), "hydrosight-infrastructure-validation", payload)
    print(f"PASS: actual Git/DVC provenance and artifact round trip; run={run_id}")
    print("No model was trained, evaluated or registered.")


if __name__ == "__main__":
    main()

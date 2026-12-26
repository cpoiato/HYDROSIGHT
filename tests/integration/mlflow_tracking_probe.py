"""Test-only fixture exercised against actual isolated PostgreSQL/MLflow services."""
import re
import sys

from hydrosight.mlops.tracking import record_tracking_evidence, tracking_client, verify_tracking_record


def main():
    client = tracking_client()
    payload = {"purpose": "automated-integration-test", "rows": 2}
    if sys.argv[1] == "create" and len(sys.argv) == 2:
        print(record_tracking_evidence(client, "hydrosight-integration-test", payload))
    elif sys.argv[1] == "verify" and len(sys.argv) == 3 and re.fullmatch(r"[0-9a-f]{32}", sys.argv[2]):
        run_id = sys.argv[2]
        verify_tracking_record(client, run_id, payload)
        assert client.get_run(run_id).info.status == "FINISHED"
        print("PASS: actual MLflow run, PostgreSQL metadata and artifact survived container recreation.")
    else:
        raise SystemExit("Invalid test probe arguments.")


if __name__ == "__main__":
    main()

"""Launch the isolated tracking server with explicit artifact storage."""
import os
import re
from urllib.parse import quote


def main():
    password = os.environ["HYDROSIGHT_MLFLOW_DB_PASSWORD"]
    if not re.fullmatch(r"[0-9a-fA-F]{64}", password):
        raise SystemExit("Use a generated 32-byte hexadecimal database password.")
    destination = os.environ["MLFLOW_ARTIFACTS_DESTINATION"]
    test = os.environ.get("HYDROSIGHT_MLFLOW_TEST_MODE") == "true"
    if test:
        if destination != "file:///opt/hydrosight/mlflow-test-artifacts":
            raise SystemExit("Test artifact location must be the isolated test volume.")
        if any(os.environ.get(key) for key in (
            "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
        )):
            raise SystemExit("R2 credentials are forbidden in the test server.")
    else:
        if destination != "s3://hydrosight-mlflow-dev/artifacts":
            raise SystemExit("Use the dedicated development artifact bucket.")
        endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL", "")
        if not re.fullmatch(r"https://[0-9a-f]{32}\.r2\.cloudflarestorage\.com", endpoint):
            raise SystemExit("Use the HTTPS Cloudflare R2 S3 endpoint.")
        if not re.fullmatch(r"[0-9a-fA-F]{32}", os.environ.get("AWS_ACCESS_KEY_ID", "")):
            raise SystemExit("Dedicated R2 access key ID required.")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", os.environ.get("AWS_SECRET_ACCESS_KEY", "")):
            raise SystemExit("Dedicated R2 secret access key required.")
    # Environment instead of a password-bearing command line.
    os.environ["MLFLOW_BACKEND_STORE_URI"] = (
        f"postgresql://mlflow:{quote(password, safe='')}@mlflow-db:5432/mlflow"
    )
    os.execvp("mlflow", ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000",
                        "--workers", "1", "--serve-artifacts",
                        "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:*"])


if __name__ == "__main__":
    main()

"""Read-only R2 connectivity and credential diagnostics (no writes)."""
import configparser
import os
import re
from urllib.parse import urlsplit
from botocore.config import Config
from botocore.exceptions import ClientError
from botocore.session import get_session

access_key = os.environ.get("AWS_ACCESS_KEY_ID", "")
secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
if not access_key or not secret_key:
    raise SystemExit("Missing R2 read credentials")
print(f"Access Key ID format valid: {bool(re.fullmatch(r'[0-9a-fA-F]{32}', access_key))}")
print(f"Secret Access Key format valid: {bool(re.fullmatch(r'[0-9a-fA-F]{64}', secret_key))}")
if not re.fullmatch(r"[0-9a-fA-F]{32}", access_key):
    raise SystemExit("FAIL: Access Key ID must contain 32 hexadecimal characters; check for swapped values, Token Value, or whitespace")
if not re.fullmatch(r"[0-9a-fA-F]{64}", secret_key):
    raise SystemExit("FAIL: Secret Access Key must contain 64 hexadecimal characters; check for swapped values or whitespace")

config = configparser.ConfigParser()
config.read(".dvc/config", encoding="utf-8")
remote = config["core"]["remote"]
settings = config[f"'remote \"{remote}\"'"]
location = urlsplit(settings["url"])
bucket = location.netloc
prefix = location.path.strip("/") + "/files/md5/"
client = get_session().create_client(
    "s3",
    endpoint_url=settings["endpointurl"],
    region_name=settings["region"],
    aws_access_key_id=access_key,
    aws_secret_access_key=secret_key,
    config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
)

def check(label, operation, **kwargs):
    try:
        result = operation(**kwargs)
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "unknown")
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", "unknown")
        message = str(exc.response.get("Error", {}).get("Message", "")).lower()
        # Classify the server detail without logging raw error text or credential material.
        categories = {
            "credential access key has length": "Access Key ID length rejected",
            "authorization": "Authorization header rejected",
            "signature": "Request signature rejected",
            "security-token": "Session token rejected",
            "credential": "Credential rejected",
            "region": "Signing region rejected",
            "checksum": "Checksum parameter rejected",
            "encoding": "Encoding parameter rejected",
            "max-keys": "MaxKeys parameter rejected",
            "prefix": "Prefix parameter rejected",
            "bucket": "Bucket argument rejected",
        }
        detail = next((value for term, value in categories.items() if term in message), "Unclassified server argument")
        argument = str(exc.response.get("Error", {}).get("ArgumentName", "")).lower()
        allowed = {"authorization", "x-amz-security-token", "x-amz-content-sha256", "x-amz-date", "prefix", "max-keys", "encoding-type", "list-type", "bucket", "credential"}
        if argument in allowed:
            detail += f"; argument={argument}"
        raise SystemExit(f"FAIL: {label}: HTTP {status}, S3 code {code}; {detail}") from None
    print(f"PASS: {label}")
    return result

objects = check("ListObjectsV2", client.list_objects_v2, Bucket=bucket, Prefix=prefix, MaxKeys=1)
if not objects.get("Contents"):
    raise SystemExit("FAIL: No DVC cache objects found in the configured R2 prefix")
key = objects["Contents"][0]["Key"]
check("HeadObject (existing cache object)", client.head_object, Bucket=bucket, Key=key)
response = check("GetObject (existing cache object)", client.get_object, Bucket=bucket, Key=key, Range="bytes=0-0")
with response["Body"] as body:
    body.read(1)

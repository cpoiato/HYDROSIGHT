#!/usr/bin/env bash
# Run the existing canonical validation in strict mode inside Docker.
set -euo pipefail

if [[ "$#" -gt 1 || ( "$#" == 1 && "$1" != --selective ) ]]; then
    echo "Usage: validate_docker_dvc.sh [--selective]" >&2
    exit 2
fi
if [[ "${1:-}" == --selective && "$(uname -m)" != x86_64 ]]; then
    echo "Selective DVC reproduction requires AMD64." >&2
    exit 1
fi

if [[ "$(id -u)" == "0" ]]; then
    echo "DVC validation must run as a non-root user." >&2
    exit 1
fi
if [[ ! "${AWS_ACCESS_KEY_ID:-}" =~ ^[[:xdigit:]]{32}$ || ! "${AWS_SECRET_ACCESS_KEY:-}" =~ ^[[:xdigit:]]{64}$ ]]; then
    echo "Read-only R2 S3 credentials are required." >&2
    exit 1
fi
if [[ -e .dvc/config.local || -e .dvc/cache ]]; then
    echo "Expected a disposable checkout without local DVC configuration or cache." >&2
    exit 1
fi
if ! git diff --quiet HEAD --; then
    echo "Expected a clean checkout." >&2
    exit 1
fi
# Verify real write access, not only the mount metadata, before contacting R2.
for directory in /tmp /var/tmp; do
    probe="$(mktemp "$directory/hydrosight-write-check.XXXXXXXX")" || {
        echo "Required temporary directory is not writable: $directory" >&2
        exit 1
    }
    rm -f -- "$probe"
done
echo "PASS: required temporary directories are writable"
python -c 'import getpass; assert getpass.getuser() == "hydrosight"; print("PASS: container username resolves")'
echo "Git commit: $(git rev-parse HEAD)"
echo "Architecture: $(uname -m)"
python --version
dvc --version
python -m pip check
python scripts/diagnose_r2_read.py
if [[ "${1:-}" == --selective ]]; then
    bash scripts/verify_dvc_pipeline.sh publish
else
    bash scripts/verify_dvc_pipeline.sh validate --force-reproduce
fi

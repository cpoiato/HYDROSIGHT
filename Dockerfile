# syntax=docker/dockerfile:1
# Development/test foundation. A production runtime is a separate later target.
# Exact base digest resolved by the successful native AMD64 EDA build (49431205583).
FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS python-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DVC_NO_ANALYTICS=1 \
    MPLBACKEND=Agg \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    GIT_OPTIONAL_LOCKS=0 \
    PYTHONPATH=/workspace/src

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates git libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 hydrosight \
    && useradd --uid 1000 --gid 1000 --no-create-home --shell /bin/bash hydrosight

WORKDIR /workspace

FROM python-base AS development
WORKDIR /opt/hydrosight/dependencies
COPY requirements-eda.txt requirements-dev.txt ./
COPY docker/constraints-py313.txt docker/verify_dependencies.py docker/
# Require native wheels for the compiled scientific stack; do not silently build
# incompatible geospatial libraries from source on a different CPU architecture.
RUN python -m pip install --no-cache-dir \
      --only-binary=numpy,pandas,pyarrow,shapely,pyogrio,pyproj,rasterio,scipy,scikit-learn \
      --report /tmp/hydrosight-install-report.json -r requirements-dev.txt \
    && python -m pip check \
    && python docker/verify_dependencies.py docker/constraints-py313.txt /tmp/hydrosight-install-report.json \
    && rm /tmp/hydrosight-install-report.json

WORKDIR /workspace
USER hydrosight
CMD ["bash"]


# Separate tracking client: keep the validated scientific/DVC image unchanged.
FROM development AS training
USER root
WORKDIR /opt/hydrosight/dependencies
COPY docker/constraints-mlflow.txt docker/
RUN python -m pip freeze | sort > /tmp/scientific-versions.txt \
    && python -m pip install --no-cache-dir -c docker/constraints-py313.txt \
       -c docker/constraints-mlflow.txt mlflow-skinny \
    && python -m pip check \
    && python -m pip freeze | sort > /tmp/training-versions.txt \
    && test -z "$(comm -23 /tmp/scientific-versions.txt /tmp/training-versions.txt)" \
    && cat /tmp/training-versions.txt \
    && rm /tmp/scientific-versions.txt /tmp/training-versions.txt
WORKDIR /workspace
USER hydrosight
CMD ["bash"]

# The tracking server has its own dependency environment; never install its
# web/database dependencies into the validated scientific runtime.
FROM python-base AS mlflow-server
WORKDIR /opt/hydrosight/tracking
COPY docker/constraints-mlflow.txt docker/start_mlflow.py ./
RUN python -m pip install --no-cache-dir -c constraints-mlflow.txt \
       mlflow psycopg2-binary boto3 \
    && python -m pip check \
    && python -m pip freeze \
    && mkdir -p /opt/hydrosight/mlflow-test-artifacts \
    && chown hydrosight:hydrosight /opt/hydrosight/mlflow-test-artifacts
USER hydrosight
CMD ["python", "start_mlflow.py"]

# syntax=docker/dockerfile:1
# Development/test foundation. A production runtime is a separate later target.
# Pin only a registry-verified multi-platform digest; the validated tag is retained
# until that evidence is available.
FROM python:3.13-slim-bookworm AS python-base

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
COPY docker/constraints-py313.txt docker/constraints-py313.txt
# Require native wheels for the compiled scientific stack; do not silently build
# incompatible geospatial libraries from source on a different CPU architecture.
RUN python -m pip install --no-cache-dir \
      --only-binary=numpy,pandas,pyarrow,shapely,pyogrio,pyproj,rasterio,scipy,scikit-learn \
      -r requirements-dev.txt \
    && python -m pip check

WORKDIR /workspace
USER hydrosight
CMD ["bash"]

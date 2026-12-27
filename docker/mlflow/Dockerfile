FROM python:3.13-slim-bookworm

ARG MLFLOW_VERSION=3.8.1

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m pip install --no-cache-dir \
    "mlflow==${MLFLOW_VERSION}" \
    "psycopg2-binary==2.9.11" \
    "SQLAlchemy==2.0.45" \
    && python -m pip check \
    && python -c "import mlflow.store.db.utils; import mlflow.store.tracking.sqlalchemy_store"

RUN groupadd --gid 10001 mlflow \
    && useradd --uid 10001 --gid 10001 \
       --create-home mlflow \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflow:mlflow /mlflow

WORKDIR /mlflow

USER mlflow

EXPOSE 5000

ENTRYPOINT ["mlflow", "server"]

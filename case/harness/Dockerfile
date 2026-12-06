# Образ немодельного runner AR-09: протокол runner/main.py, табличный стек и CPU-эмбеддинги.
# Сборка из корня репозитория:
#   docker build -f cases/ar09/harness/Dockerfile -t arena-ar09-runner:c1-20261104 .
ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490
FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /opt/ar09
COPY cases/ar09/harness/pyproject.toml cases/ar09/harness/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python3.12
COPY cases/ar09/harness/models.json cases/ar09/harness/fetch_models.py ./
RUN /opt/venv/bin/python fetch_models.py --config models.json --output /opt/models

FROM ${PYTHON_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/models /opt/models
COPY runner/main.py /opt/runner/main.py
# Сеть, запись вне /tmp и домашний каталог в контейнере решателя недоступны. Потоки совпадают
# с лимитом ARENA_RUNNER_CPUS=4, чтобы пулы потоков не упирались в ARENA_RUNNER_PIDS_LIMIT.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    HOME=/tmp XDG_CACHE_HOME=/tmp/.cache MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 RAYON_NUM_THREADS=4 \
    ARENA_MODELS_DIR=/opt/models
USER 10001:10001
ENTRYPOINT ["/opt/venv/bin/python", "-I", "/opt/runner/main.py"]

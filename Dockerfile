FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# CPU-only torch first (the default x86_64 wheels pull in CUDA); same version as the development venv
ARG TORCH_VERSION=2.15.0
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements.lock ./
RUN pip install -r requirements.txt -c requirements.lock
COPY pyproject.toml alembic.ini ./
COPY alembic alembic
COPY rootline rootline
COPY eval eval
COPY data data
COPY scripts scripts
RUN useradd --uid 1000 --create-home rootline && mkdir -p /app/var && chown rootline /app/var
USER rootline
EXPOSE 8000

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# CPU-only torch first (the default wheels pull in CUDA on x86_64)
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml alembic.ini ./
COPY alembic alembic
COPY rootline rootline
COPY eval eval
COPY data data
COPY scripts scripts
RUN useradd --uid 1000 --create-home rootline && mkdir -p /app/var && chown rootline /app/var
USER rootline
EXPOSE 8000

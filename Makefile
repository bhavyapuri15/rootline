PY ?= .venv/bin/python
COMPOSE ?= docker compose

.PHONY: test lint typecheck pytest services up up-tracing down seed

# ruff, mypy and pytest; pytest needs Postgres and Redis (started here unless SKIP_SERVICES=1, as in CI
# where they run as service containers)
test: lint typecheck services pytest

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy rootline eval scripts app alembic

pytest:
	$(PY) -m pytest

services:
ifndef SKIP_SERVICES
	$(COMPOSE) up -d --wait postgres redis
endif

# the whole stack: api, worker, postgres, redis (secrets in .env; see .env.example)
up:
	$(COMPOSE) up -d --build --wait

up-tracing:
	OTEL_EXPORTER_OTLP_ENDPOINT=http://jaeger:4318 $(COMPOSE) --profile tracing up -d --build --wait

down:
	$(COMPOSE) --profile tracing down

# migrations + every corpus (D1-D5, train data only) + demo users; runs in the worker container
seed:
	$(COMPOSE) run --rm worker python -m rootline.seed

.PHONY: data data-check splits

data:
	$(PY) -m rootline.datasets download
	$(PY) -m rootline.datasets check

data-check:
	$(PY) -m rootline.datasets check

splits:
	$(PY) -m rootline.datasets split

# Phase 2 trained components: train on train, select and report on dev only (C1).
# ml-calibrate needs the local model endpoint configured in .env (see docs/EVALUATION.md).
.PHONY: ml ml-retriever ml-rerank ml-logs ml-calibrate

ml: ml-retriever ml-rerank ml-logs ml-calibrate

ml-retriever:
	$(PY) -m rootline.ml retriever

ml-rerank:
	$(PY) -m rootline.ml rerank

ml-logs:
	$(PY) -m rootline.ml logs

ml-calibrate:
	$(PY) -m rootline.ml calibrate maintnet failuresensoriq

# Phase 3 evaluation: every suite on the test split (needs the local model, the Phase 2 artefacts
# in var/models/ and the raw datasets); results in eval/results/<suite>_test_<time>/.
.PHONY: eval eval-dev eval-smoke

# the CI regression gate: a small fixed dev subset (D5 offline agent, D1 retrieval) on Postgres, no model
# calls, checked against eval/thresholds.json (needs `make services` and the D1 data)
eval-smoke: services
	$(PY) -m eval.gate

eval:
	$(PY) -m eval.run --suite all

eval-dev:
	$(PY) -m eval.run --suite all --split dev

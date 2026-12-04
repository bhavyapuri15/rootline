PY ?= .venv/bin/python
COMPOSE ?= docker compose

.PHONY: test lint typecheck pytest services up up-tracing down seed web-check e2e screenshots

# ruff, mypy, pytest and the web client's checks; pytest needs Postgres and Redis (started here unless
# SKIP_SERVICES=1, as in CI where they run as service containers). SKIP_WEB=1 leaves out the web client
# (CI checks it in its own job).
test: lint typecheck $(if $(SKIP_WEB),,web-check) services pytest

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy rootline eval scripts alembic

pytest:
	$(PY) -m pytest

services:
ifndef SKIP_SERVICES
	$(COMPOSE) up -d --wait postgres redis
endif

# web client (web/): lint, type check and component tests (installs node_modules on first use)
web-check:
	cd web && { test -d node_modules || npm ci; } && npm run lint && npm run typecheck && npm test

# Playwright against the running stack (`make up` and the local model): a reviewer signs in, runs a
# diagnosis and approves it. `screenshots` writes docs/screenshots/ the same way.
e2e:
	set -a && . ./.env && set +a && cd web && npx playwright install chromium && npm run e2e

screenshots:
	set -a && . ./.env && set +a && cd web && npx playwright install chromium && npm run screenshots

# the whole stack: web (http://127.0.0.1:8080), api, worker, postgres, redis (secrets in .env; see .env.example)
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

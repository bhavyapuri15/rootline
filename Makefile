PY ?= .venv/bin/python

.PHONY: test lint typecheck pytest

test: lint typecheck pytest

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy rootline eval scripts app

pytest:
	$(PY) -m pytest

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
.PHONY: eval eval-dev

eval:
	$(PY) -m eval.run --suite all

eval-dev:
	$(PY) -m eval.run --suite all --split dev

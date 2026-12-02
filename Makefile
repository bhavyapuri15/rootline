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

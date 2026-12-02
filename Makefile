PY ?= .venv/bin/python

.PHONY: test lint typecheck pytest

test: lint typecheck pytest

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy rootline eval scripts app

pytest:
	$(PY) -m pytest

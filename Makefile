PY ?= python3

.PHONY: setup lint fmt typecheck test privacy check

setup:  ## create .venv and install dev tooling + hooks
	$(PY) -m venv .venv
	.venv/bin/pip install -q -e ".[dev]"
	.venv/bin/pre-commit install

lint:
	ruff check .
	ruff format --check .

fmt:
	ruff check --fix .
	ruff format .

typecheck:
	mypy

test:
	pytest --cov --cov-report=term-missing

privacy:
	vlm-distill-check-private

check: lint typecheck test privacy  ## everything CI runs

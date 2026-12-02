PY := .venv/bin/python

.PHONY: install lint fmt typecheck test cov eval eval-live sweep check run

install:
	python3 -m venv .venv && $(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

fmt:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

typecheck:
	.venv/bin/pyright

test:
	$(PY) -m pytest

cov:
	$(PY) -m pytest --cov --cov-report=term-missing

eval:
	$(PY) -m evals.run_eval --fixture

eval-live:
	$(PY) -m evals.run_eval --live

sweep:
	$(PY) -m evals.sweep

check: lint typecheck cov eval

run:
	DEMO=1 $(PY) -m uvicorn classifier.app:create_app --factory --port 8791 --reload

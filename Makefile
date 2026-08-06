.PHONY: install test verify-repro run bench lint clean

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

install:
	python3 -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -r requirements-serve.txt -r requirements-train.txt pytest==8.3.4

test:
	$(PY) -m pytest tests/ -v

DATA ?= tests/fixtures/train_medium.csv

verify-repro:
	rm -rf /tmp/raale_run_a /tmp/raale_run_b
	$(PY) -m src.train --data $(DATA) --out /tmp/raale_run_a
	$(PY) -m src.train --data $(DATA) --out /tmp/raale_run_b
	$(PY) scripts/diff_metrics.py /tmp/raale_run_a/metrics.json /tmp/raale_run_b/metrics.json --tol 1e-9

run:
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000

bench:
	$(PY) scripts/bench.py --url http://127.0.0.1:8000

lint:
	@grep -RniE "(api_key|secret|password)\s*=\s*['\"]" src/ ui/ 2>/dev/null && echo "FOUND HARDCODED SECRET" && exit 1 || echo "no hardcoded secrets found"
	@grep -RniE "latest|>=[0-9]" requirements-serve.txt requirements-train.txt && echo "FOUND UNPINNED DEPENDENCY" && exit 1 || echo "all dependencies pinned"

clean:
	rm -rf $(VENV) state app.db __pycache__ .pytest_cache
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} +

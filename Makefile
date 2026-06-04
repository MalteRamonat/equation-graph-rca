PYTHON  := python
CONFIG  := configs/three_tanks.yaml
RUN     := $(PYTHON) -m equation_graph_rca

.PHONY: install install-dev test lint type-check \
        run-nominal compute-sensitivities run-rca \
        generate-benchmark run-validation build-report run-all clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]" || pip install -e . && pip install -r requirements-dev.txt

test:
	pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

type-check:
	mypy src/

run-nominal:
	$(RUN) nominal --config $(CONFIG)

compute-sensitivities:
	$(RUN) sensitivity --config $(CONFIG)

run-rca:
	$(RUN) rca --config $(CONFIG)

generate-benchmark:
	$(RUN) benchmark --config $(CONFIG)

run-validation:
	$(RUN) validation --config $(CONFIG)

build-report:
	$(RUN) report --config $(CONFIG)

run-all:
	$(RUN) run-all --config $(CONFIG)

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true

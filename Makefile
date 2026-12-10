.PHONY: install train artifacts reference ensemble app api benchmark loadtest test test-js lint clean all help

PYTHON ?= python

all: install train

install:
	pip install -e ".[boosting,app,api,dev]"

train:
	$(PYTHON) src/solution.py

artifacts:
	$(PYTHON) src/export_artifacts.py

ensemble:
	jupyter nbconvert --to notebook --execute notebooks/02_stacked_ensemble.ipynb --output 02_stacked_ensemble.ipynb

app:
	streamlit run app/streamlit_app.py

api:
	uvicorn src.api:app --reload --port 8000

benchmark:
	$(PYTHON) src/benchmark.py

# Real HTTP load test against a running server: make loadtest URL=http://127.0.0.1:8000 USERS=10 REQUESTS=300
URL ?= http://127.0.0.1:8000
USERS ?= 10
REQUESTS ?= 300
loadtest:
	$(PYTHON) src/loadtest.py --url $(URL) --users $(USERS) --requests $(REQUESTS)

# Rebuild the serving-time drift reference after retraining
reference:
	$(PYTHON) src/build_reference.py

test-js:
	node --test tests/js/*.test.js

test:
	pytest -v
	$(PYTHON) tests/make_synth_and_check.py
	node --test tests/js/*.test.js

lint:
	ruff check src/ app/ tests/
	ruff format --check src/ app/ tests/
	mypy src/ app/streamlit_app.py tests/

clean:
	rm -f submission.csv
	rm -rf .pytest_cache .mypy_cache .ruff_cache build/ *.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} +
	find . -name "*.pyc" -delete

help:
	@echo "Available targets:"
	@echo "  install    - Install package with ML, API, dashboard, and dev extras"
	@echo "  train      - Run end-to-end GBDT pipeline -> submission.csv"
	@echo "  artifacts  - Train point/quantile models & export live serving artifacts"
	@echo "  ensemble   - Execute 5-model Ridge stacked-ensemble notebook"
	@echo "  app        - Launch Streamlit live telemetry dashboard (:8501)"
	@echo "  api        - Launch FastAPI inference microservice (:8000)"
	@echo "  benchmark  - Run p50/p95/p99 CPU latency & throughput benchmark"
	@echo "  test       - Run pytest suite + isolated synthetic smoke test"
	@echo "  lint       - Run ruff check, ruff format --check, and mypy"
	@echo "  clean      - Remove generated submission and tool caches (preserves data/)"

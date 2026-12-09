.PHONY: install train artifacts ensemble app api space benchmark test lint clean all help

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

space:
	deploy/hf-api/build_space.sh dist/hf-api

benchmark:
	$(PYTHON) src/benchmark.py

test:
	pytest -v
	$(PYTHON) tests/make_synth_and_check.py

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
	@echo "  space      - Assemble the Hugging Face Docker Space for the API (dist/hf-api)"
	@echo "  benchmark  - Run p50/p95/p99 CPU latency & throughput benchmark"
	@echo "  test       - Run pytest suite + isolated synthetic smoke test"
	@echo "  lint       - Run ruff check, ruff format --check, and mypy"
	@echo "  clean      - Remove generated submission and tool caches (preserves data/)"

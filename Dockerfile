FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir -e ".[boosting,app,api,dev]"

COPY app/ app/
COPY web/ web/
COPY .streamlit/ .streamlit/
COPY tests/ tests/

EXPOSE 8000 8501

CMD ["sh", "-c", "pytest -v && python tests/make_synth_and_check.py"]

# Hugging Face Space (Docker SDK) serving the FastAPI inference service and web console.
# Build context is assembled by deploy/hf-api/build_space.sh.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_URL=https://traffic-demand-prediction-simply-mihir.streamlit.app/ \
    CORS_ORIGINS=https://simply-mihir.github.io
WORKDIR /home/user/app

COPY --chown=user deploy/hf-api/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user src ./src
COPY --chown=user app/artifacts ./app/artifacts
COPY --chown=user web ./web

EXPOSE 7860
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7860"]

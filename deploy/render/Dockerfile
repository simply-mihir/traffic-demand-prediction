# Render web service: FastAPI inference API and the Corridor web console.
# Built from the repo root (see render.yaml).
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user.
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_URL=https://traffic-demand-prediction-simply-mihir.streamlit.app/ \
    CORS_ORIGINS=https://simply-mihir.github.io
WORKDIR /home/user/app

COPY --chown=user deploy/render/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user src ./src
COPY --chown=user app/artifacts ./app/artifacts
COPY --chown=user web ./web

EXPOSE 7860
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7860"]

# syntax=docker/dockerfile:1
# Stage 1: install deps. Stage 2: train the model INSIDE the build so the image is self-contained.
# Stage 3: slim runtime, non-root, healthcheck.
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM base AS trainer
COPY src ./src
COPY data ./data
RUN python -m churn.train --no-track --model-dir /app/models

FROM base AS runtime
COPY src ./src
COPY app ./app
COPY --from=trainer /app/models ./models
RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser /app/logs
USER appuser
ENV MODEL_PATH=/app/models/model.joblib LOG_PATH=/app/logs/predictions.jsonl
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

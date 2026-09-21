# Shared image for the API and the Celery workers.
# Build context is the repo root (it needs both project/ and templates/).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, for layer caching.
COPY project/requirements.txt /app/project/requirements.txt
RUN pip install --no-cache-dir -r /app/project/requirements.txt

# Application code + templates (the app keeps its on-disk layout: code under
# /app/project, templates/uploads/data one level up under /app).
COPY project/ /app/project/
COPY templates/ /app/templates/
COPY dataset/ /app/dataset/

# Runtime dirs (docker-compose also bind-mounts these).
RUN mkdir -p /app/uploads /app/data/output /app/dataset

WORKDIR /app/project
EXPOSE 8001

# Default process is the API; docker-compose overrides `command` for the worker.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]

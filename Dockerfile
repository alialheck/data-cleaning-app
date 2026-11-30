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

# Runtime dirs (docker-compose also bind-mounts these).  /run/sandbox seeds the
# socket volume, owned by the unprivileged user the sandbox runs as.
RUN mkdir -p /app/uploads /app/data/output /app/dataset /run/sandbox \
    && chown 65534:65534 /run/sandbox && chmod 700 /run/sandbox

WORKDIR /app/project
EXPOSE 8000

# Default process is the API; docker-compose overrides `command` for the worker.
ENV HTTPS_BIND=0.0.0.0
CMD ["python", "serve.py"]

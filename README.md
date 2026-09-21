# Data Cleaning App

Upload messy Excel/CSV data and get back a typed, 100%-clean dataset plus a
full audit trail. A Polars cleaning pipeline (dataset-agnostic, with optional
per-dataset presets) runs Pandera schema validation and writes cleaned,
audit, changelog, changes, and report files for every input.

## Ways to run a clean

| Flow | Endpoint | Use |
| --- | --- | --- |
| One file | `POST /upload` → `GET /profile/{f}` → `POST /clean/{f}` → `GET /download/{f}` | inspect the profile first |
| Many files, now | `POST /clean-batch` | files clean concurrently, one response back |
| Many files, background | `POST /jobs` → `GET /jobs/{id}` | Redis + Celery, one pipeline per file |

## Quick start

Just the API (no extra services needed — `/jobs` will 503 until Redis is up):

```bash
pip install -r project/requirements.txt
cd project
uvicorn main:app --reload --port 8001   # http://localhost:8001
```

Full stack with the async `/jobs` layer (Redis + API + Celery workers):

```bash
docker compose up --build
```

## Tests (no infra required)

```bash
cd project
python tests/test_e2e.py
python tests/test_jobs.py
python tests/test_normalize.py
```

See `project/` for the app code (FastAPI + Polars + Pandera + Celery) and
`templates/` for the upload UI.

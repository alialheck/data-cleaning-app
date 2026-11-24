# Data Cleaning App

Upload messy Excel/CSV data and get back a typed, 100%-clean dataset plus a
full audit trail. A Polars cleaning pipeline (dataset-agnostic, with optional
per-dataset presets) runs Pandera schema validation and writes cleaned,
audit, changelog, changes, and report files for every input.

## Ways to run a clean

| Flow | Endpoint | Use |
| --- | --- | --- |
| One file | `POST /upload` → `GET /api/profile/{f}` → `POST /clean/{f}` → `GET /download/{f}` | inspect the profile first |
| Many files, now | `POST /clean-batch` | files clean concurrently, one response back |
| Many files, background | `POST /jobs` → `GET /jobs/{id}` | Redis + Celery, one pipeline per file |

## Quick start

Just the API (no extra services needed — `/jobs` will 503 until Redis is up):

```bash
pip install -r project/requirements.txt
cd project
uvicorn main:app --reload --port 8002   # http://localhost:8002, this PC only
```

Full stack with the async `/jobs` layer (Redis + API + Celery workers):

```bash
docker compose up -d --build            # https://localhost:8443
```

The app makes its own HTTPS certificate, so browsers warn until it is trusted
(or set `TLS_CERT` / `TLS_KEY` to one from your organisation). To trust it, run
`docker compose cp api:/app/rules/tls/cert.pem amel-cert.crt` and import it into
"Trusted Root Certification Authorities". Only this PC can connect until
`BIND_ADDRESS=0.0.0.0` and `HTTPS_HOSTS` are set in `.env`.

## Accounts

Every page and endpoint needs a sign-in. Copy `.env.example` to `.env` and set
`ADMIN_USERNAME` / `ADMIN_PASSWORD`; that account approves access requests at
`/admin`. To change the admin password, edit `.env` and restart. Scripts sign in
with `POST /api/auth/login` and keep the cookie. Learned rules are admin-only.

Each account's uploads, results and jobs are private, in a folder of its own.
Uploads are limited to `MAX_UPLOAD_MB` (200) per request.

## Learned rules (local AI)

Issues the engine cannot handle (units, spelled-out numbers, foreign month names,
two-script categories) are queued for a local Ollama model
(`ollama pull gemma3`). It proposes parameters for a fixed set of rule kinds,
never code. Proposals are tested in a subprocess, then stored with versions in
SQLite (`RULES_DB`). Only reversible unit rules activate by themselves; the rest
wait at `/rules`. Approved rules run before profiling with no AI call.

Per-request options: `"ai_learning": "off" | "background" | "inline"` and
`"learned_rules": false`. Teach a fix with `POST /api/corrections`. Re-ask the AI
about values it had no answer for with `POST /api/rules/reconsider`.

## Tests (no infra required)

```bash
cd project
python tests/test_e2e.py
python tests/test_jobs.py
python tests/test_normalize.py
python tests/test_auth.py
python tests/test_learning.py          # add --live to use the real model
```

See `project/` for the app code (FastAPI + Polars + Pandera + Celery) and
`templates/` for the upload UI.

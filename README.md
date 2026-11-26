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
docker compose up -d --build            # http://localhost:8090
```

Only this PC can connect, over plain HTTP. To let other PCs connect, set
`BIND_ADDRESS=0.0.0.0`, `HTTPS=on` and `HTTPS_HOSTS` in `.env` so passwords are
encrypted. The app then makes its own certificate, and browsers warn until it is
trusted (or set `TLS_CERT` / `TLS_KEY` to one from your organisation). To trust it,
run `docker compose cp api:/app/rules/tls/cert.pem amel-cert.crt` and import it
into "Trusted Root Certification Authorities".

## Accounts

Every page and endpoint needs a sign-in. Copy `.env.example` to `.env` and set
`ADMIN_USERNAME` / `ADMIN_PASSWORD`; that account approves access requests at
`/admin`. To change the admin password, edit `.env` and restart. Scripts sign in
with `POST /api/auth/login` and keep the cookie.

Each account's uploads, results, jobs, history (`GET /api/history`), age ranges and
learned rules are private, in a folder of its own. Uploading a name twice keeps both
files. `GET /api/files` lists your files; `DELETE /api/files/{f}` removes one and its
results. The administrator cannot open other people's files.

## Learned rules (local AI)

Issues the engine cannot handle (units, spelled-out numbers, foreign month names,
two-script categories) are queued for a local Ollama model
(`ollama pull gemma3`). It proposes parameters for a fixed set of rule kinds,
never code. Proposals are tested in a subprocess, then stored with versions in
SQLite (`RULES_DB`). Only reversible unit rules activate by themselves; the rest
wait at `/rules`. Approved rules run before profiling with no AI call.

A rule belongs to the person whose file raised the question and changes only that
person's files. They can offer a generic rule to everyone; the administrator sees
the rule itself (not whose it is, nor the data) and decides. Corrections and rules
about one column always stay private.

Per-request options: `"ai_learning": "off" | "background" | "inline"` and
`"learned_rules": false`. Teach a fix with `POST /api/corrections`. Re-ask the AI
about values it had no answer for with `POST /api/rules/reconsider`.

## Load and limits

Cleaning runs in `HEAVY_PROCESSES` separate processes; everybody else waits their
turn (two at a time per person, large files one at a time), and a file that crashes
or needs too much memory ends only its own process. When the queue is full the
answer is `503` with `Retry-After`. Every limit is an environment variable, listed
in `project/app/config.py`. `GET /api/admin/health` shows the queues. Logs are JSON
lines without file names.

## Code

| Where | What |
| --- | --- |
| `project/main.py`, `serve.py`, `celery_app.py` | web app, HTTPS server, background workers |
| `project/app/routes/` | HTTP endpoints |
| `project/app/pipeline.py` | one file, start to end (web and workers) |
| `project/app/reader.py`, `storage.py` | reading files without altering values; private folders |
| `project/app/limits.py`, `workers.py`, `locks.py` | overload protection, worker processes |
| `project/app/auth.py`, `jobs.py`, `tasks.py` | accounts, job registry, Celery tasks |
| `project/app/etl/clean.py`, `etl/phases/` | the cleaning engine, phase by phase |
| `project/app/etl/rules.py`, `rule_store.py`, `learning.py` | learned rules |
| `templates/` | pages |

## Tests (no infrastructure needed)

```bash
cd project
pip install -r requirements-dev.txt
python -m pytest                     # everything; -m "not slow" for a quick run
python -m pytest -m live             # against the real Ollama model
```

`tests/load/locustfile.py` is the load test; it needs a separate copy of the app.

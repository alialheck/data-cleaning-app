# Audit, fixes and load test — November 2026

Commit `36fb62e` (before) compared with the working tree (after). Nothing is committed yet.

## 1. Bugs found and fixed

Each one was first reproduced on the old code (`hunt.py` probes: 32 of 37 failed before, 0 after) and now has a test in `project/tests/test_regressions.py`, `test_isolation.py`, `test_overload.py`, `test_normalize.py` or `test_learning.py`.

### Data integrity (results were wrong)
| Bug | Before | After |
|---|---|---|
| "Merge similar values" chained look-alikes | 122 Lebanese towns → 15 values (almost all became "Barelias") | only clear spelling variants of one canonical value merge (Bayrut/بيروت → Beirut); the rest go to review |
| Numbers inside labels ignored | "Zone 1…Zone 5" → "Zone 1", even without the option | numbers must match exactly |
| Numeric codes merged by fuzzy matching | "00012" ≈ "00013" | codes never merge |
| Leading zeros dropped on reading | phone `03123456` → `3123456` | kept as text |
| Long numbers | 25-digit codes crashed the clean; >15 digits rounded | kept exactly |
| Decimal commas | `3,5` → 35 | 3.5; mixed styles left untouched |
| Missing identifiers invented | missing id filled with the median or with **another person's id**; missing phone invented | "Unknown" |
| `role: ignore` columns | still filled | left alone |
| Re-cleaning a cleaned file | failed (row_id / flag_ columns) | old columns kept under new names |
| Existing `age_group` column | overwritten | new column gets a free name |
| Rows with extra fields | values silently cut | warning shown |
| UTF-16 CSV (Excel "Unicode text") | unreadable | read |
| Other Excel sheets | silently ignored | warning shown |
| Results not repeatable | ties broken at random | deterministic |
| Blanks filled into identical rows | whole clean aborted | allowed |
| `fill_missing: false` | aborted | works |
| Some money columns ("$0,100") | aborted | stay text |
| All-empty tables | crashed | cleaned |
| `.xls` input | result written as .xlsx bytes named .xls; mislabelled files refused | real `.xlsx`; read by content |

### Privacy and security
| Bug | After |
|---|---|
| One user's learned rules and corrections changed everyone's data | rules, decisions, questions, history are per account; sharing needs the owner to offer and the admin to approve, anonymised |
| One user's age-range file changed everyone's results | per account |
| Uploads with the same name overwrote each other; same-stem csv/xlsx shared reports | both kept ("data (2).csv") |
| Unsafe file names (CON.csv, right-to-left override, hidden, ":") | made safe |
| No content-security-policy | added, plus other headers |
| Engine options from requests could take callables / wrong types (500s) or raise cost limits (hang) | validated; limits can only be lowered |
| `python-multipart` 0.0.27 had 4 published vulnerabilities; starlette unpinned | 0.0.32 / starlette 1.8.0 pinned (OSV: no known issues) |

### Concurrency and reliability
| Bug | After |
|---|---|
| 40 successful sign-ins in 15 min from one address (= everyone behind Docker) locked everybody out | only wrong guesses count |
| Cleaning ran in up to 40 threads fighting over Python's lock: slower together than one alone | 6 worker processes, fair queue (2 per person, large files one at a time), 503 + Retry-After when full |
| A crash / out-of-memory / hang took the API down | ends only its own worker process; request gets 507/504 |
| Redis down froze the whole app (blocking calls on the event loop, no timeouts) | 503 in ≤4 s; one-by-one cleaning goes on |
| `/jobs` had no file-count limit; failed publish left orphan jobs | limited; undone |
| A file that kills Celery workers was retried forever | 2 attempts, then failed with a message |
| Killed worker's files waited 1 hour | 15 minutes |
| AI: one call per process at once (up to 9 on one GPU); outages cost a timeout per file; same question re-asked | 1 call at a time across all processes; 60 s pause after an outage; answers cached |
| SQLite "database is locked" under parallel first use | WAL + guarded setup |
| Outputs could be half-written while being downloaded | atomic writes, one run per file at a time |
| No upload idle timeout, no global in-flight limit, no disk quota | added (60 s, 2 GB, 5 GB/user, free-space floor) |
| Merge option: 800 values = 63 s, 5,000 ≈ 40 min | 5,000 = 7 s, identical results (1,440 comparisons) |

## 2. Files

- **Removed:** `project/app/io.py` (split up), `project/tests/demo_parallel.py` (superseded, broken), `project/control/`.
- **Split:** `project/app/etl/clean.py` (3,300 lines) → `clean.py`, `options.py`, `values.py`, `dates.py`, `roles.py`, `run.py`, `selfcheck.py`, `phases/` (8 files). Verified byte-identical on 182 dataset × option combinations before behaviour fixes. `main.py` (712 lines) → `main.py` + `app/routes/` (4 files).
- **New:** `config.py` (every limit), `reader.py`, `storage.py`, `pipeline.py`, `limits.py`, `workers.py`, `locks.py`, `logs.py` (JSON logs without file names), `sqlite.py`, `tests/conftest.py`, 3 new test files, `tests/load/`, `pyproject.toml`.
- **Modified:** auth, jobs, tasks, celery_app, rule_store, learning, ai_verify, normalize, fuzzy, rules, profile, schema, serve, templates (warnings, sharing UI), docker-compose (limits, health check, Redis memory cap), requirements, README.

## 3. Tests

272 pass, 1 live-model test deselected (`python -m pytest`): unit, integration, end-to-end, isolation (every route with another person's names), concurrency, overload, failure injection, regressions. Live containers (`chaos.py`): 14 of 14 checks pass after the fixes (500 sign-ins at once, 60 identical uploads, 150 stalled uploads, out-of-memory file, Redis stop, worker kill, deadly file, AI hang/down, API restart).

## 4. Load (same PC, same conditions, isolated stack: API 1.5 GB, worker 1.2 GB)

Each user: open page, upload a 1,000-row Arabic/English CSV, profile, clean, download; 1–3 s pauses. 0 failed requests and 0 mixed-up files in every run, old and new.

| Users | Old: req/s | Old: p95 | Old: clean p95 | New: req/s | New: p95 | New: clean p95 |
|---|---|---|---|---|---|---|
| 10 | 8.0 | 0.37 s | 0.59 s | 8.0 | 0.26 s | 0.33 s |
| 50 | 26.7 | 2.7 s | 3.5 s | 37.9 | 0.32 s | 0.85 s |
| 100 | 27.5 | 5.4 s | 6.5 s | 61.9 | 0.83 s | 1.0 s |
| 500 | 28.6 | 28 s | 27 s | stopped: PC out of memory | | |

Big file (1.85 M rows, 191 MB): old 16 s / 2.4 GB, new 35 s / 2.2 GB (fewer threads per file, so many files can run at once).

A later re-run with only ~220 MB of free RAM on the PC was much slower for the new version and is not used for comparison.

**Verified capacity on this PC: 100 people working at once** (p95 under 1 s, no failures). 500 at once needs more memory than this PC had free; beyond what a process can take, requests get a polite 503, never a crash.

## 5. Remaining limitations and recommendations

- Run it on a server with ≥ 8 GB free for the app (`API_MEMORY`, `HEAVY_PROCESSES`); then re-run `tests/load` to set the numbers.
- Behind Docker every client has one address: sign-in limits are per address (raised in compose).
- No automatic file retention yet; users can delete with `DELETE /api/files/{f}` (no button yet).
- Containers run as root; the self-made HTTPS certificate must be trusted by each PC.
- The production stack on port 8443 still runs the previous version until `docker compose up -d --build`.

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
- Containers run as root.
- The app serves plain HTTP on this PC (http://localhost:8090); set `HTTPS=on` before other PCs connect.

## 6. Second review: detection (population table)

An outside review of one real file (population by year × age group × municipality, 1,584 rows) reported 1,467 near-duplicates and 90 outliers. The data showed that both were wrong:

- **Near-duplicates.** Year, age group and municipality together are unique, and every combination is present (11 × 18 × 8 = 1,584). The old rule ("equal on all but one of the 4 columns") therefore matched neighbouring cells. 1,440 rows differed only by year: 2016–2019 are an exact copy of 2015, and 2021–2024 of 2020. 48 rows had equal counts by chance, mostly 0.
- **Outliers.** All 90 were Doha and Al Rayyan, the two biggest municipalities. One fence was drawn over all rows of a very skewed column (skew 3.3).

| Problem | Cause | Change (`app/etl/shape.py`, `app/etl/phases/detect.py`) |
|---|---|---|
| Neighbouring cells of a table called near-duplicates | no idea of the table's structure | the table type is now recognised: a unique set of 2–4 dimension columns covering ≥ 50% of combinations. In a table of totals, only the same cell given twice is a near-duplicate |
| Copied years reported as 1,467 "near-duplicates" | as above | reported as *periods copied from an earlier period* (`flag_repeats_earlier_period`, `report.repeated_periods`), only when ≥ 50% of a period's cells are copies, and on the later period only |
| Big towns called outliers | raw IQR on skewed counts | log scale when a non-negative column has skew > 2; zeros never flagged by that test. Tables of totals: also a 10× jump against the same cell's other years (`flag_jump_*`) |
| Two people with the same answers called near-duplicates | any single differing column accepted | differing free text (names) must be spellings of each other; a different year / month is a recurring record, not a duplicate; record tables with < 3 columns are not scanned |
| Two common, different places (Al Rayyan ×198 / Al Dayyan ×198) offered for review with "0.95" | similarity score shown, frequency ignored for the review list | not offered (they were already never merged) |
| Gender added from a column named "النوع" (type) or an age that is not in years | column chosen by name only | skipped unless ≥ 60% of values read as female / male and ≥ 95% of ages are 0–120 |

**Results on that file:** near-duplicates 1,467 → 0, outliers 90 → 0, values changed 0 → 0. Eight years are reported as copies (2016–2019 of 2015, 2021–2024 of 2020). 24 cells are flagged as jumps: Al Sheehaniya has 0 people in every age group in 2014 but thousands later, and Doha 80+ is 0 in 2014. These are real gaps in the 2014 figures.

**Other uploaded files (old → new):** Book1 near-duplicates 24 → 0 (a 2-column answer/score list); survey near-duplicates 4 → 2 (kept "زينب نزال" / "زينب حسين نزال", dropped two different people with the same answers). Values changed, cleaning time and review lists are unchanged on every file.

**Tests:** `tests/test_detection.py` has 17 cases with known answers: grid detection, copied years, a ×100 typo, the same cell twice, a short list of people, names, recurring records, skewed counts with zeros, symmetric data, gender guards, value merging, and cleaning twice. Accuracy is only claimed for these constructed cases; there is no labelled real-world set.

**Not changed (checked):**
- gender comes only from the recorded value, never from names;
- the AI is only asked about medium-confidence spellings, and its answers are cached;
- learned rules are per account and need approval to share;
- exact duplicates are the only rows removed.

## 7. Self-learning lifecycle (rule synthesis, sandbox, registry)

### What already existed (audited, reused)
| Requirement | Existing implementation |
|---|---|
| Rules as data, not code | `rules.py`: 5 whitelisted kinds compiled to Polars; nothing the model writes is executed |
| Library and engine before AI | `decisions` (every value judged once), reference tables, answer cache, `active_rules` |
| Deterministic first, then re-check | learned rules run in phase 2.2b; the pipeline's self-check; a run that only fails with rules is re-run without them and the rules are blamed |
| Tests before storing | `run_rule_tests` in a separate process: whitelist, rows/nulls kept, other columns untouched, idempotent, unrelated text untouched, full-pipeline self-check |
| Versions, rollback, statistics | `rule_store.py`: versions, rollback as a new version, successes / failures / corrections, audit log, auto-suspend |
| No duplicates, conflicts, poisoning, leakage | one rule per (owner, kind, scope); chain/cycle check; own rule wins over a shared one; private per account; sharing needs the owner's offer and the admin's approval, anonymised |
| Learning from people | corrections, rejections and edits lower or replace rules |
| Pandera | advisory schema of the cleaned output |

### What was missing, and what was built
| Gap | Now |
|---|---|
| No path for problems outside the 5 kinds | new kind `number_format`. It covers numbers the engine cannot read: in a column that mixes "12.5" and "12,5", the comma values used to become blanks and were then **filled with the column mean** (a confirmed data-loss bug). |
| Declarative rules only per kind | `operations.py`: 6 trusted operations (Polars, Rust regex with no backtracking) that the AI composes into a rule; Pydantic model `NumberFormatSpec` |
| AI-written code, with isolation | `codecheck.py`: allow-list static check. `sandbox` container: no network, no app environment, read-only files, uid 65534, no capabilities, `no-new-privileges`, 64 processes, 512 MB, 1 CPU, sees only the socket volume. The child process gets an empty environment, allowed built-ins only, and limits on memory, CPU, file size, open files and processes. Code never runs in the app's own processes. |
| Weak validation | `synthesis.evaluate` runs about 15 tests. They are fixed code: a proposal can pass them but never change them. |
| No retries with feedback | the failed tests and mismatches go back to the model; `AI_FIX_ATTEMPTS` (2) per stage, then a value list from the agreed answers, then stop. The question is not asked again (`decisions`). |
| Lifecycle states | candidate → testing → approved → active → deprecated, or rejected; quarantined rules. Rejected candidates are stored with their test results. Existing kinds use the same lifecycle. |
| Registry fields | added per version: `tests`, `applicability` (scope, types, pre- and postconditions); per rule: `quarantined`, `last_used`. Existing databases are migrated on first open. |
| Approval for high risk | AI code: administrator only, on a separate list that does not show whose data it came from |
| Anonymised AI requests | the digits 1–9 go through a per-issue permutation. The model sees the shape of a number, never the number. Personal and identifier columns were already excluded. |
| Provider choice | `AI_PROVIDER=openrouter` exists, but refuses to run without `AI_ALLOW_CLOUD=yes`, a key and a model. Ollama stays the default. |
| Pandera | added a business-key uniqueness check (year × age × place) |
| Dashboard | `/rules`: states, test results, code view, failed and quarantined rules, AI requests, answers reused, AI time, reuse counts, rollback |
| Report | `report.learning`: rules applied and why, skipped rules, issues found, what was queued, what was learned now, what is unresolved |

### The tests every candidate must pass (`number_format`)
1. Schema (Pydantic).
2. Static analysis (code only).
3. Independent expectations: at least 2 values on which the model's two answers agreed.
4. Isolated execution.
5. Expected outputs.
6. Regression: earlier versions' proven examples.
7. **New values of the same shape** (generalisation).
8. Contract: other values are returned unchanged (code only).
9. Properties: valid numbers are kept, text is left alone, it never fails.
10. It fixes the problem values.
11. Idempotent.
12. Performance: about 2,300 values (3 s for operations, 12 s for code).
13. Pandera integrity on a frame.
14. The full pipeline's self-check.

At run time a result is also used only where it has the original digits and sign.

### Evidence
- `tests/test_synthesis.py`: 29 tests with a scripted model:
  - the whole lifecycle;
  - feedback and retries;
  - code in the sandbox;
  - memorising code rejected;
  - regression;
  - anonymisation;
  - 12 escape attempts against the static check;
  - runaway code;
  - no sandbox: rules skipped, not blamed;
  - every state;
  - provider permission;
  - administrator-only review via HTTP;
  - isolation between users.
- **Containers (checked by hand):**
  - The sandbox runs as uid 65534.
  - Ollama, Redis and the internet are unreachable.
  - No databases, uploads or app secrets are visible.
  - `/app` and `/etc` are read-only.
  - A memory bomb ends as a MemoryError.
  - With the static check bypassed, the child still cannot open files, import or fork.
- **Real model (gemma3, throwaway library):**
  - First try: a passing declarative rule (`decimal_comma`) in 3 AI requests and 22 s. It correctly left out two values whose answers did not agree.
  - Code path, forced: on its second try, gemma3 wrote a lookup table of the test values, and it **passed every test**. This gap was found here; the generalisation test was added and closes it (test `test_code_that_only_memorised_the_examples_is_rejected`).
  - After the fix: both of its functions were rejected (one dropped the decimal comma, one returned a number instead of text), and the agreed answers became a value list waiting for review.

### Limits
- Only numbers have a code path. Dates and categories still learn through their declarative kinds.
- The model used here (gemma3, 4B) writes usable code rarely. In practice most results will be trusted operations or value lists, which is the safer outcome.
- Anonymising digits hides amounts, not category words. Category values are sent as they are, as before.
- The sandbox's walls (network, user, read-only, limits) were checked on Docker Desktop. Seccomp is Docker's default profile, not a custom one.
- Activating a code rule needs a person. There is no automatic promotion of code.

## 8. PostgreSQL, caching and large-file storage

### 8.1 Starting point
| Area | What existed | Weakness found |
|---|---|---|
| Database | Two SQLite files (accounts, rule library), raw SQL, WAL, `BEGIN IMMEDIATE` | **Concurrent reads of the rule list collapsed: 1.9 ms alone, but 10 per second (1.5 s each) with 16 at once.** No migrations, no row-level isolation in the database itself (only `WHERE owner = ?` in code), JSON stored as text. |
| History | `runs`, `audit` | No dataset registry, no per-rule execution record, no run duration, AI calls only in the audit log |
| Caching | AI answers persisted (`answers`); a 60 s disk-usage cache | No cache for rules, profiles or results; **one Redis, for broker and job store, with `noeviction`**, which is right for tasks but leaves no room for a cache |
| Files | The original upload is kept; outputs written atomically; per-account folders and quota | Each upload is parsed 3 times (upload check, profile, clean); a repeated clean recomputes everything |

### 8.2 What was built
- **`app/db.py`**: one transaction function for both backends.
  - Pooled engines: PostgreSQL uses 2–3 connections per process plus 3–4 overflow, pre-ping, recycling, and 15 s statement and 10 s lock timeouts.
  - Writers of each area are serialised, as SQLite did before: a transaction advisory lock on PostgreSQL.
  - Each transaction says whose data it is for (`app.owner`).
  - The few dialect differences are wrapped: JSONB, `->>`, rowid, NUL characters.
  - The tested queries in `rule_store.py` and `auth.py` were ported rather than rewritten. New code (datasets) uses the ORM.
- **`app/models.py`**: SQLAlchemy ORM models, the single description of the schema.
- **Migrations** (`migrations/`, Alembic):
  - 0001 is the existing schema.
  - 0002 adds datasets, rule executions, AI requests, library stamps, run metrics and row-level security.
  - 0003 makes library stamps 64-bit.
  - A test checks that the migrated schema equals the models (no drift).
- **`app/dbmigrate.py`**: `upgrade` (as the owner role, then grants the app role rows only), `downgrade`, `copy-sqlite`, `verify`.
- **`app/cache.py`**:
  - L1 in memory: a bounded LRU with TTL, limited by entries and by bytes.
  - L2 Redis: a **separate `cache` service** with `allkeys-lru` and 128 MB, never the broker.
  - Keys always include the owner, and are SHA-256 hashes of everything the value depends on.
  - Values are JSON + zlib + HMAC: unsigned entries are ignored, and pickle is never used.
  - Single-flight (an in-process lock plus a Redis lock); Redis trouble skips the cache for 30 s.
  - Hit and miss counts per kind, in `/api/admin/health`.
- **Cached:**
  - the rule list, keyed by the owner's library stamp, which every rule change bumps;
  - profiles, keyed by file fingerprint and engine-code hash;
  - whole cleaning results, keyed by fingerprint, options, library stamp, engine-code hash and file name, and only reused while the output files are byte-for-byte the ones written.

  The other items on the request's list (column classifications, fuzzy and gender results, validation) are parts of a profile or a clean, so they are covered by those two entries; caching each on its own would cost more than recomputing it.
- **`app/datasets.py`**:
  - Every upload is registered: owner, name, size, SHA-256, rows, columns, column types. Rows themselves never go into the database.
  - **Excel uploads are parsed once and kept as Parquet** (per account, per fingerprint, `PARQUET_MAX_MB` per account, oldest removed first, removed with the last upload that uses it). CSV is read directly; see 8.5 for why.
- `runs` now records the dataset, the duration and whether the result came from the cache. `rule_executions` records which rule version changed how many cells in which run. `ai_requests` holds every AI call or reused answer.

### 8.3 Entity relationships
```mermaid
erDiagram
    users ||--o{ sessions : "signs in"
    rules ||--o{ versions : "has"
    rules ||--o{ shares : "offered as"
    rules ||--o{ rule_executions : "applied in"
    datasets ||--o{ runs : "cleaned in"
    runs ||--o{ rule_executions : "used"
    users { int id PK  text username UK  text folder UK  text role  text status }
    rules { int id PK  text owner  text kind  text scope  int active_version  int quarantined }
    versions { int rule_id PK,FK  int version PK  text status  jsonb spec  jsonb evidence  jsonb tests  jsonb applicability }
    datasets { int id PK  text owner  text stored_name  text fingerprint  bigint bytes  jsonb schema }
    runs { int id PK  text owner  int dataset_id FK  float seconds  int cached }
    rule_executions { int id PK  int run_id FK  int rule_id FK  int cells }
    issues { int id PK  text owner  text fingerprint  jsonb payload  text status }
    decisions { text owner PK  text kind PK  text scope PK  text value PK  text decision }
    ai_requests { int id PK  text owner  text kind  float seconds  int cached }
    library_stamps { text owner PK  bigint stamp }
```
Not drawn: `attempts`, `served`, `answers`, `audit` (no relationships).

**Row-level security:** the owner-scoped tables, plus `versions`, `shares` and `rule_executions` through their rule:
- A user reads their own rows and the shared library, and writes only their own rows.
- `*` is the system (learner, administrator).
- An unset owner writes nothing.

### 8.4 Migration and rollback (done on this PC, 30 Nov 2026)
1. Backed up `rules.db` and `auth.db` to `data/sqlite-backup-2026-11-30/` (git-ignored).
2. Stopped the api and worker containers, so nothing wrote to SQLite during the copy.
3. Ran `docker compose run --rm migrate` to bring the schema to 0003.
4. Copied in one transaction, checking every table's row count and checksum before committing: `docker compose run --rm migrate python -m app.dbmigrate copy-sqlite --rules /app/rules/rules.db --auth /app/rules/auth.db`.
5. Ran `... verify ...` independently afterwards. All 12 tables were the same: 1 account, 4 sessions, 1 attempt, 6 runs; the rule tables were empty.

**Rollback** (the SQLite files were never written to by the copy):
- **Back to SQLite:** remove the `DATABASE_URL` line from `docker-compose.yml` and run `docker compose up -d`.
- **Schema only:** `docker compose run --rm migrate python -m app.dbmigrate downgrade 0002` (or `0001` / `base`).
- **Redo the copy:** `copy-sqlite ... --replace`.

### 8.5 Measurements
Same PC, inside the api container, each size in a fresh process. "Before" is SQLite without caches; "after" is PostgreSQL with the caches. CSV of 10 columns with Arabic and English text; flow = upload check + profile + clean, then the same clean again.

| Rows (MB) | Before: flow / clean / clean again / peak RSS | After: flow / clean / clean again / peak RSS |
|---|---|---|
| 10k (0.7) | 2.50 s / 1.69 / 0.60 / 139 MB | 0.73 s / 0.36 / **0.01** / 176 MB |
| 100k (7.4) | 2.56 s / 2.17 / 1.68 / 299 MB | 1.83 s / 1.24 / **0.01** / 332 MB |
| 500k (38) | 6.48 s / 5.35 / 9.02 / 933 MB | 5.89 s / 4.54 / **0.12** / 976 MB |
| 1M (75) | 17.18 s / 15.19 / 11.37 / 1648 MB | 12.59 s / 10.15 / **0.11** / 1601 MB |

- **Repeating a clean** is now between 60× and 100× faster.
- **First-pass times are within the noise.** An earlier "after" run of the same code took 16.41 s for the 1M clean, so no first-pass speed-up is claimed.
- **Profiling a 1M-row file got slower:** 1.55 s → 1.91 s, from fingerprinting and registering it.
- **Peak memory is unchanged.**

**Reading files** (100,000 rows):

| Format | Read time |
|---|---|
| Excel | 0.63 s |
| Parquet copy | 0.01 s |
| CSV | 0.04 s |

So Parquet copies are kept for Excel only. An earlier version that also copied CSVs made the 500k and 1M flows slower by 0.4–1.3 s.

**Database latency:**

| | Before (SQLite) | After (PostgreSQL) | After, via the cache |
|---|---|---|---|
| Rule list of 200 rules, 1 user | 1.86 ms | 3.53 ms | 0.82 ms |
| Same, 16 users at once | **10 ops/s** | 279 ops/s | **693 ops/s** |
| Session lookup, 1 user | 0.32 ms | 0.68 ms | — |
| Session lookup, 16 users at once | 810 ops/s | 701 ops/s | — |
| Rule write, 1 user | 8.4 ms | 24 ms | — |
| Rule write, 16 users at once | 611 ops/s | 190 ops/s | — |

PostgreSQL costs a network round-trip on every query, so it is slower than SQLite for one user at a time and for writes. Writes are rare: rules change seldom, and there is one run record per clean. With many readers at once it is far faster.

### 8.6 Tests
- The whole suite runs on **both** backends. On PostgreSQL it connects as the restricted app role, so row-level security is exercised.
- `test_database.py`: no schema drift (both backends), downgrade and upgrade keep the data, the copy keeps every row and leaves the SQLite files byte-identical, a mismatching copy writes nothing, ids continue after a copy, row-level security (reads, writes, the shared library, no owner, no DDL), every issue claimed exactly once by 12 threads, 40 threads on a pool of 3.
- `test_cache.py`: L1 limits and expiry, per-account keys, survival across processes, forged entries refused, a stampede computed once, Redis down, the rule list invalidated by stamp, Parquet identical to the parsed file, an Excel upload parsed once, deduplication and deletion, the size limit, CSV read directly, result reuse and every reason it must not happen, stats, the engine-code hash.
- **Final runs:**

  | Backend | Passed | Failed | Skipped |
  |---|---|---|---|
  | PostgreSQL | 337 | 0 | 3 (SQLite-file tests) |
  | SQLite | 335 | 1 | 4 |

  The one SQLite failure is `test_worker_processes_survive_crashes_hangs_and_errors`. It uses no database or cache and gives a process start-up 3 s; it failed once under full load and passed twice when run alone. It is timing-sensitive, not caused by this change.

### 8.7 Bugs found while building this (all fixed and tested)
- **Unset owner = shared library.** After a transaction, PostgreSQL reports an unset setting as `''`, the shared library's own owner value. A connection that never said whom it was for could have written to the shared library. Fixed with `NULLIF`, and only the system writes shared rules.
- **Stale rule lists after a reset.** Library stamps were counters starting at 1, so a reset or restored database could repeat a stamp and get another state's cached rules. They are now microsecond timestamps that only grow, and the copy stamps every owner.
- **NUL characters in data** (from a binary file's column names) broke inserts on PostgreSQL. They are replaced on the way in.
- **Many threads opening a new SQLite file** saw "unable to open database file" on Windows. The open is now retried.

### 8.8 Security and integrity
- Database roles:

  | Role | Rights | Used for |
  |---|---|---|
  | superuser | everything | creating the database only |
  | `cleaner_owner` | owns the tables | migrations only |
  | `cleaner_app` | rows only: no DDL, no writes to `alembic_version`, subject to row-level security | the app |

- Passwords and the cache key are in the git-ignored `.env`. PostgreSQL and both Redis instances publish no ports.
- All SQL uses bound parameters. The only identifiers formatted into SQL are fixed table names and checked JSON keys.
- No cache entry crosses accounts, and only signed JSON is accepted.
- Prompt injection, the sandbox and the AI rules are unchanged from section 7.

### 8.9 Limits and recommendations
- The engine itself still loads a whole file into memory: 1.6 GB peak for 1M rows. Streaming it would mean rewriting every phase and was not done. The upload size limit (200 MB) bounds this.
- The PostgreSQL test database ran in a separate local container (`dc-pgtest`). It can be removed with `docker rm -f dc-pgtest`.
- Backups of `pg-data` are not automated. Suggested: `docker compose exec postgres pg_dump -U cleaner_admin cleaner > backup.sql`, on a schedule.
- Stamps rely on the clock not going backwards.

### 8.10 Running it
- **Docker (PostgreSQL):** set `POSTGRES_PASSWORD`, `OWNER_DB_PASSWORD`, `APP_DB_PASSWORD` and `CACHE_SECRET` in `.env`, then run `docker compose up -d --build`. The migration runs first, by itself.
- **Development and tests (SQLite):** leave `DATABASE_URL` unset and run `python -m pytest`.
- **Tests on PostgreSQL:** set `TEST_DATABASE_URL` (app role) and `TEST_DATABASE_OWNER_URL` (owner role). The database name must end in `_test`; it is wiped at the start of every run.

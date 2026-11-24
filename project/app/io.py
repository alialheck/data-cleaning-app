"""Shared filesystem + pipeline plumbing used by BOTH the HTTP layer
(``main.py``) and the Celery worker (``app/tasks.py``).

Keeping it here means the synchronous ``POST /clean/{filename}`` route and the
asynchronous ``pipeline.run_file`` Celery task execute the *identical* code
path:

    read  ->  detect ruleset  ->  clean (polars)  ->  validate (pandera, inside
    ``clean_dataset``)  ->  write the five output files

Directories are env-overridable (``UPLOAD_DIR`` / ``OUTPUT_DIR``) so the API and
the worker containers can share one bind mount.
"""

import json
import logging
import os
import re
import zipfile
from pathlib import Path
from typing import NamedTuple

import polars as pl

from app.etl import learning, rule_store
from app.etl.clean import PipelineError, clean_dataset
from app.etl.rulesets import detect_ruleset, merge_options
from app.limits import MAX_UPLOAD_BYTES, MAX_UPLOAD_MB


# ``project/app/io.py`` -> parents[2] == the repo root that holds
# ``templates/`` / ``uploads/`` / ``data/`` (matches main.py's old BASE_DIR).
BASE_DIR = Path(__file__).resolve().parents[2]

ALLOWED_EXTENSIONS = [".csv", ".xlsx", ".xls"]
PREVIEW_ROWS = 100

UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR") or (BASE_DIR / "uploads")).resolve()
OUTPUT_DIR = Path(
    os.environ.get("OUTPUT_DIR") or (BASE_DIR / "data" / "output")
).resolve()
# holds the age-range reference text file(s) for the "Age grouping" option
DATASET_DIR = Path(os.environ.get("DATASET_DIR") or (BASE_DIR / "dataset")).resolve()

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)


class Workspace(NamedTuple):
    """One account's private files."""
    folder: str
    uploads: Path
    outputs: Path


_FOLDER = re.compile(r"[0-9a-f]{16}")


def workspace(folder):
    """The (created) private directories of an account's folder id."""
    if not isinstance(folder, str) or not _FOLDER.fullmatch(folder):
        raise ValueError("invalid folder")
    ws = Workspace(folder, UPLOAD_DIR / folder, OUTPUT_DIR / folder)
    ws.uploads.mkdir(parents=True, exist_ok=True)
    ws.outputs.mkdir(parents=True, exist_ok=True)
    return ws


def resolve_age_group_option(options):
    """Turn the UI's derived-column requests into the engine's option keys,
    resolving anything that depends on ``DATASET_DIR`` (never hard-coded).

    Age grouping:

    * ``{"age_grouping": true}``          -> bin every row against ALL ranges
    * ``{"age_group_range": "<label>"}``  -> only that one range (back-compat)

    A pass-through when neither age-grouping key is present.
    """
    if not options or not (options.get("age_grouping")
                           or options.get("age_group_range")):
        return options
    from app.groups import find_range, load_ranges

    options = dict(options)
    one = options.pop("age_group_range", None)
    options.pop("age_grouping", None)
    if one:
        rng = find_range(DATASET_DIR, one)
        if rng is None:
            raise ValueError(
                f"Unknown age range {one!r}. Choose one from the reference file."
            )
        ranges = [rng]
    else:
        ranges = load_ranges(DATASET_DIR)
        if not ranges:
            raise ValueError(
                "Age grouping is on but no reference file with age ranges "
                "was found. Upload one via POST /groups/reference."
            )
    options["age_groups"] = ranges
    return options


def secure_name(filename):
    """Reduce a client-supplied filename to a bare name with no path parts."""
    if not filename:
        return None

    name = os.path.basename(filename.replace("\\", "/").strip())

    if not name or name in {".", ".."}:
        return None

    return name


def safe_path(directory, filename):
    """Resolve `filename` inside `directory`, or return None if it escapes."""
    name = secure_name(filename)
    if name is None:
        return None

    directory = Path(directory).resolve()
    target = (directory / name).resolve()

    if target.parent != directory:
        return None

    return target


_CSV_DELIMITERS = ",;\t|"


def _decode_csv_bytes(raw):
    """Return the CSV as UTF-8 bytes, transcoding from a legacy Windows
    encoding if the file is not UTF-8 (polars only reads UTF-8).

    Arabic Excel exports are cp1256; Western ones cp1252.  Both decode almost
    any byte string, so pick cp1256 when most of its non-ASCII output is
    Arabic script, else cp1252, with latin-1 (never fails) as the floor.
    """
    try:
        raw.decode("utf-8")
        return raw
    except UnicodeDecodeError:
        pass
    try:
        arabic = raw.decode("cp1256")
        non_ascii = [ch for ch in arabic if ord(ch) > 127]
        if non_ascii and sum(
            "؀" <= ch <= "ۿ" for ch in non_ascii
        ) / len(non_ascii) > 0.6:
            return arabic.encode("utf-8")
    except UnicodeDecodeError:
        pass
    for enc in ("cp1252", "latin-1"):
        try:
            return raw.decode(enc).encode("utf-8")
        except UnicodeDecodeError:
            continue
    return raw  # unreachable: latin-1 accepts every byte


def _sniff_delimiter(data):
    """Pick the delimiter from the header line: the candidate that appears
    most often (comma on a tie or when none appear)."""
    head = data[:65536].decode("utf-8", errors="ignore").lstrip("﻿")
    first_line = head.splitlines()[0] if head else ""
    counts = {d: first_line.count(d) for d in _CSV_DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > counts[","] else ","


class FileTooLarge(ValueError):
    """The file is small on disk but too large once opened."""


# a workbook is a zip: a few MB can expand to many GB
MAX_EXPANDED_BYTES = 5 * MAX_UPLOAD_BYTES


def _check_expanded_size(file_location):
    try:
        with zipfile.ZipFile(file_location) as z:
            expanded = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile:
        return                              # legacy .xls, or the reader reports it
    if expanded > MAX_EXPANDED_BYTES:
        raise FileTooLarge(
            f"This workbook is too large once opened (over {5 * MAX_UPLOAD_MB} MB).")


def read_dataset(file_location):
    if os.path.splitext(str(file_location))[1].lower() == ".csv":
        data = _decode_csv_bytes(Path(file_location).read_bytes())
        kwargs = dict(
            separator=_sniff_delimiter(data),
            truncate_ragged_lines=True,
        )
        try:
            return pl.read_csv(data, infer_schema_length=None, **kwargs)
        except pl.exceptions.ComputeError:
            # Type inference tripped on a value polars can't parse for the
            # guessed dtype (e.g. Arabic-Indic digits "٢٥" in an int column).
            # Read everything as text; the cleaning pipeline types columns.
            return pl.read_csv(data, infer_schema=False, **kwargs)
    _check_expanded_size(file_location)
    return pl.read_excel(file_location, infer_schema_length=None)


def _empty_changelog_frame():
    return pl.DataFrame(
        schema={
            "step": pl.String, "rule": pl.String, "action": pl.String,
            "column": pl.String, "rows_affected": pl.Int64,
            "values_affected": pl.Int64, "note": pl.String,
        }
    )


class OutputWriteError(RuntimeError):
    """Raised when the cleaned frame / side files could not be written."""


logger = logging.getLogger("data_cleaning_app")


def _split_learning_options(options):
    """(engine options, use learned rules?, AI mode) from a request's options."""
    options = dict(options or {})
    use_rules = options.pop("learned_rules", True)
    mode = options.pop("ai_learning", learning.default_mode())
    if not isinstance(use_rules, bool):
        raise ValueError("learned_rules must be true or false.")
    if mode not in learning.MODES:
        raise ValueError(f"ai_learning must be one of {list(learning.MODES)}.")
    vn = options.get("value_normalization")
    if isinstance(vn, dict) and vn.get("cache_path"):
        raise ValueError("value_normalization['cache_path'] cannot be set here.")
    return options, use_rules, mode


def _record_failure(rule_ids, reason):
    try:
        rule_store.record_failure(rule_ids, reason)
    except Exception:  # noqa: BLE001 - bookkeeping must not fail a clean
        logger.exception("could not record a rule failure")


def _clean_with_rules(df, options, use_rules):
    """clean_dataset with the rule library.  If the pipeline's self-check fails
    only when learned rules are on, clean without them and count it against
    those rules - a learned rule can never make a file uncleanable."""
    rules = []
    if use_rules:
        try:
            rules = rule_store.active_rules()
        except Exception:  # noqa: BLE001 - the library must not block cleaning
            logger.exception("rule library unavailable; cleaning without it")
    opts = {**options, "learned_rules": rules, "detect_unknown_issues": True}
    try:
        result = clean_dataset(df, opts)
    except PipelineError as exc:
        if not rules:
            raise
        result = clean_dataset(df, {**opts, "learned_rules": []})
        _, probe, _, _ = clean_dataset(df, {**opts, "strict_validation": False})
        hit = sorted({a["rule_id"] for a in probe["learned_rules"]["applied"]})
        _record_failure(hit, str(exc)[:500])
        result[1]["learned_rules"]["rolled_back"] = hit
    broken = [f["rule_id"] for f in result[1]["learned_rules"]["failures"]]
    if broken:
        _record_failure(broken, "raised while applying")
    return result


def _queue_unknown(report):
    try:
        return rule_store.submit_issues(report["unknown_issues"])
    except Exception:  # noqa: BLE001
        logger.exception("could not queue issues for learning")
        return 0


def clean_file_to_outputs(file_location, options=None, output_dir=None):
    """Run the full pipeline for one file and write every side artifact to
    ``output_dir`` (an account's private directory; ``OUTPUT_DIR`` by default).

    Returns the payload the ``/clean`` route responds with (without the leading
    ``"success": True``).  Propagates:

    * ``PipelineError``   - the pipeline self-check failed (nothing written)
    * ``ValueError``      - bad options
    * ``OutputWriteError``- the frame cleaned but a file could not be written
    * other ``Exception`` - the file could not be read / cleaned

    Callers (HTTP route, Celery task) translate these as they see fit.
    """
    output_dir = Path(output_dir or OUTPUT_DIR)
    file_location = Path(file_location)
    extension = file_location.suffix.lower()
    stem = file_location.stem

    options, use_rules, mode = _split_learning_options(options)
    options = resolve_age_group_option(options)
    df = read_dataset(file_location)

    ruleset_name, preset_options = detect_ruleset(df)
    effective_options = merge_options(preset_options, options)

    cleaned_df, report, audit_df, changes_df = _clean_with_rules(
        df, effective_options, use_rules)
    unknown = len(report["unknown_issues"])
    new_issues = _queue_unknown(report) if mode != "off" else 0
    if new_issues and mode == "inline":
        outcomes = learning.process_open_issues()
        if use_rules and any(o["status"] == "active" for o in outcomes):
            cleaned_df, report, audit_df, changes_df = _clean_with_rules(
                df, effective_options, use_rules)
    applied = report["learned_rules"]["applied"]
    try:
        rule_store.record_run(file_location.name, applied, unknown, new_issues)
    except Exception:  # noqa: BLE001 - bookkeeping must not fail a clean
        logger.exception("could not record the run")
    report["learning"] = {
        "mode": mode, "rules_applied": len(applied),
        "cells_changed_by_rules": sum(a["cells"] for a in applied),
        "unknown_issues": unknown, "queued_for_ai": new_issues,
    }
    report["ruleset"] = ruleset_name

    output_filename = "cleaned_" + file_location.name
    audit_filename = f"audit_{stem}.csv"
    changelog_filename = f"changelog_{stem}.csv"
    changes_filename = f"changes_{stem}.csv"
    report_filename = f"report_{stem}.json"

    changelog_rows = report.get("change_log") or []
    changelog_df = (
        pl.DataFrame(changelog_rows) if changelog_rows else _empty_changelog_frame()
    )

    try:
        if extension == ".csv":
            cleaned_df.write_csv(output_dir / output_filename)
        else:
            cleaned_df.write_excel(output_dir / output_filename)
        # The audit copy (every removed row + the reason) and the change log are
        # always CSV so they can be diffed / re-loaded easily; the full
        # machine-readable report (change log + self-check + schema validation)
        # goes to JSON.
        audit_df.write_csv(output_dir / audit_filename)
        changelog_df.write_csv(output_dir / changelog_filename)
        changes_df.write_csv(output_dir / changes_filename)
        (output_dir / report_filename).write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
    except Exception as exc:  # noqa: BLE001 - re-raised as a typed error
        raise OutputWriteError(str(exc)) from exc

    return {
        "filename": output_filename,
        "audit_filename": audit_filename,
        "changelog_filename": changelog_filename,
        "changes_filename": changes_filename,
        "report_filename": report_filename,
        "report": report,
        "validation": report.get("validation"),
        "schema_validation": report.get("schema_validation"),
        "learning": report["learning"],
        "preview": cleaned_df.head(10).to_dicts(),
    }


def summarize_result(source_name, result):
    """A small, JSON-safe digest of one ``clean_file_to_outputs`` result.

    The full report is on disk (``report_<stem>.json``); this is what the batch
    endpoints hand back per file so the response stays compact.
    """
    report = result.get("report") or {}
    schema_validation = result.get("schema_validation") or {}
    return {
        "source": source_name,
        "ruleset": report.get("ruleset"),
        "artifacts": {
            key: result[key]
            for key in (
                "filename", "audit_filename", "changelog_filename",
                "changes_filename", "report_filename",
            )
        },
        "rows_before": report.get("rows_before"),
        "rows_after": report.get("rows_after"),
        "rows_removed": report.get("rows_removed"),
        "missing_values_fixed": report.get("missing_values_fixed"),
        "flagged_rows": report.get("flagged_rows"),
        "learning": report.get("learning"),
        "self_check_passed": (report.get("self_check") or {}).get("passed"),
        "schema_validation": (
            {
                key: schema_validation.get(key)
                for key in (
                    "passed", "schema_conformant", "n_failure_cases",
                    "structural_violations", "constraint_violations",
                )
            }
            if schema_validation else None
        ),
    }

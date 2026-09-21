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
import os
from pathlib import Path

import polars as pl

from app.etl.clean import clean_dataset
from app.etl.rulesets import detect_ruleset, merge_options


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


def read_dataset(file_location):
    if os.path.splitext(str(file_location))[1].lower() == ".csv":
        return pl.read_csv(
            file_location,
            infer_schema_length=None,
            truncate_ragged_lines=True,
        )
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


def clean_file_to_outputs(file_location, options=None):
    """Run the full pipeline for one file and write every side artifact.

    Returns the payload the ``/clean`` route responds with (without the leading
    ``"success": True``).  Propagates:

    * ``PipelineError``   - the pipeline self-check failed (nothing written)
    * ``ValueError``      - bad options
    * ``OutputWriteError``- the frame cleaned but a file could not be written
    * other ``Exception`` - the file could not be read / cleaned

    Callers (HTTP route, Celery task) translate these as they see fit.
    """
    file_location = Path(file_location)
    extension = file_location.suffix.lower()
    stem = file_location.stem

    df = read_dataset(file_location)

    options = resolve_age_group_option(options)
    ruleset_name, preset_options = detect_ruleset(df)
    effective_options = merge_options(preset_options, options)

    cleaned_df, report, audit_df, changes_df = clean_dataset(df, effective_options)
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
            cleaned_df.write_csv(OUTPUT_DIR / output_filename)
        else:
            cleaned_df.write_excel(OUTPUT_DIR / output_filename)
        # The audit copy (every removed row + the reason) and the change log are
        # always CSV so they can be diffed / re-loaded easily; the full
        # machine-readable report (change log + self-check + schema validation)
        # goes to JSON.
        audit_df.write_csv(OUTPUT_DIR / audit_filename)
        changelog_df.write_csv(OUTPUT_DIR / changelog_filename)
        changes_df.write_csv(OUTPUT_DIR / changes_filename)
        (OUTPUT_DIR / report_filename).write_text(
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

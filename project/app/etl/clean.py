"""Dataset-agnostic cleaning / transformation engine.

This module contains NO knowledge of any particular dataset.  Every rule either
works from the data itself (profiling, type/role inference, statistics) or is
supplied by the caller through ``options``.  Domain knowledge - "column X must
be positive", "flag A must agree with text B", "derive total = a + b" - lives in
optional presets (see ``rulesets.py``) that are matched to a dataset and merged
into ``options`` before the engine runs.  With no preset, an unknown dataset is
profiled and cleaned entirely from its contents.

``clean_dataset`` runs in SIX phases, always in this order.  The kinds of work
are kept separate on purpose: nothing in DETECTION changes a value, nothing in
IMPUTATION drops a row, and TRANSFORMATION never runs before roles are inferred
and identifiers protected.

    PHASE 1  STRUCTURE       (never touches a cell value)
        1.1  standardize column names            -> snake_case
        1.2  add row_id  (a uuid per origin row, or the origin index -
             see the row_id_style option)
        1.3  drop 100%-empty columns
        1.4  column diagnostics (constant / high-null / duplicate) - report only

    PHASE 2  CLEANING        (normalize text, make "missing" explicit, profile)
        2.1  unicode-normalize -> collapse inner whitespace -> trim
        2.2  disguised missing text ("NULL", "-", "", punctuation-only) -> null
        2.3  PROFILE - infer a role for every column from its (now clean)
             contents: identifier | boolean | datetime | month_name | numeric |
             categorical | text | constant | empty  (see ``infer_column_roles``;
             a caller pins any role with the ``column_roles`` option)
        2.4  lock identifier columns  (from the profile; BEFORE any type change)

    PHASE 3  TRANSFORMATION  (shape & dtype; identifiers are skipped throughout)
        3.1  repair numeric text ("$1,234.50" -> 1234.50)
        3.2  downcast numeric text -> Int64 / Float64
        3.3  normalize booleans  ("yes"/"no"/... -> 0/1 or Boolean)
        3.4  month names -> 1..12
        3.5  parse date text -> Date / Datetime  (ambiguity reported; a row
             whose day/month is swapped vs the column's format is re-parsed)
        3.6  optional text casing
        3.7  optional fuzzy value matching: cluster / canonicalise look-alike
             spellings ("mohammad" ~ "mhmd"); see app/etl/fuzzy.py

    PHASE 4  DETECTION       (adds flag_* columns; may drop rows only for the
                              hard facts - empty rows, exact duplicates)
        4.1  categorical values vs expected set
        4.2  placeholder tokens ("Undefined", ...)         - NOT "Other"
        4.3  numeric range checks (impossible values)
        4.4  statistical outliers  (IQR, with MAD fallback - see _iqr_mad_bounds)
        4.5  cross-field logic + positive-sum rules
        4.6  drop fully-empty rows
        4.7  drop exact full-row duplicates
        4.8  flag near-duplicates  (see _near_duplicate_flags for the definition)

    PHASE 5  IMPUTATION + FINALIZE
        5.1  fill remaining missing values (one rule; overrides need a reason)
        5.2  build derived columns
        5.3  unify type-consistency groups + downcast all-integer floats
             (after 5.1 so a filled column can settle on Int64)
        5.4  flag_any + flag_count, column order
        5.5  assemble audit frame (removed rows) and change frame (old->new cells)
        5.6  self-check: row math reconciles, no dupes / undocumented nulls /
             inconsistent types remain

``clean_dataset`` returns ``(df, report, audit_df, changes_df)``.
"""

import polars as pl

from app.etl.options import resolve_options
from app.etl.phases import (
    cleaning,
    derived,
    detect,
    finalize,
    output,
    spelling,
    structure,
    transform,
)
from app.etl.run import Run
from app.etl.selfcheck import PipelineError, _check_title, _validate_result

__all__ = ["PipelineError", "clean_dataset"]

# in execution order; report["execution_order"] (run.PIPELINE_PHASES) documents it
_STEPS = (
    structure.structure,
    cleaning.normalize_text, cleaning.disguised_missing, cleaning.learned_rules, cleaning.profile, cleaning.junk_tokens,
    transform.numbers, transform.booleans_and_months, transform.dates, transform.casing,
    spelling.fuzzy_values, spelling.canonical_values,
    detect.implausible_values, detect.surplus_rows,
    finalize.fill_missing, finalize.derived_columns, finalize.consistent_types, finalize.backfill,
    derived.age_groups, derived.age_gender_groups,
    output.arrange, output.audit_frames, output.build_report,
)


def clean_dataset(df: pl.DataFrame, options=None):
    """(cleaned frame, report, audit frame of removed rows, frame of changed cells)"""
    options = resolve_options(options)
    run = Run(
        df=df, options=options, original_rows=df.height, change_log=[], transformations=[],
        dropped_frames=[], change_frames=[] if options["record_cell_changes"] else None,
    )
    for step in _STEPS:
        step(run)
    _self_check(run)
    _schema_check(run)
    return run.df, run.report, run.audit_df, run.changes_df


def _self_check(run: Run) -> None:
    options, report = run.options, run.report
    if not options["validate_result"]:
        return
    validation = report["validation"] = _validate_result(
        run.df, run.original_rows, run.change_log, options,
        roles_by_name=run.roles_by_name, id_like=run.id_like,
        numeric_role_cols=run.numeric_role_cols,
        date_columns_parsed=run.date_columns_parsed, audit_df=run.audit_df,
        impute_all=options["impute_all"], id_dtypes=run.id_dtypes,
        ignore_cols=run.ignore_cols, duplicates_left=run.duplicates_left,
        derived={i["column"] for i in (run.age_group_info, run.age_gender_info) if i},
    )
    checks = {
        c["check"]: {"passed": c["passed"], "title": c.get("title") or _check_title(c["check"]),
                     "detail": c["detail"]}
        for c in validation["checks"]
    }
    report["self_check"] = {"passed": validation["passed"], "checks": checks}
    if options["strict_validation"] and not validation["passed"]:
        failed = [{"check": name, "title": c["title"], "detail": c["detail"]}
                  for name, c in checks.items() if not c["passed"]]
        raise PipelineError(
            "Pipeline self-check failed - no output written.\n  - "
            + "\n  - ".join(f'{c["title"]} ({c["check"]}): {c["detail"]}' for c in failed),
            failed_checks=failed, validation=validation,
        )


def _schema_check(run: Run) -> None:
    """Independent declarative cross-check (pandera).  Advisory only: kept out of
    ``report["self_check"]``, so strict_validation never aborts a run because of a
    row the pipeline chose to flag rather than remove."""
    if not run.options["schema_validation"]:
        return
    try:
        from app.etl.schema import validate_cleaned_schema

        run.report["schema_validation"] = validate_cleaned_schema(
            run.df, run.options, run.report, id_like=run.id_like)
    except Exception as exc:  # noqa: BLE001 - advisory, must never break a run
        run.report["schema_validation"] = {
            "enabled": True, "available": False, "passed": None,
            "error": f"schema validation could not run: {exc}",
        }

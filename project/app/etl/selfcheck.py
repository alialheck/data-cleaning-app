"""The pipeline checks its own work before anything is written."""

import polars as pl

from app.etl.values import _DROP_REASON


class PipelineError(RuntimeError):
    """Raised when the pipeline's own before/after accounting does not add up.

    Carries the structured self-check result so the HTTP layer can show *which*
    checks failed (and what kind of failure each is) rather than a text blob:

        err.failed_checks -> [{"check", "title", "detail"}, ...]   (only failures)
        err.validation    -> the full report["validation"] dict
    """

    def __init__(self, message, *, failed_checks=None, validation=None):
        super().__init__(message)
        self.failed_checks = failed_checks or []
        self.validation = validation


# Human-readable "type of error" for every self-check (shown in the UI).
_CHECK_TITLES = {
    "row_count_reconciles": "Row accounting mismatch",
    "no_exact_duplicates": "Duplicate rows still present",
    "no_undocumented_nulls": "Unexplained missing values",
    "column_type_consistency": "Inconsistent column types",
    "no_integer_float_columns": "Whole-number column left as a float",
    "numeric_columns_are_numeric": "Numeric column is still text",
    "date_columns_are_dates": "Date column was not parsed to a date type",
    "identifiers_protected": "Identifier column was modified",
    "no_nulls_remain": "Missing values still present after imputation",
    "every_dropped_row_has_reason": "A dropped row has no recorded reason",
}


def _check_title(name):
    return _CHECK_TITLES.get(name) or name.replace("_", " ").capitalize()


def _validate_result(df, original_rows, change_log, options, *,
                     roles_by_name=None, id_like=None, numeric_role_cols=None,
                     date_columns_parsed=None, audit_df=None, impute_all=False,
                     id_dtypes=None, ignore_cols=(), derived=(), duplicates_left=0):
    checks = []
    roles_by_name = roles_by_name or {}
    id_like = set(id_like or [])
    date_columns_parsed = list(date_columns_parsed or [])
    # numeric columns the engine actually undertook to convert (a preset can
    # keep a numeric-looking column as text via downcast_exclude / a role pin)
    numeric_role_cols = (
        list(numeric_role_cols) if numeric_role_cols is not None
        else [c for c, r in roles_by_name.items() if r == "numeric"]
    )
    _NUMERIC_DT = (
        pl.Int8, pl.Int16, pl.Int32, pl.Int64,
        pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64,
    )

    dropped = sum(e["rows_affected"] for e in change_log if e["action"] == "drop")
    reconciled = (original_rows - dropped) == df.height
    checks.append({
        "check": "row_count_reconciles",
        "passed": reconciled,
        "detail": (
            f"{original_rows} start - {dropped} logged drops "
            f"= {original_rows - dropped}; final rows = {df.height}"
        ),
    })

    # `age_group` is True/null by design - not a column that must be non-null
    _synth = {"row_id", *derived}
    data_cols = [
        c for c in df.columns
        if c not in _synth and not c.startswith("flag_")
    ]

    if options["drop_duplicates"]:
        alike = int(df.select(data_cols).is_duplicated().sum()) if data_cols else 0
        checks.append({
            "check": "no_exact_duplicates",
            "passed": duplicates_left == 0,
            "detail": f"{duplicates_left} exact duplicate row(s) still present"
                      + (f"; {alike} row(s) are alike only because missing values were filled"
                         if alike and not duplicates_left else ""),
        })

    # A null is "documented" if a fill_strategy marks the column skip, OR the
    # change log carries a skip entry for it (identifier column, unparseable
    # date, date/boolean dtype with no meaningful fill, ...).
    documented = {
        c for c, spec in options["fill_strategy"].items()
        if spec["strategy"] == "skip"
    }
    documented |= {
        e["column"] for e in change_log
        if e["action"] == "skip" and e["column"]
    }
    leftover = {c: df[c].null_count() for c in data_cols if df[c].null_count()}
    if not options["fill_missing"] and not impute_all:
        documented |= set(leftover)            # the caller asked for nothing to be filled
    documented |= set(ignore_cols)
    undocumented = {c: n for c, n in leftover.items() if c not in documented}
    checks.append({
        "check": "no_undocumented_nulls",
        "passed": not undocumented,
        "detail": (
            f"nulls remain without a documented reason: {undocumented}"
            if undocumented
            else f"nulls remain only in columns with a recorded reason: "
                 f"{sorted(set(leftover) & documented) or 'none'}"
        ),
    })

    bad_groups = []
    for group in options["type_consistency_groups"] or []:
        present = [c for c in group if c in df.columns]
        dtypes = {str(df[c].dtype) for c in present}
        if len(dtypes) > 1:
            bad_groups.append({"columns": present, "dtypes": sorted(dtypes)})
    checks.append({
        "check": "column_type_consistency",
        "passed": not bad_groups,
        "detail": (
            f"declared groups on mixed dtypes: {bad_groups}"
            if bad_groups else "all declared column groups share one dtype"
        ),
    })

    float_with_int = [
        c for c in data_cols
        if df[c].dtype == pl.Float64
        and df[c].drop_nulls().len()
        and (df[c].drop_nulls().abs() < 2 ** 53).all()
        and (df[c].drop_nulls() == df[c].drop_nulls().round(0)).all()
    ]
    checks.append({
        "check": "no_integer_float_columns",
        "passed": not float_with_int,
        "detail": (
            f"all-integer columns left as Float64: {float_with_int}"
            if float_with_int else "no all-integer float columns"
        ),
    })

    # numeric-role columns must actually be numeric (no strings left behind)
    if options["downcast_numeric_strings"]:
        still_text = [
            c for c in numeric_role_cols
            if c in df.columns and c not in id_like
            and df[c].dtype not in _NUMERIC_DT
        ]
        checks.append({
            "check": "numeric_columns_are_numeric",
            "passed": not still_text,
            "detail": (
                f"columns profiled numeric but still non-numeric: {still_text}"
                if still_text else "every numeric-role column has a numeric dtype"
            ),
        })

    # configured / parsed date columns must be Date or Datetime
    bad_dates = [
        c for c in date_columns_parsed
        if c in df.columns and df[c].dtype not in (pl.Date, pl.Datetime)
    ]
    checks.append({
        "check": "date_columns_are_dates",
        "passed": not bad_dates,
        "detail": (
            f"columns parsed as dates but not Date/Datetime: {bad_dates}"
            if bad_dates else "all parsed date columns are Date/Datetime"
        ),
    })

    # identifier columns must never have been imputed or numerically coerced
    imputed_ids = sorted({
        e["column"] for e in change_log
        if e["column"] in id_like and e["step"] == "missing_values"
        and e["action"] == "fill"
    })
    coerced_ids = [c for c, dtype in (id_dtypes or {}).items()
                   if c in df.columns and df[c].dtype != dtype]
    checks.append({
        "check": "identifiers_protected",
        "passed": not imputed_ids and not coerced_ids,
        "detail": (
            f"identifier columns imputed={imputed_ids}, numeric-coerced={coerced_ids}"
            if (imputed_ids or coerced_ids)
            else f"{len(id_like)} identifier column(s) left untouched"
        ),
    })

    # 100%-clean mode: nothing missing anywhere (skip-strategy columns aside)
    if impute_all:
        skip_cols = {
            c for c, spec in options["fill_strategy"].items()
            if spec["strategy"] == "skip"
        }
        remaining = {
            c: int(df[c].null_count()) for c in data_cols
            if df[c].null_count() and c not in skip_cols and c not in ignore_cols
        }
        checks.append({
            "check": "no_nulls_remain",
            "passed": not remaining,
            "detail": (
                f"nulls still present after 100%-clean backfill: {remaining}"
                if remaining else "no missing values anywhere in the output"
            ),
        })

    # every removed row carries an audit reason, and the count matches the log
    if audit_df is not None:
        reason_col = next(
            (c for c in ("reason", _DROP_REASON) if c in audit_df.columns), None
        )
        missing_reason = (
            int(audit_df.select(pl.col(reason_col).is_null().sum()).item())
            if reason_col and audit_df.height else 0
        ) if reason_col else audit_df.height
        checks.append({
            "check": "every_dropped_row_has_reason",
            "passed": missing_reason == 0 and audit_df.height == dropped,
            "detail": (
                f"audit rows={audit_df.height}, logged drops={dropped}, "
                f"rows missing a reason={missing_reason}"
            ),
        })

    for c in checks:
        c.setdefault("title", _check_title(c["check"]))

    return {
        "passed": all(c["passed"] for c in checks),
        "reconciled": reconciled,
        "checks": checks,
    }

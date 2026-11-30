"""Phase 2 - cleaning: normalize text, make 'missing' explicit, profile."""

import re

import polars as pl

from app.etl.roles import infer_column_roles
from app.etl.run import Run, _diff_cells, _log, _mask_count, _with_role
from app.etl.values import _ROW_ID, _junk_upper, _string_columns

_EASTERN_DIGITS_FROM = list("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹") + ["٫", "٬"]

_EASTERN_DIGITS_TO = list("01234567890123456789") + [".", ","]


def normalize_text(run: Run) -> None:
    """2.1 Unicode form, inner whitespace, trimming, Eastern digits."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

    # 2.1 Normalize text: unicode form -> collapse inner whitespace -> trim -
    string_columns = _string_columns(df)
    if string_columns and (
        options["trim_whitespace"] or options["collapse_whitespace"]
        or options["unicode_normalize"]
    ):
        before = df.select([_ROW_ID, *string_columns])
        exprs = []
        for c in string_columns:
            e = pl.col(c)
            if options["unicode_normalize"]:
                e = e.str.normalize(options["unicode_normalize"])
                # Arabic-Indic / Persian digits (and the Arabic decimal +
                # thousands marks) -> ASCII, so "٢٥" parses as 25 instead of
                # failing the numeric cast and losing the whole row.
                e = e.str.replace_many(_EASTERN_DIGITS_FROM, _EASTERN_DIGITS_TO)
            if options["collapse_whitespace"]:
                e = e.str.replace_all(r"\s+", " ")
            if options["trim_whitespace"]:
                e = e.str.strip_chars()
            exprs.append(e.alias(c))
        df = df.with_columns(exprs)
        changed = sum(
            int((before[c] != df[c]).fill_null(False).sum()) for c in string_columns
        )
        if changed:
            transformations.append("Normalized text (unicode form + whitespace)")
            _log(change_log, step="text_normalize",
                 rule="unicode normalize + collapse internal whitespace + trim ends",
                 action="fill", values=changed)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, *string_columns]), string_columns,
                    "text_normalize", "unicode / whitespace normalization"))
    run.df = df


# an error a program or spreadsheet wrote instead of a value: never data
_ERROR_TOKENS = ["ERROR", "#ERROR", "#ERROR!", "#DIV/0!", "#VALUE!", "#NAME?", "#REF!",
                 "#NUM!", "#NULL!", "#N/A"]
_LOG_LEVELS = {"INFO", "WARN", "WARNING", "DEBUG", "TRACE", "FATAL", "CRITICAL", "NOTICE"}


def _is_log_level(series: pl.Series) -> bool:
    """In a log's level column, ERROR is a real value next to INFO / WARN."""
    seen = set(series.drop_nulls().str.strip_chars().str.to_uppercase().unique().head(50).to_list())
    return bool(seen & _LOG_LEVELS)


def _shape(text: str) -> str:
    return re.sub(r"\d", "9", re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", text)))


def _real_value_tokens(series: pl.Series, tokens) -> list[str]:
    """Missing-markers that are real values in this column.

    "NA" is Namibia among two-letter country codes: when a column's values are
    (almost) all distinct and share one shape, a token with that same shape is
    one more code, not a gap."""
    values = series.drop_nulls()
    n = values.len()
    if n < 20 or values.n_unique() < 0.9 * n:
        return []
    present = [t for t in values.filter(values.is_in(tokens)).unique().to_list()
               if t.isalnum()]
    if not present:
        return []
    shapes = (values.str.replace_all(r"[A-Z]", "A").str.replace_all(r"[a-z]", "a")
              .str.replace_all(r"\d", "9"))
    return sorted(t for t in present if (shapes == _shape(t)).mean() >= 0.9)


def disguised_missing(run: Run) -> None:
    """2.2 Text that means 'missing' becomes a real null."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

    # 2.2 Disguised missing text -> real null (one rule, every text column) -
    tokens = list(options["null_tokens"] or [])
    string_columns = _string_columns(df)
    if (options["empty_to_null"] or tokens) and string_columns:
        before = (
            df.select([_ROW_ID, *string_columns])
            if change_frames is not None else None
        )
        nulls_before = sum(df[c].null_count() for c in string_columns)
        for column in string_columns:
            real = _real_value_tokens(df[column], tokens)
            if real:
                _log(change_log, step="missing_values",
                     rule=f"{column}: {real} kept - a value of the same shape as the "
                          "column's other (unique) codes, not a missing marker",
                     action="skip", column=column)
            predicate = pl.col(column).is_in([t for t in tokens if t not in real])
            if not _is_log_level(df[column]):
                predicate = predicate | pl.col(column).str.strip_chars().str.to_uppercase().is_in(
                    _ERROR_TOKENS)
            if options["empty_to_null"]:
                predicate = predicate | (
                    pl.col(column).str.len_chars() == 0
                ) | pl.col(column).str.contains(r"^[\s\W_]+$")
            df = df.with_columns(
                pl.when(predicate).then(None).otherwise(pl.col(column)).alias(column)
            )
        normalized = sum(df[c].null_count() for c in string_columns) - nulls_before
        if normalized:
            transformations.append(
                "Converted blanks and placeholder text (NULL, N/A, -, ...) to missing"
            )
            _log(change_log, step="missing_values",
                 rule=f"text in {sorted(set(tokens) | {'<empty>'})[:8]}..., or "
                      "purely punctuation/whitespace -> missing",
                 action="null", values=int(normalized))
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, *string_columns]), string_columns,
                    "missing_values", "disguised-missing token -> null"))
    run.df = df


def learned_rules(run: Run) -> None:
    """2.2b Approved rules, before profiling, so '12 kg' profiles as a number."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

    # 2.2b Learned rules - BEFORE profiling, so "12 kg" profiles as a number. --
    learned_applied, learned_failures = [], []
    untouchable = (
        set(options["id_columns"] or []) | set(options["downcast_exclude"])
        | {c for c, r in (options["column_roles"] or {}).items()
           if r in ("identifier", "ignore")}
    )
    if options["learned_rules"]:
        from app.etl.rules import apply_rules

        text_cols = _string_columns(df)
        before = df.select([_ROW_ID, *text_cols])
        df, learned_applied, learned_failures = apply_rules(
            df, options["learned_rules"], protected=untouchable,
            junk_upper=_junk_upper(options),
            strip_chars=options["numeric_strip_chars"] or "",
            only_columns=text_cols,
        )
        for hit in learned_applied:
            unit = f" (unit {hit['unit_removed']!r})" if hit["unit_removed"] else ""
            _log(change_log, step="learned_rules",
                 rule=f"{hit['column']}: learned rule #{hit['rule_id']} "
                      f"v{hit['version']} {hit['kind']}{unit}",
                 action="fill", column=hit["column"], values=hit["cells"])
        if learned_applied:
            touched = sorted({h["column"] for h in learned_applied})
            transformations.append(f"Applied learned rules: {touched}")
            if change_frames is not None:
                for c in touched:
                    ids = ", ".join(f"#{h['rule_id']} v{h['version']}"
                                    for h in learned_applied if h["column"] == c)
                    change_frames.extend(_diff_cells(
                        before, df, [c], "learned_rules", f"learned rule {ids}"))
    run.df = df
    run.learned_applied = learned_applied
    run.learned_failures = learned_failures
    run.untouchable = untouchable


def profile(run: Run) -> None:
    """2.3 / 2.4 Column roles, locked identifiers, unresolved issues."""
    change_log = run.change_log
    df = run.df
    options = run.options
    untouchable = run.untouchable

    # 2.3 PROFILE - infer a role for every column from its (now clean) contents.
    column_roles = infer_column_roles(df, options)
    roles_by_name = {c: info["role"] for c, info in column_roles.items()}
    if column_roles:
        _log(change_log, step="profile",
             rule="inferred column roles from data content",
             action="skip",
             note=str({c: r for c, r in roles_by_name.items()}))

    # 2.4 Lock identifier columns - BEFORE any type change or imputation.
    #     A locked column is never converted, imputed or outlier-flagged.
    id_like = set(options["id_columns"] or []) | set(_with_role(roles_by_name, "identifier"))
    id_like &= set(df.columns)
    # Columns the caller asked us to leave completely alone.
    ignore_cols = set(_with_role(roles_by_name, "ignore"))
    if id_like:
        _log(change_log, step="identifiers",
             rule="identifier column(s) locked - not converted, imputed or "
                  "outlier-flagged",
             action="skip", note=str(sorted(id_like)))

    protected = id_like | ignore_cols | set(options["downcast_exclude"])
    numeric_role_cols = [
        c for c in _with_role(roles_by_name, "numeric") if c not in protected
    ]
    date_role_cols = [
        c for c in _with_role(roles_by_name, "datetime") if c not in protected
    ]

    # A missing identifier is filled with the text marker, never with a number
    # (see 5.1), so an integer id column that has gaps is carried as text.
    for column in sorted(id_like):
        if df[column].dtype.is_integer() and df[column].null_count():
            df = df.with_columns(pl.col(column).cast(pl.String))
    id_dtypes = {c: df[c].dtype for c in id_like}

    unknown_issues = []
    if options["detect_unknown_issues"]:
        from app.etl.rules import detect_issues

        try:
            unknown_issues = detect_issues(
                df, roles_by_name, protected=protected | untouchable,
                junk_upper=_junk_upper(options),
                strip_chars=options["numeric_strip_chars"] or "",
            )
        except Exception as exc:  # noqa: BLE001 - advisory, must not break a run
            _log(change_log, step="learned_rules",
                 rule=f"issue detection skipped ({exc})", action="skip")
    run.column_roles = column_roles
    run.date_role_cols = date_role_cols
    run.df = df
    run.id_dtypes = id_dtypes
    run.id_like = id_like
    run.ignore_cols = ignore_cols
    run.numeric_role_cols = numeric_role_cols
    run.protected = protected
    run.roles_by_name = roles_by_name
    run.unknown_issues = unknown_issues


def junk_tokens(run: Run) -> None:
    """2.5 ERROR / UNKNOWN / #DIV/0! in number and date columns becomes null."""
    change_frames = run.change_frames
    change_log = run.change_log
    date_role_cols = run.date_role_cols
    df = run.df
    numeric_role_cols = run.numeric_role_cols
    options = run.options
    roles_by_name = run.roles_by_name
    transformations = run.transformations

    # 2.5 Junk tokens inside NUMERIC / DATETIME columns -> null ---------- #
    #     (case-insensitive; e.g. ERROR / UNKNOWN / #DIV/0! in `quantity`).
    #     Runs BEFORE type coercion and BEFORE imputation so no junk string
    #     ever survives inside a numeric or date column.  Text / categorical
    #     columns are untouched here - "Unknown" there follows the placeholder
    #     policy in phase 4.2.
    junk_upper = _junk_upper(options)
    junk_nulled = {}
    if junk_upper:
        for column in numeric_role_cols + date_role_cols:
            if df[column].dtype != pl.String:
                continue
            mask = pl.col(column).str.strip_chars().str.to_uppercase().is_in(junk_upper)
            count = _mask_count(df, mask)
            if not count:
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                pl.when(mask).then(None).otherwise(pl.col(column)).alias(column)
            )
            junk_nulled[column] = count
            _log(change_log, step="missing_values",
                 rule=f"{column}: junk token (ERROR / UNKNOWN / ...) in a "
                      f"{roles_by_name.get(column)} column -> missing",
                 action="null", column=column, values=count)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "missing_values", "junk token in numeric/date column -> null"))
        if junk_nulled:
            transformations.append(
                f"Nulled junk tokens in numeric/date columns: {junk_nulled}"
            )
    run.df = df
    run.junk_nulled = junk_nulled

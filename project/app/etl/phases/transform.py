"""Phase 3 - transformation: shape and type.  Identifiers are skipped throughout."""

import polars as pl

from app.etl.dates import (
    _numeric_dmy_separator,
    _parse_datelike,
    _parse_remaining,
    _repair_dm_swaps,
)
from app.etl.options import MONTH_NAME_TO_NUMBER, TEXT_CASE_FUNCTIONS
from app.etl.run import Run, _apply_row_rule, _diff_cells, _log, _mask_count, _with_role
from app.etl.values import (
    _ROW_ID,
    _boolean_profile,
    _has_zero_padded_codes,
    _looks_numeric,
    _string_columns,
    _strip_numeric,
    _too_long_for_number,
)


def numbers(run: Run) -> None:
    """3.1 / 3.2 Numeric text becomes Int64 / Float64, without losing a digit."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    numeric_role_cols = run.numeric_role_cols
    options = run.options
    protected = run.protected
    transformations = run.transformations

    # 3.1 Repair numeric text: strip currency / grouping symbols ----------
    numeric_text_cleaned = []
    if options["clean_numeric_text"]:
        strip_chars = options["numeric_strip_chars"]
        for column in _string_columns(df):
            if column in protected:
                continue
            non_null = df[column].drop_nulls()
            if non_null.len() == 0:
                continue
            stripped = _strip_numeric(non_null, strip_chars)
            if not bool((stripped != non_null).any()) or _too_long_for_number(stripped):
                continue
            # For a numeric-role column, strip even if a few values still will
            # not parse (they become null in 3.2).  Otherwise require a clean
            # 100% parse so we do not mangle a text column.
            if (column not in numeric_role_cols
                    and stripped.cast(pl.Float64, strict=False).null_count() != 0):
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                _strip_numeric(df[column], strip_chars).alias(column)
            )
            numeric_text_cleaned.append(column)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "numeric_text", f"stripped {strip_chars!r} for numeric parse"))
        if numeric_text_cleaned:
            transformations.append(
                f"Repaired numeric text columns: {numeric_text_cleaned}"
            )
            _log(change_log, step="types",
                 rule=f"removed {strip_chars!r} from numeric-looking text",
                 action="cast", note=str(numeric_text_cleaned))

    # 3.2 Convert numeric text columns to real Int64 / Float64 ---------- #
    #     A column qualifies if EVERY non-null value parses (strict) OR the
    #     profiler tagged it "numeric" and ``coerce_numeric`` is on - in which
    #     case any remaining non-numeric value becomes null and is logged.
    columns_downcast = []
    numeric_coerced = {}
    if options["downcast_numeric_strings"]:
        for column in _string_columns(df):
            if column in protected:
                continue
            series = df[column]
            if _has_zero_padded_codes(series) or _too_long_for_number(series):
                if column in numeric_role_cols:
                    numeric_role_cols.remove(column)
                    _log(change_log, step="types",
                         rule=f"{column}: left as text (codes that a number would change)",
                         action="skip", column=column)
                continue
            strict_ok = _looks_numeric(series)
            coerce_ok = (
                column in numeric_role_cols and options.get("coerce_numeric", True)
            )
            if not (strict_ok or coerce_ok):
                continue

            as_float = series.cast(pl.Float64, strict=False)
            n_lost = series.drop_nulls().len() - as_float.drop_nulls().len()
            non_null = as_float.drop_nulls()
            is_integer = (
                non_null.len() > 0
                and (non_null == non_null.round(0)).all()
                and not series.drop_nulls().str.contains(r"[.eE]").any()
            )
            before = (
                df.select([_ROW_ID, column])
                if (change_frames is not None and n_lost) else None
            )
            if is_integer:
                # straight from the text: a float holds only 15-16 digits exactly
                exact = series.str.strip_chars().str.strip_prefix("+").cast(pl.Int64, strict=False)
                as_int = exact if exact.null_count() == as_float.null_count() else as_float.cast(pl.Int64)
            df = df.with_columns((as_int if is_integer else as_float).alias(column))
            columns_downcast.append(column)
            if n_lost:
                numeric_coerced[column] = int(n_lost)
                _log(change_log, step="missing_values",
                     rule=f"{column}: {n_lost} non-numeric value(s) could not be "
                          "parsed -> missing (numeric coercion)",
                     action="null", column=column, values=int(n_lost))
                if before is not None:
                    change_frames.extend(_diff_cells(
                        before, df.select([_ROW_ID, column]), [column],
                        "missing_values", "unparseable value in numeric column -> null"))
        if columns_downcast:
            transformations.append(f"Converted numeric text columns: {columns_downcast}")
            _log(change_log, step="types",
                 rule="numeric text parsed to Int64 / Float64",
                 action="cast", note=str(columns_downcast))
    run.df = df
    run.numeric_coerced = numeric_coerced
    run.numeric_text_cleaned = numeric_text_cleaned


def booleans_and_months(run: Run) -> None:
    """3.3 / 3.4 Yes/no text and month names."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    options = run.options
    protected = run.protected
    roles_by_name = run.roles_by_name
    transformations = run.transformations

    # 3.3 Normalize yes/no/true/false text -----------------------------
    #     A column is converted only when >= boolean_min_ratio of its non-null
    #     values are recognized tokens (default 1.0 => any stray value leaves
    #     the column as text).  Below 1.0, stray values follow
    #     boolean_invalid_action ("null" => set to missing, "skip" => leave
    #     the whole column as text).
    boolean_columns = []
    if options["normalize_booleans"]:
        tset = [t.lower() for t in options["boolean_true_tokens"]]
        fset = [t.lower() for t in options["boolean_false_tokens"]]
        for column in _string_columns(df):
            if column in protected:
                continue
            is_bool, n_invalid = _boolean_profile(
                df[column], tset, fset, options["boolean_min_ratio"]
            )
            if not is_bool:
                continue
            if n_invalid and options["boolean_invalid_action"] == "skip":
                _log(change_log, step="types",
                     rule=f"{column}: left as text ({n_invalid} value(s) are not a "
                          "recognized true/false token)",
                     action="skip", column=column)
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            low = pl.col(column).str.strip_chars().str.to_lowercase()
            as_bool = (
                pl.when(low.is_in(tset)).then(True)
                .when(low.is_in(fset)).then(False)
                .otherwise(None)
            )
            df = df.with_columns(
                (as_bool.cast(pl.Int8) if options["boolean_as"] == "int" else as_bool)
                .alias(column)
            )
            boolean_columns.append(column)
            if n_invalid:
                _log(change_log, step="types",
                     rule=f"{column}: {n_invalid} unrecognized boolean value(s) -> "
                          "missing",
                     action="null", column=column, values=n_invalid)
            _log(change_log, step="types",
                 rule=f"{column}: true/false text -> {options['boolean_as']} "
                      f"(true={tset}, false={fset})",
                 action="cast", column=column)
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "types", "boolean normalization"))
        if boolean_columns:
            transformations.append(f"Normalized boolean columns: {boolean_columns}")

    # 3.4 Month names -> month numbers (1-12) ------------------------
    #     None  => every column the profiler tagged "month_name"
    #     []    => disabled
    #     [...] => exactly these columns
    if options["month_name_columns"] is None:
        month_cols = _with_role(roles_by_name, "month_name")
    else:
        month_cols = list(options["month_name_columns"])
    for column in month_cols:
        if column not in df.columns or df[column].dtype != pl.String:
            continue
        if column in protected:
            continue
        before = (
            df.select([_ROW_ID, column]) if change_frames is not None else None
        )
        df = df.with_columns(
            pl.col(column).str.strip_chars().str.to_lowercase()
            .replace_strict(MONTH_NAME_TO_NUMBER, default=None, return_dtype=pl.Int8)
            .alias(column)
        )
        _log(change_log, step="types",
             rule=f"{column}: month name -> number (1-12)", action="cast",
             column=column)
        if change_frames is not None:
            change_frames.extend(_diff_cells(
                before, df.select([_ROW_ID, column]), [column],
                "types", "month name -> number"))
    run.boolean_columns = boolean_columns
    run.df = df


def dates(run: Run) -> None:
    """3.5 Date text becomes Date / Datetime."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    dropped_frames = run.dropped_frames
    options = run.options
    protected = run.protected
    roles_by_name = run.roles_by_name
    transformations = run.transformations

    # 3.5 Parse date-like text -> real Date / Datetime -----------------
    #     None  => every column the profiler tagged "datetime" (content-based:
    #              needs a date separator or a spelled month, a sane year range
    #              and a high parse rate - a bare "2016" is NOT a date)
    #     []    => disabled
    #     [...] => exactly these columns
    #     The interpretation that parses the most values wins.  Values that do
    #     not match it become missing (logged).  If a rival format also matches
    #     a large share of rows and DISAGREES on any of them, the parse is
    #     marked ambiguous in the change log and in report["date_parsing"].
    date_columns_parsed = []
    date_parsing = []
    date_swaps_repaired = {}
    date_ambiguous_rows = {}
    if options["parse_dates"]:
        requested = options["date_columns"]
        if requested is None:
            candidates = [
                c for c in _with_role(roles_by_name, "datetime")
                if c in df.columns and df[c].dtype == pl.String
            ]
        else:
            candidates = [c for c in requested
                          if c in df.columns and df[c].dtype == pl.String]
        for column in candidates:
            if column in protected:
                continue
            series = df[column]
            n = series.drop_nulls().len()
            if n == 0:
                continue
            result = _parse_datelike(series, options["date_ambiguity_report_ratio"])
            if result is None:
                _log(change_log, step="types",
                     rule=f"{column}: left as text (no date format matched)",
                     action="skip", column=column)
                continue

            # Recover rows whose day and month are swapped relative to the
            # column's winning format (e.g. "05-25-2026" in a "%d-%m-%Y" column).
            # Done BEFORE the parse-ratio gate so a column that is only "mostly"
            # parseable because of swapped rows is still adopted.
            swapped_count = 0
            if options["date_dm_swap_repair"]:
                repaired, swapped_count = _repair_dm_swaps(series, result)
                if swapped_count:
                    won_fmt = result["format"]
                    result = dict(result)
                    result["parsed"] = repaired
                    result["n_parsed"] = int(repaired.drop_nulls().len())
                    date_swaps_repaired[column] = swapped_count
                    _log(change_log, step="types",
                         rule=(f"{column}: {swapped_count} row(s) had day/month "
                               f"swapped vs the column's {won_fmt} format - "
                               f"re-parsed with the two fields exchanged"),
                         action="cast", column=column, values=swapped_count)

            if options["date_dm_swap_repair"]:
                more, extra = _parse_remaining(series, result["parsed"])
                if extra:
                    result = {**result, "parsed": more, "n_parsed": int(more.drop_nulls().len()),
                              "other_formats_read": extra}
                    _log(change_log, step="types",
                         rule=f"{column}: {extra} value(s) written in another date format "
                              f"than {result['format']} - read with their own format",
                         action="cast", column=column, values=extra)

            if result["n_parsed"] < options["date_min_parse_ratio"] * n:
                _log(change_log, step="types",
                     rule=f"{column}: left as text (only {result['n_parsed']}/{n} "
                          f"parsed; best guess {result['format']})",
                     action="skip", column=column)
                continue

            parsed = result["parsed"]
            if parsed.dtype == pl.Datetime:
                try:
                    if ((parsed.dt.hour().fill_null(0) == 0).all()
                            and (parsed.dt.minute().fill_null(0) == 0).all()
                            and (parsed.dt.second().fill_null(0) == 0).all()):
                        parsed = parsed.dt.date()
                except Exception:
                    pass
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(parsed.alias(column))
            date_columns_parsed.append(column)

            # Rows where day AND month are both <= 12: the DD/MM vs MM/DD
            # reading is genuinely ambiguous for that row - flag for review.
            if (options["flag_ambiguous_dm_dates"]
                    and _numeric_dmy_separator(series) is not None):
                d = pl.col(column).dt.day()
                m = pl.col(column).dt.month()
                amb_mask = (d <= 12) & (m <= 12) & (d != m)
                amb_count = _mask_count(df, amb_mask)
                if amb_count:
                    df = _apply_row_rule(
                        df, amb_mask, action="flag",
                        flag_name=f"flag_date_ambiguous_{column}",
                        reason=(f"{column}: day and month both <= 12 - the "
                                f"DD/MM vs MM/DD reading is ambiguous for "
                                f"this row"),
                        step="types", dropped_frames=dropped_frames,
                        change_log=change_log, column=column,
                    )
                    date_ambiguous_rows[column] = amb_count

            unparsed = n - result["n_parsed"]
            date_parsing.append({
                "column": column,
                "format": result["format"],
                "parsed": result["n_parsed"],
                "unparsed": int(unparsed),
                "dm_swaps_repaired": int(swapped_count),
                "other_formats_read": int(result.get("other_formats_read", 0)),
                "ambiguous": result["ambiguous"],
                "rival_formats": result["rivals"],
            })
            if unparsed:
                _log(change_log, step="types",
                     rule=f"{column}: {unparsed} value(s) did not match "
                          f"{result['format']} -> missing",
                     action="null", column=column, values=int(unparsed))
            amb = ""
            if result["ambiguous"]:
                rl = "; ".join(
                    f"{r['format']} (disagrees on {r['differs']} rows)"
                    for r in result["rivals"]
                    if r["differs"] and r["n_parsed"] >= result["n_parsed"]
                )
                amb = f"  -- AMBIGUOUS: also matched {rl}; some dates may be misread"
            _log(change_log, step="types",
                 rule=f"{column}: parsed as {result['format']} -> {df[column].dtype}"
                      f"{amb}",
                 action="cast", column=column)
            if change_frames is not None:
                reason = f"date parse ({result['format']})"
                if swapped_count:
                    reason += f"; {swapped_count} day/month swap(s) fixed"
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "types", reason))
        if date_columns_parsed:
            transformations.append(f"Parsed date columns: {date_columns_parsed}")
        if date_swaps_repaired:
            transformations.append(
                f"Repaired day/month swaps: {date_swaps_repaired}")
    run.date_ambiguous_rows = date_ambiguous_rows
    run.date_columns_parsed = date_columns_parsed
    run.date_parsing = date_parsing
    run.date_swaps_repaired = date_swaps_repaired
    run.df = df


def casing(run: Run) -> None:
    """3.6 Optional text casing."""
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

    # 3.6 Text casing (optional) ----------------------------------------- #
    string_columns = _string_columns(df)
    text_case = options["text_case"]
    if text_case and string_columns:
        requested = options["text_case_columns"]
        targets = (
            string_columns if requested is None
            else [c for c in requested if c in string_columns]
        )
        if targets:
            fn = TEXT_CASE_FUNCTIONS[text_case]
            df = df.with_columns([fn(pl.col(c)).alias(c) for c in targets])
            transformations.append(f"Normalized text case to {text_case}")
            _log(change_log, step="text_case",
                 rule=f"text -> {text_case}case", action="fill",
                 note=str(targets))
    run.df = df

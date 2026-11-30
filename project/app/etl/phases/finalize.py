"""Phase 5 - imputation and final types."""

import itertools

import polars as pl

from app.etl.run import Run, _diff_cells, _log
from app.etl.values import _ROW_ID, _data_columns


def _resolve_numeric_strategy(series, strategy, skew_threshold=1.0):
    """'auto' -> 'mean' for a near-symmetric column, else 'median'."""
    if strategy != "auto":
        return strategy
    try:
        sk = series.drop_nulls().skew()
    except Exception:
        sk = None
    return "mean" if (sk is not None and abs(sk) < skew_threshold) else "median"


def _same_word(series, word):
    """The column's own spelling of ``word`` when it has one ("UNKNOWN"), so a
    filled blank does not become a second, differently cased category."""
    if not word:
        return word
    found = series.drop_nulls().filter(series.drop_nulls().str.to_lowercase() == word.lower())
    return found.mode().sort()[0] if found.len() else word


def _fill_value(series, strategy, constant=None):
    if strategy == "constant":
        return constant
    if strategy == "median":
        return series.median()
    if strategy == "mean":
        return series.mean()
    if strategy == "mode":
        modes = series.drop_nulls().mode()
        return modes.sort()[0] if modes.len() else None
    return None  # "skip"


_PRODUCT_MIN_ROWS = 50      # complete rows needed to trust a = b x c
_PRODUCT_SHARE = 0.98       # ... and the share of them it must hold for
_PRODUCT_MAX_COLUMNS = 12   # pairs x targets grows fast; wide tables are skipped


def _close(x, y):
    return (x - y).abs() <= pl.max_horizontal(pl.lit(0.011), y.abs() * 1e-6)


def _products(df, columns):
    """[(a, b, c)] where c = a x b holds on (nearly) every complete row:
    quantity x unit price = total."""
    found = []
    for a, b in itertools.combinations(columns, 2):
        for c in columns:
            if c in (a, b):
                continue
            rows = df.select(a, b, c).drop_nulls().filter(pl.col(c) != 0).head(20_000)
            if rows.height < _PRODUCT_MIN_ROWS or any(
                    rows[x].n_unique() < 2 for x in (a, b)) or rows[c].n_unique() < 3:
                continue
            ok = rows.select(_close(pl.col(a) * pl.col(b), pl.col(c)).mean()).item()
            if ok is not None and ok >= _PRODUCT_SHARE:
                found.append((a, b, c))
    return found


def recompute_products(run: Run) -> None:
    """5.0 A missing value that the row's own figures determine is calculated,
    not guessed: total = quantity x price, quantity = total / price ..."""
    df = run.df
    columns = [c for c in _data_columns(df)
               if df[c].dtype.is_numeric() and df[c].dtype != pl.Boolean
               and c not in run.id_like and c not in run.ignore_cols]
    if len(columns) < 3 or len(columns) > _PRODUCT_MAX_COLUMNS:
        return
    if not any(df[c].null_count() for c in columns):
        return
    for a, b, c in _products(df, columns):
        before = df.select([_ROW_ID, a, b, c]) if run.change_frames is not None else None
        filled = {}
        for target, expr in ((c, pl.col(a) * pl.col(b)),
                             (a, pl.col(c) / pl.col(b)),
                             (b, pl.col(c) / pl.col(a))):
            others = [x for x in (a, b, c) if x != target]
            divisor = {c: None, a: b, b: a}[target]
            when = pl.col(target).is_null() & pl.all_horizontal(pl.col(x).is_not_null() for x in others)
            if divisor:
                when = when & (pl.col(divisor) != 0)
            value = expr.round(6)
            if df[target].dtype.is_integer():          # a count stays whole, or stays blank
                when = when & ((value - value.round(0)).abs() < 1e-9)
                value = value.round(0)
            count = int(df.select(when.sum()).item() or 0)
            if not count:
                continue
            df = df.with_columns(pl.when(when).then(value.cast(df[target].dtype))
                                 .otherwise(pl.col(target)).alias(target))
            filled[target] = count
        if not filled:
            continue
        rule = f"{c} = {a} x {b} on every complete row: recomputed {filled}"
        run.transformations.append(f"Recomputed missing values from {c} = {a} x {b}: {filled}")
        for column, count in filled.items():
            _log(run.change_log, step="missing_values", rule=rule, action="fill",
                 column=column, values=count)
        run.recomputed = {**getattr(run, "recomputed", {}), **filled}
        if run.change_frames is not None:
            run.change_frames.extend(_diff_cells(
                before, df.select([_ROW_ID, a, b, c]), list(filled), "missing_values",
                f"recomputed from {c} = {a} x {b}"))
    run.df = df


def fill_missing(run: Run) -> None:
    """5.1 One rule for missing values; overrides need a reason."""
    recompute_products(run)
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    id_like = run.id_like
    ignore_cols = run.ignore_cols
    options = run.options
    transformations = run.transformations

    # 5.1 Missing values - ONE rule, per-column overrides need a reason -- #
    missing_values_fixed = 0
    if options["fill_missing"]:
        overrides = options["fill_strategy"]
        numeric_rule = options["fill_numeric_strategy"]
        for column in _data_columns(df):
            null_count = df[column].null_count()
            if null_count == 0:
                continue

            override = overrides.get(column)
            if column in (id_like | ignore_cols) and override is None:
                why = "identifier" if column in id_like else "role=ignore"
                _log(change_log, step="missing_values",
                     rule=f"{column}: {why} column - not imputed",
                     action="skip", column=column, values=int(null_count))
                continue
            if override:
                strategy = override["strategy"]
                reason = override["reason"]
                if (
                    options["require_fill_reason"]
                    and not reason
                    and strategy != "skip"
                ):
                    raise ValueError(
                        f"fill_strategy for {column!r} must include a 'reason'."
                    )
                if strategy == "skip":
                    _log(change_log, step="missing_values",
                         rule=f"{column}: left missing on purpose - "
                              f"{reason or 'no reason recorded'}",
                         action="skip", column=column, values=int(null_count))
                    continue
                value = _fill_value(df[column], strategy, override["value"])
                rule_text = (
                    f"{column}: per-column override ({strategy}"
                    f"{'=' + repr(override['value']) if strategy == 'constant' else ''})"
                    f" - {reason or 'no reason recorded'}"
                )
            elif df[column].dtype.is_numeric() and not options["impute_numbers"]:
                _log(change_log, step="missing_values",
                     rule=f"{column}: left missing - a number is never made up "
                          "(impute_numbers fills it with the median / mean)",
                     action="skip", column=column, values=int(null_count))
                continue
            elif df[column].dtype.is_numeric():
                strat = _resolve_numeric_strategy(
                    df[column], numeric_rule, options["skew_threshold"]
                )
                value = _fill_value(df[column], strat)
                rule_text = (
                    f"uniform rule: numeric blank -> column {strat}"
                    + (f" (auto -> {strat})" if numeric_rule == "auto" else "")
                )
            elif df[column].dtype == pl.String:
                value = _same_word(df[column], options["missing_string_fill"])
                rule_text = (
                    f"uniform rule: text blank -> {options['missing_string_fill']!r}"
                )
            else:
                value = None
                rule_text = "uniform rule: unsupported dtype - left missing"

            if value is None:
                _log(change_log, step="missing_values",
                     rule=f"{rule_text} (no fill value available)",
                     action="skip", column=column, values=int(null_count))
                continue

            # Keep an integer column integer: a float fill value (e.g. a median
            # of 11.0) would otherwise upcast every value to Float64.
            col_dtype = df[column].dtype
            if col_dtype.is_integer() and isinstance(value, (int, float)):
                try:
                    value = int(round(value))
                except (ValueError, OverflowError):
                    pass

            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                pl.col(column).fill_null(value).cast(col_dtype, strict=False)
                if col_dtype.is_integer()
                else pl.col(column).fill_null(value)
            )
            missing_values_fixed += null_count
            _log(change_log, step="missing_values", rule=rule_text,
                 action="fill", column=column, values=int(null_count))
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "missing_values", rule_text))
        if missing_values_fixed:
            transformations.append("Filled remaining missing values")
    run.df = df
    run.missing_values_fixed = missing_values_fixed


def derived_columns(run: Run) -> None:
    """5.2 Columns a preset derives from others."""
    change_log = run.change_log
    df = run.df
    options = run.options
    transformations = run.transformations

    # 5.2 Derived columns  (plugins from options["derivations"]) ------- #
    derived_columns = []
    _derivations = options["derivations"] or {}
    for name in options["derive_columns"] or []:
        spec = _derivations[name]
        output = spec["output"]
        if output in df.columns:
            continue
        missing_inputs = [c for c in spec["requires"] if c not in df.columns]
        if missing_inputs:
            _log(change_log, step="derive",
                 rule=f"{name}: skipped (missing input columns {missing_inputs})",
                 action="skip")
            continue
        try:
            df = df.with_columns(spec["expr"]().alias(output))
        except Exception as exc:  # noqa: BLE001 - report, don't crash the run
            _log(change_log, step="derive",
                 rule=f"{name}: could not build {output} ({exc})", action="skip")
            continue
        derived_columns.append(output)
        _log(change_log, step="derive",
             rule=f"{name}: added '{output}' from {spec['requires']}",
             action="cast", column=output)
    if derived_columns:
        transformations.append(f"Added derived columns: {derived_columns}")
    run.derived_columns = derived_columns
    run.df = df


def consistent_types(run: Run) -> None:
    """5.3 Sibling columns on one type; whole-number floats as integers."""
    change_log = run.change_log
    df = run.df
    options = run.options

    # 5.3 Type normalization - declared groups + all-integer floats ---- #
    if options["integer_downcast"]:
        for column in _data_columns(df):
            series = df[column]
            if series.dtype != pl.Float64:
                continue
            non_null = series.drop_nulls()
            # blanks are allowed: an Int64 column holds them as well
            if non_null.len() and (non_null == non_null.round(0)).all() and bool(
                    (non_null.abs() < 2 ** 53).all()):
                df = df.with_columns(
                    pl.col(column).round(0).cast(pl.Int64).alias(column)
                )
                _log(change_log, step="types",
                     rule=f"{column}: all-integer float column downcast to Int64",
                     action="cast", column=column)

    for group in options["type_consistency_groups"] or []:
        present = [c for c in group if c in df.columns]
        if len(present) < 2:
            continue
        dtypes = {str(df[c].dtype) for c in present}
        if len(dtypes) == 1:
            continue
        if all(df[c].dtype.is_numeric() for c in present):
            all_int = all(
                df[c].null_count() == 0
                and (
                    df[c].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                                    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
                    or (df[c].drop_nulls() == df[c].drop_nulls().round(0)).all()
                )
                for c in present
            )
            target = pl.Int64 if all_int else pl.Float64
        else:
            target = pl.String
        df = df.with_columns(
            pl.col(c).cast(target, strict=False).alias(c) for c in present
        )
        _log(change_log, step="types",
             rule=f"columns {present} unified to {target}", action="cast",
             note=f"was {sorted(dtypes)}")
    run.df = df


def backfill(run: Run) -> None:
    """5.3b Fill every null that is still left."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    id_like = run.id_like
    ignore_cols = run.ignore_cols
    missing_values_fixed = run.missing_values_fixed
    options = run.options
    transformations = run.transformations

    # 5.3b 100%-clean sweep: backfill EVERY remaining null (incl. derived) --- #
    #      numeric -> median/mean (per fill_numeric_strategy), date -> median
    #      date, boolean -> mode, text/id -> mode / missing_string_fill.
    #      Columns with a "skip" fill_strategy are respected.  The
    #      `no_nulls_remain` self-check then guarantees a fully-clean output.
    impute_all_filled = {}
    if options["impute_all"]:
        num_strat = options["fill_numeric_strategy"]
        for column in _data_columns(df):
            null_count = df[column].null_count()
            if null_count == 0:
                continue
            spec = options["fill_strategy"].get(column)
            if (spec and spec["strategy"] == "skip") or column in ignore_cols:
                continue
            dt = df[column].dtype
            nn = df[column].drop_nulls()
            if column in id_like and dt == pl.String:
                # the most common id belongs to somebody: never hand it out
                value = why = options["missing_string_fill"]
            elif dt.is_numeric():
                strat = _resolve_numeric_strategy(
                    df[column], num_strat, options["skew_threshold"]
                )
                value = _fill_value(df[column], strat)
                value = 0 if value is None else value
                if dt.is_integer() and isinstance(value, (int, float)):
                    value = int(round(value))
                why = strat
            elif dt in (pl.Date, pl.Datetime, pl.Time):
                mid = nn.cast(pl.Int64).median()
                value = (
                    pl.Series([int(round(mid))]).cast(dt)[0] if mid is not None
                    else (nn.min() if nn.len() else None)
                )
                why = "median date"
            elif dt == pl.Boolean:
                m = nn.mode().sort()
                value, why = (bool(m[0]) if m.len() else False), "mode"
            else:
                m = nn.mode()
                value = (m.sort()[0] if m.len() else None) or options["missing_string_fill"]
                why = "mode" if m.len() else repr(options["missing_string_fill"])
            if value is None:
                continue
            before = (
                df.select([_ROW_ID, column]) if change_frames is not None else None
            )
            df = df.with_columns(
                pl.col(column).fill_null(value).cast(dt, strict=False)
            )
            impute_all_filled[column] = int(null_count)
            missing_values_fixed += null_count
            _log(change_log, step="impute_all",
                 rule=f"{column}: 100%-clean backfill of {null_count} null(s) ({why})",
                 action="fill", column=column, values=int(null_count))
            if change_frames is not None:
                change_frames.extend(_diff_cells(
                    before, df.select([_ROW_ID, column]), [column],
                    "impute_all", f"100%-clean backfill ({why})"))
        if impute_all_filled:
            transformations.append(f"100%-clean backfill: {impute_all_filled}")

    # 5.3c Age grouping (opt-in) ------------------------------------- #
    #      Bin the numeric age column into a String column `age_group` holding
    #      the LABEL of the first range it falls in (ranges come from a text
    #      reference file, never hard-coded); no match -> `age_group_out_value`
    #      (default null).  The original age column is left untouched.  Runs
    #      after imputation so `age_group` is never itself imputed.
    run.df = df
    run.impute_all_filled = impute_all_filled
    run.missing_values_fixed = missing_values_fixed

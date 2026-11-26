"""Phase 4 - detection: adds flag_* columns; only hard facts drop a row."""

import itertools
import math

import polars as pl

from app.etl.run import Run, _apply_row_rule, _capture, _log
from app.etl.values import _ROW_ID, _data_columns, _string_columns


def _iqr_mad_bounds(series, k, interpolation):
    """Exact fence used by PHASE 4.4.

    ``series`` is the non-null numeric values of one column.

        Q1 = quantile(0.25, interpolation) ; Q3 = quantile(0.75, interpolation)
        IQR = Q3 - Q1
        if IQR > 0:
            lower = Q1 - k*IQR ;  upper = Q3 + k*IQR          (method "IQR")
        else:                    # no spread in the central half of the data
            MAD = median(|x - median(x)|)
            if MAD == 0: return None            (no dispersion -> no outliers)
            lower = median - k*1.4826*MAD ; upper = median + k*1.4826*MAD  ("MAD")

    A value v is an outlier  <=>  v < lower  OR  v > upper.

    Returns ``(lower, upper, method)`` or ``None``.
    """
    q1 = series.quantile(0.25, interpolation=interpolation)
    q3 = series.quantile(0.75, interpolation=interpolation)
    if q1 is None or q3 is None:
        return None
    iqr = q3 - q1
    if iqr > 0:
        return q1 - k * iqr, q3 + k * iqr, "IQR"
    med = series.median()
    mad = (series - med).abs().median()
    if not mad or mad <= 0:
        return None
    scaled = 1.4826 * mad
    return med - k * scaled, med + k * scaled, "MAD"


def _near_duplicate_flags(df, columns, max_differing, max_combos):
    """Boolean Series: True where the row equals another on all but <= D columns.

    Precise definition (D = ``max_differing``, comparison columns = ``columns``):
    a row R is a near-duplicate iff there is a DIFFERENT row R' and a set S of at
    most D columns such that R and R' are equal on every column in
    ``columns \\ S`` (nulls compared equal).  Exact duplicates are assumed to
    have been removed already, so for D = 1 "equal on all but one column"
    implies the remaining column genuinely differs.

    Returns ``(mask, combos_tried)`` or ``(None, reason)`` when skipped.
    """
    if len(columns) < 2:
        return None, "fewer than 2 comparison columns"

    total_combos = sum(
        math.comb(len(columns), d) for d in range(1, max_differing + 1)
    )
    if total_combos > max_combos:
        return None, (
            f"{total_combos} held-out column combinations exceeds "
            f"near_duplicate_max_combos={max_combos}"
        )

    # One 64-bit hash per cell, summed per row.  Holding columns out is then a
    # subtraction instead of re-hashing every remaining column.  Each column has
    # its own seed, so equal values in different columns do not cancel out.
    hashes = df.select(
        pl.col(c).hash(seed=i + 1).alias(c) for i, c in enumerate(columns)
    )
    total = hashes.select(
        pl.sum_horizontal(pl.col(c).reinterpret(signed=True) for c in columns)
    ).to_series()
    mask = None
    tried = 0
    for d in range(1, max_differing + 1):
        for held_out in itertools.combinations(columns, d):
            if len(held_out) == len(columns):
                continue
            key = total
            for c in held_out:
                key = key - hashes[c].reinterpret(signed=True)
            dup = key.is_duplicated()
            mask = dup if mask is None else (mask | dup)
            tried += 1
    return mask, tried


def implausible_values(run: Run) -> None:
    """4.1 - 4.5 Flag values that look wrong (nothing is changed by default)."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    dropped_frames = run.dropped_frames
    id_like = run.id_like
    options = run.options

    # 4.1 Categorical validation against an expected set --------------- #
    cat_action = options["unexpected_category_action"]
    for column, allowed in (options["expected_categories"] or {}).items():
        if column not in df.columns:
            continue
        allowed = list(allowed)
        mask = pl.col(column).is_not_null() & ~pl.col(column).is_in(allowed)
        df = _apply_row_rule(
            df, mask, action=cat_action,
            flag_name=f"flag_unexpected_category_{column}",
            reason=(
                f"{column}: value outside the expected set "
                f"{allowed[:12]}{' ...' if len(allowed) > 12 else ''}"
            ),
            step="categoricals", dropped_frames=dropped_frames,
            change_log=change_log, column=column, change_frames=change_frames,
        )

    # 4.2 Placeholder tokens ("Undefined", ...) - NOT "Other" ---------- #
    ptokens = list(options["placeholder_tokens"] or [])
    if ptokens and options["placeholder_action"] != "ignore":
        p_action = "null" if options["placeholder_action"] == "null" else "flag"
        for column in _string_columns(df):
            mask = pl.col(column).is_in(ptokens)
            df = _apply_row_rule(
                df, mask, action=p_action,
                flag_name=f"flag_placeholder_{column}",
                reason=f"{column}: soft placeholder value ({ptokens[:6]} ...)",
                step="placeholders", dropped_frames=dropped_frames,
                change_log=change_log, column=column, change_frames=change_frames,
            )

    # 4.3 Numeric range validation (impossible values) --------------- #
    range_action = options["out_of_range_action"]
    bounds = {}
    for column in options["non_negative_columns"]:
        bounds.setdefault(column, {})["min"] = 0
    for column, low in options["min_values"].items():
        bounds.setdefault(column, {})["min"] = low
    for column, high in options["max_values"].items():
        bounds.setdefault(column, {})["max"] = high

    for column, limits in bounds.items():
        if column not in df.columns:
            continue
        mask = pl.lit(False)
        if "min" in limits:
            mask = mask | (pl.col(column) < limits["min"])
        if "max" in limits:
            mask = mask | (pl.col(column) > limits["max"])
        pretty = ", ".join(
            f"{k} {v}" for k, v in limits.items()
        )
        df = _apply_row_rule(
            df, mask, action=range_action,
            flag_name=f"flag_range_{column}",
            reason=f"{column}: outside allowed range ({pretty})",
            step="ranges", dropped_frames=dropped_frames,
            change_log=change_log, column=column, change_frames=change_frames,
        )

    # 4.4 Statistical outliers - identical test on every numeric column -
    #     Exact fence: see _iqr_mad_bounds.  Columns skipped: identifiers,
    #     booleans, anything with an explicit range above, outlier_exclude,
    #     and columns with fewer than outlier_min_unique distinct values.
    if options["outlier_detection"] == "iqr":
        o_action = options["outlier_action"]
        k = options["outlier_iqr_multiplier"]
        interp = options["outlier_quantile_interpolation"]
        o_exclude = set(options["outlier_exclude"]) | set(bounds) | id_like
        for column in _data_columns(df):
            if column in o_exclude or not df[column].dtype.is_numeric():
                continue
            if df[column].dtype == pl.Boolean:
                continue
            series = df[column].drop_nulls()
            if series.n_unique() < options["outlier_min_unique"]:
                continue
            bounds_result = _iqr_mad_bounds(series, k, interp)
            if bounds_result is None:
                continue
            lo, hi, method = bounds_result
            mask = (pl.col(column) < lo) | (pl.col(column) > hi)
            df = _apply_row_rule(
                df, mask, action=o_action,
                flag_name=f"flag_outlier_{column}",
                reason=(
                    f"{column}: {method} outlier - value < {lo:.6g} or > {hi:.6g} "
                    f"(k={k:g}, quantile interp={interp})"
                ),
                step="outliers", dropped_frames=dropped_frames,
                change_log=change_log, column=column, change_frames=change_frames,
            )

    # 4.5 Cross-field logic + positive-sum rules  (plugins from options) --- #
    cf_action = options["cross_field_action"]
    cf_validators = options["cross_field_validators"] or {}
    for name in options["cross_field_rules"] or []:
        spec = cf_validators[name]
        if not all(c in df.columns for c in spec["requires"]):
            _log(change_log, step="cross_field",
                 rule=f"{name}: skipped (columns {spec['requires']} not all present)",
                 action="skip")
            continue
        df = _apply_row_rule(
            df, spec["mask"](), action=cf_action,
            flag_name=f"flag_{name}",
            reason=f"cross-field: {spec['description']}",
            step="cross_field", dropped_frames=dropped_frames,
            change_log=change_log,
        )

    for rule in options["_positive_sum_rules"]:
        present = [c for c in rule["columns"] if c in df.columns]
        if not present:
            continue
        total = pl.sum_horizontal(pl.col(c).fill_null(0) for c in present)
        df = _apply_row_rule(
            df, total <= 0, action=rule["action"],
            flag_name=f"flag_zero_{rule['name']}",
            reason=f"{rule['name']}: {rule['reason']} (columns {present})",
            step="cross_field", dropped_frames=dropped_frames,
            change_log=change_log,
        )
    run.df = df


def surplus_rows(run: Run) -> None:
    """4.6 - 4.8 Drop empty rows and exact duplicates; flag near-duplicates."""
    change_log = run.change_log
    df = run.df
    dropped_frames = run.dropped_frames
    options = run.options
    transformations = run.transformations

    # 4.6 Remove fully-empty rows (hard fact -> drop) ---------------- #
    if options["drop_empty_rows"]:
        data_cols = _data_columns(df)
        # with no data column left, every row is empty
        mask = (pl.all_horizontal(pl.col(c).is_null() for c in data_cols)
                if data_cols else pl.col(_ROW_ID).is_not_null())
        removed = df.filter(mask)
        if removed.height:
            _capture(dropped_frames, removed, "row is entirely empty")
            df = df.filter(~mask)
            transformations.append("Removed fully-empty rows")
            _log(change_log, step="empty_rows",
                 rule="every data column is missing", action="drop",
                 rows=removed.height)

    # 4.7 Remove exact full-row duplicates (hard fact -> drop) ------- #
    if options["drop_duplicates"] and _data_columns(df):
        data_cols = _data_columns(df)
        first_seen = df.select(
            pl.struct(data_cols).is_first_distinct().alias("f")
        ).to_series()
        removed = df.filter(~first_seen)
        if removed.height:
            _capture(dropped_frames, removed,
                     "exact full-row duplicate of an earlier row")
            df = df.filter(first_seen)
            transformations.append("Removed exact duplicate rows")
            _log(change_log, step="duplicates",
                 rule="exact full-row duplicate of an earlier row (the first "
                      "occurrence is kept)",
                 action="drop", rows=removed.height)

    # what the self-check compares: after this, filling blanks may make two
    # different rows look alike, which is no reason to drop one of them
    run.duplicates_left = (
        int(df.select(_data_columns(df)).is_duplicated().sum()) if _data_columns(df) else 0
    )

    # 4.8 Flag near-duplicates (see _near_duplicate_flags for the exact
    #     definition) - never dropped ------------------------------------ #
    near_duplicates_flagged = 0
    if options["flag_near_duplicates"]:
        data_cols = _data_columns(df)
        d = options["near_duplicate_max_differing"]
        if df.height == 0 or len(data_cols) < 2:
            pass
        elif (df.height > options["near_duplicate_max_rows"]
              or len(data_cols) > options["near_duplicate_max_columns"]):
            _log(change_log, step="duplicates",
                 rule=f"near-duplicate scan skipped (>{options['near_duplicate_max_rows']} "
                      f"rows or >{options['near_duplicate_max_columns']} columns)",
                 action="skip")
        else:
            mask, info = _near_duplicate_flags(
                df, data_cols, d, options["near_duplicate_max_combos"]
            )
            if mask is None:
                _log(change_log, step="duplicates",
                     rule=f"near-duplicate scan skipped ({info})", action="skip")
            else:
                near_duplicates_flagged = int(mask.sum())
                if near_duplicates_flagged:
                    df = df.with_columns(mask.alias("flag_near_duplicate"))
                    _log(change_log, step="duplicates",
                         rule=(
                             f"row equals another row on all but <= {d} of the "
                             f"{len(data_cols)} comparison columns "
                             "(nulls compared equal; exact duplicates already "
                             "removed) - flagged, not removed"
                         ),
                         action="flag", rows=near_duplicates_flagged)
    run.df = df
    run.near_duplicates_flagged = near_duplicates_flagged

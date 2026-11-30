"""Phase 4 - detection: adds flag_* columns; only hard facts drop a row."""

import itertools
import math
import re

import polars as pl

from app.etl.fuzzy import jaro_winkler
from app.etl.run import Run, _apply_row_rule, _capture, _log
from app.etl.shape import dataset_shape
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


# (column name, possible range): what the column means sets what it can hold
_POSSIBLE = (
    (re.compile(r"(^|_)age(_years|_yrs)?$", re.I), (0, 120)),
    (re.compile(r"(^|_)(lat|latitude)$", re.I), (-90, 90)),
    (re.compile(r"(^|_)(lon|lng|long|longitude)$", re.I), (-180, 180)),
)

SKEWED = 2.0          # skewness above which a non-negative column is judged on a log scale
JUMP_FACTOR = 10.0     # a cell 10x above / below its own other periods
JUMP_MIN_MEDIAN = 20   # small counts swing a lot: 0 -> 3 is not a jump
_MAX_GROUP = 50        # bigger groups of look-alikes are a pattern, not a typo


def _outlier_fence(series, k, interpolation):
    """``(mask_expr_builder, rule_text)`` for one numeric column, or ``None``.

    Counts, money and populations are skewed: a few big values are normal, so
    a fence drawn on the raw numbers marks every large town as an error.  When
    a column is non-negative and skewed, the fence is drawn on log(1 + x) of
    its positive values instead; zeros are a value of their own (nobody of
    that age in that place) and are never called outliers by this test.
    """
    skew = series.skew() if series.len() > 2 else None
    if series.min() >= 0 and skew is not None and skew > SKEWED:
        positive = series.filter(series > 0)
        if positive.n_unique() < 2:
            return None
        found = _iqr_mad_bounds(positive.log1p(), k, interpolation)
        if found is None:
            return None
        lo, hi, method = found
        lo_raw, hi_raw = math.expm1(lo), math.expm1(hi)
        return ((lambda c: (pl.col(c) > 0) & ((pl.col(c) < lo_raw) | (pl.col(c) > hi_raw))),
                f"{method} outlier on a log scale (skewed, skew {skew:.1f}) - "
                f"value < {lo_raw:.6g} or > {hi_raw:.6g}, zeros never flagged")
    found = _iqr_mad_bounds(series, k, interpolation)
    if found is None:
        return None
    lo, hi, method = found
    return ((lambda c: (pl.col(c) < lo) | (pl.col(c) > hi)),
            f"{method} outlier - value < {lo:.6g} or > {hi:.6g}")


def _period_jumps(df, column, key, time):
    """Rows whose figure is 10x above or below the same cell in its other
    periods (median of that cell's series, at least 3 periods)."""
    others = [c for c in key if c != time]
    stats = (df.group_by(others)
             .agg(pl.col(column).median().alias("__med"), pl.col(column).count().alias("__n")))
    med = df.select(others).join(stats, on=others, how="left", nulls_equal=True)
    m, n, v = med["__med"], med["__n"], df[column].cast(pl.Float64)
    return ((n >= 3) & (m >= JUMP_MIN_MEDIAN)
            & ((v > m * JUMP_FACTOR) | (v < m / JUMP_FACTOR))).fill_null(False)


def _similar_text(a, b):
    """Two spellings of one name ("Ali Hasan" / "ali  hassan"); a missing value
    is no evidence against it."""
    if a is None or b is None:
        return True
    a, b = " ".join(str(a).casefold().split()), " ".join(str(b).casefold().split())
    return a == b or jaro_winkler(a, b) >= 0.92


def _keep_similar(df, column, key, dup):
    """Of the rows that share ``key``, keep those whose ``column`` values are
    spellings of each other: two different names are two different people."""
    idx = dup.arg_true()
    groups = (pl.DataFrame({"k": key.gather(idx), "v": df[column].cast(pl.String).gather(idx),
                            "i": idx})
              .group_by("k").agg("v", "i"))
    keep = []
    for values, rows in groups.select("v", "i").iter_rows():
        if len(values) > _MAX_GROUP:
            continue
        for a, b in itertools.combinations(range(len(values)), 2):
            if _similar_text(values[a], values[b]):
                keep += (rows[a], rows[b])
    return pl.zeros(df.height, pl.Boolean, eager=True).scatter(keep, True) if keep else None


REPEAT_SHARE = 0.5     # of a period's rows that must copy an earlier period


def _repeated_periods(df, columns, time):
    """Rows of periods that repeat, figure for figure, an earlier period.

    One cell that stays the same (a village with nobody over 80, year after
    year) is normal; a period where at least half the cells are exact copies
    of an earlier one was carried forward.  Only such periods are reported.

    Returns ``(mask, summary)``; summary lists each period with repeated rows and
    the earlier period it copies."""
    rest = [c for c in columns if c != time]
    frame = df.select(rest + [time]).with_row_index("__i")
    key = frame.select(pl.struct(rest).hash().alias("__k"))["__k"]
    frame = frame.with_columns(key.alias("__k")).sort(time, "__i", nulls_last=True)
    frame = frame.with_columns(
        (~pl.col("__k").is_first_distinct()).alias("__rep"),
        pl.col(time).first().over("__k").alias("__from"),
    )
    repeated = frame.filter("__rep")
    sizes = dict(df.group_by(time).len().iter_rows())
    summary, rows = [], []
    for period, part in repeated.group_by(time, maintain_order=True):
        size = sizes.get(period[0], 0)
        if part.height < 2 or part.height < REPEAT_SHARE * size:
            continue
        source = part["__from"].mode().sort()[0]
        summary.append({"period": str(period[0]), "rows": size,
                        "repeated": part.height, "same_as": str(source)})
        rows.append(part["__i"])
    if not rows:
        return None, []
    mask = pl.zeros(df.height, pl.Boolean, eager=True).scatter(pl.concat(rows), True)
    return mask, summary


def _near_duplicate_flags(df, columns, max_differing, max_combos, *,
                          ignore=frozenset(), similar=frozenset()):
    """Boolean Series: True where the row equals another on all but <= D columns.

    Precise definition (D = ``max_differing``, comparison columns = ``columns``):
    a row R is a near-duplicate iff there is a DIFFERENT row R' and a set S of at
    most D columns such that R and R' are equal on every column in
    ``columns \\ S`` (nulls compared equal), where

    * S never contains an ``ignore`` column: rows that differ there are different
      records by definition (another year, another cell of a table of totals);
    * if S is one ``similar`` column (free text such as a name), the two values
      must be spellings of each other: same answers, different names = two people.

    Exact duplicates are assumed to have been removed already.

    Returns ``(mask, combos_tried)`` or ``(None, reason)`` when skipped.
    """
    if len(columns) < 2:
        return None, "fewer than 2 comparison columns"
    if len(set(columns) - set(ignore)) < 1:
        return None, "every column tells records apart"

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
            if len(held_out) == len(columns) or set(held_out) & set(ignore):
                continue
            if len(held_out) > 1 and set(held_out) & set(similar):
                continue                     # a different name AND more: too weak
            key = total
            for c in held_out:
                key = key - hashes[c].reinterpret(signed=True)
            dup = key.is_duplicated()
            if held_out[0] in similar and dup.any():
                dup = _keep_similar(df, held_out[0], key, dup)
                if dup is None:
                    tried += 1
                    continue
            mask = dup if mask is None else (mask | dup)
            tried += 1
    if mask is None:
        mask = pl.zeros(df.height, pl.Boolean, eager=True)
    return mask, tried


def implausible_values(run: Run) -> None:
    """4.1 - 4.5 Flag values that look wrong (nothing is changed by default)."""
    change_frames = run.change_frames
    change_log = run.change_log
    df = run.df
    dropped_frames = run.dropped_frames
    id_like = run.id_like
    options = run.options

    # 4.0 What kind of table is it?  (records, or a grid of totals) ------ #
    run.shape = shape = dataset_shape(df, _data_columns(df), run.roles_by_name, id_like)
    if shape["kind"] == "totals":
        _log(change_log, step="structure",
             rule=f"table of totals: one row per {' x '.join(shape['key'])} "
                  f"({shape['coverage']:.0%} of combinations present); figures: "
                  f"{', '.join(shape['measures'])}",
             action="skip")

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

    # 4.3b Values no record can have: an age below 0 or above 120, a latitude
    #      past the poles.  Known from the column's meaning, so flagged in every
    #      dataset (a statistical fence catches only some of them).
    for column in _data_columns(df):
        if (column in bounds or column in id_like or not df[column].dtype.is_numeric()
                or df[column].dtype == pl.Boolean):
            continue
        limits = next((lim for pattern, lim in _POSSIBLE if pattern.search(column)), None)
        if limits is None:
            continue
        low, high = limits
        df = _apply_row_rule(
            df, (pl.col(column) < low) | (pl.col(column) > high), action="flag",
            flag_name=f"flag_impossible_{column}",
            reason=f"{column}: impossible value (outside {low} .. {high})",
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
            fence = _outlier_fence(series, k, interp)
            if fence is None:
                continue
            build, text = fence
            df = _apply_row_rule(
                df, build(column), action=o_action,
                flag_name=f"flag_outlier_{column}",
                reason=f"{column}: {text} (k={k:g}, quantile interp={interp})",
                step="outliers", dropped_frames=dropped_frames,
                change_log=change_log, column=column, change_frames=change_frames,
            )

        # in a table of totals, a figure is judged against the same cell in
        # its other periods: 10x more or less than usual is worth a look
        if shape["kind"] == "totals" and len(shape["time"]) == 1:
            time = shape["time"][0]
            for column in shape["measures"]:
                if column in o_exclude or column not in df.columns:
                    continue
                df = _apply_row_rule(
                    df, _period_jumps(df, column, shape["key"], time), action=o_action,
                    flag_name=f"flag_jump_{column}",
                    reason=(f"{column}: {JUMP_FACTOR:g}x above or below the same "
                            f"{' x '.join(c for c in shape['key'] if c != time)} "
                            f"in its other {time} values (median of >= 3, at least "
                            f"{JUMP_MIN_MEDIAN})"),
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
    run.repeated_periods = []
    shape = getattr(run, "shape", None) or {"kind": "records", "key": [], "time": []}
    roles = run.roles_by_name or {}
    if options["flag_near_duplicates"]:
        data_cols = _data_columns(df)
        d = options["near_duplicate_max_differing"]
        if shape["kind"] == "totals":
            # every row is one cell: rows that differ on a dimension are other
            # cells.  What is left is the same cell given twice.
            ignore, similar = set(shape["key"]), set()
        else:
            # the same answers in another year / month is a recurring record;
            # two different names are two people
            ignore = set(shape["time"])
            similar = {c for c in data_cols if roles.get(c) == "text"}
        if shape["kind"] == "totals" and len(shape["time"]) == 1 and df.height:
            time = shape["time"][0]
            mask, summary = _repeated_periods(df, data_cols, time)
            if mask is not None:
                df = df.with_columns(mask.alias("flag_repeats_earlier_period"))
                run.repeated_periods = summary
                copies = ", ".join(f"{s['period']} = {s['same_as']}" for s in summary
                                   if s["repeated"] == s["rows"])
                _log(change_log, step="repeated_periods",
                     rule=(f"figures identical to the same cell in an earlier {time} - "
                           "often carried forward rather than newly counted; kept"
                           + (f" (whole periods: {copies})" if copies else "")),
                     action="flag", rows=int(mask.sum()))
        if df.height == 0 or len(data_cols) < 2:
            pass
        elif shape["kind"] == "records" and len(set(data_cols) - ignore) < 3:
            _log(change_log, step="duplicates",
                 rule="near-duplicate scan skipped (fewer than 3 columns to compare: "
                      "agreeing on the rest would prove nothing)",
                 action="skip")
        elif (df.height > options["near_duplicate_max_rows"]
              or len(data_cols) > options["near_duplicate_max_columns"]):
            _log(change_log, step="duplicates",
                 rule=f"near-duplicate scan skipped (>{options['near_duplicate_max_rows']} "
                      f"rows or >{options['near_duplicate_max_columns']} columns)",
                 action="skip")
        else:
            mask, info = _near_duplicate_flags(
                df, data_cols, d, options["near_duplicate_max_combos"],
                ignore=ignore, similar=similar,
            )
            if mask is None:
                _log(change_log, step="duplicates",
                     rule=f"near-duplicate scan skipped ({info})", action="skip")
            else:
                near_duplicates_flagged = int(mask.sum())
                if near_duplicates_flagged:
                    df = df.with_columns(mask.alias("flag_near_duplicate"))
                    if shape["kind"] == "totals":
                        what = (f"the same {' x '.join(shape['key'])} appears more than "
                                "once with different figures")
                    else:
                        what = (f"row equals another row on all but <= {d} of the "
                                f"{len(data_cols)} comparison columns (nulls compared "
                                "equal"
                                + (f"; a different {', '.join(sorted(ignore))} is another "
                                   "record" if ignore else "")
                                + ("; differing names must be spellings of each other"
                                   if similar else "") + ")")
                    _log(change_log, step="duplicates",
                         rule=f"{what} - flagged, not removed",
                         action="flag", rows=near_duplicates_flagged)
    run.df = df
    run.near_duplicates_flagged = near_duplicates_flagged

"""The state of one cleaning run, and the bookkeeping every phase uses."""

import os
from types import SimpleNamespace

import polars as pl

from app.etl.values import _DROP_REASON, _ROW_ID

_UUID_VARIANT = "89ab"


def _uuid4_batch(n):
    """``n`` random uuid4 strings, ~4x faster than ``[str(uuid.uuid4()) ...]``
    at scale (one ``os.urandom`` call, version/variant bits fixed inline)."""
    raw = os.urandom(16 * n)
    out = []
    push = out.append
    for i in range(0, 16 * n, 16):
        h = raw[i:i + 16].hex()
        push(f"{h[0:8]}-{h[8:12]}-4{h[13:16]}-"
             f"{_UUID_VARIANT[raw[i + 8] & 3]}{h[17:20]}-{h[20:32]}")
    return out


# The canonical order, exposed on every report as ``report["execution_order"]``.
PIPELINE_PHASES = [
    ("1 STRUCTURE", [
        "1.1 standardize column names",
        "1.2 add row_id",
        "1.3 drop empty columns",
        "1.4 column diagnostics (report only)",
    ]),
    ("2 CLEANING", [
        "2.1 unicode + whitespace normalization",
        "2.2 disguised missing -> null",
        "2.2b learned rules (validated, approved rule library)",
        "2.3 PROFILE: infer a role for every column from its contents "
        "(identifier / boolean / datetime / month_name / numeric / categorical "
        "/ text / constant / empty); caller can pin roles via column_roles",
        "2.4 lock identifier columns (out of transform / imputation / outliers)",
    ]),
    ("3 TRANSFORMATION", [
        "3.1 repair numeric text",
        "3.2 downcast numeric text",
        "3.3 normalize booleans",
        "3.4 month names -> numbers",
        "3.5 parse dates (incl. day/month-swap repair)",
        "3.6 text casing (optional)",
        "3.7 fuzzy value matching (optional): cluster / canonicalise "
        "look-alike spellings",
        "3.7b intelligent value normalization (optional): column-aware "
        "canonical mapping across case / script / abbreviation, with a review "
        "list for the uncertain",
        "3.8 unify type-consistency groups + integer downcast (runs in phase 5)",
    ]),
    ("4 DETECTION", [
        "4.0 table structure: records, or a grid of totals (dimensions x figures)",
        "4.1 categorical validation",
        "4.2 placeholder tokens",
        "4.3 numeric range checks",
        "4.4 statistical outliers (IQR / MAD; log scale for skewed counts; "
        "totals: against the same cell in other periods)",
        "4.5 cross-field + positive-sum rules",
        "4.6 drop fully-empty rows",
        "4.7 drop exact duplicates",
        "4.8 flag near-duplicates (never across dimensions or periods; differing "
        "names must be spellings) + periods copied from an earlier period",
    ]),
    ("5 IMPUTATION + FINALIZE", [
        "5.1 fill missing values",
        "5.2 derived columns",
        "5.3 unify type-consistency groups + integer downcast",
        "5.4 flag_any + flag_count",
        "5.5 audit frame + change frame",
        "5.6 self-check",
    ]),
]


class Run(SimpleNamespace):
    """What the phases hand to each other: ``df`` and ``options``, the logs
    (``change_log``, ``transformations``, ``dropped_frames``, ``change_frames``) and
    each phase's findings for the report."""


def _with_role(roles_by_name, role):
    return [c for c, r in roles_by_name.items() if r == role]


def _log(change_log, *, step, rule, action, column=None, rows=0, values=0, note=None):
    change_log.append({
        "step": step,
        "rule": rule,
        "action": action,             # drop | null | flag | fill | cast | rename | skip
        "column": column,
        "rows_affected": int(rows),
        "values_affected": int(values),
        "note": note,
    })


def _capture(dropped_frames, removed_df, reason):
    if removed_df.height:
        dropped_frames.append(
            removed_df.with_columns(pl.lit(reason).alias(_DROP_REASON))
        )


def _mask_count(df, mask_expr):
    return int(df.select(mask_expr.fill_null(False).alias("m")).to_series().sum())


def _apply_row_rule(
    df, mask_expr, *, action, flag_name, reason, step, dropped_frames,
    change_log, column=None, change_frames=None,
):
    """Flag / null / drop the rows selected by ``mask_expr`` and log it."""
    mask = mask_expr.fill_null(False)
    count = _mask_count(df, mask)
    if not count:
        return df

    if action == "drop":
        _capture(dropped_frames, df.filter(mask), reason)
        df = df.filter(~mask)
        _log(change_log, step=step, rule=reason, action="drop",
             column=column, rows=count)
    elif action == "null" and column is not None:
        before = df.select([_ROW_ID, column]) if change_frames is not None else None
        df = df.with_columns(
            pl.when(mask).then(None).otherwise(pl.col(column)).alias(column)
        )
        if change_frames is not None:
            change_frames.extend(
                _diff_cells(before, df.select([_ROW_ID, column]),
                            [column], step, reason)
            )
        _log(change_log, step=step, rule=reason, action="null",
             column=column, values=count)
    else:  # "flag"  (also the fallback when "null" has no single column)
        if flag_name in df.columns:
            df = df.with_columns((pl.col(flag_name) | mask).alias(flag_name))
        else:
            df = df.with_columns(mask.alias(flag_name))
        _log(change_log, step=step, rule=reason, action="flag",
             column=column, rows=count)
    return df


def _diff_cells(before, after, columns, step, reason):
    """Long-format frame of the cells that changed between two DataFrames.

    Both frames must carry ``_ROW_ID``.  null->null counts as unchanged;
    value->null, null->value and value->value(different) are all recorded.
    """
    frames = []
    ids = before.get_column(_ROW_ID)
    for column in columns:
        if column not in before.columns or column not in after.columns:
            continue
        # Compare as text so a dtype change (str -> Int8 / Date / ...) is still
        # diffable; null->null counts as unchanged.
        old = before.get_column(column).cast(pl.String)
        new = after.get_column(column).cast(pl.String)
        changed = (
            (old != new).fill_null(True) & ~(old.is_null() & new.is_null())
        )
        idx = changed.arg_true()
        if idx.len() == 0:
            continue
        frames.append(pl.DataFrame({
            "row_id": ids.gather(idx),
            "column": pl.Series([column] * idx.len(), dtype=pl.String),
            "step": pl.Series([step] * idx.len(), dtype=pl.String),
            "old_value": old.gather(idx),
            "new_value": new.gather(idx),
            "reason": pl.Series([reason] * idx.len(), dtype=pl.String),
        }))
    return frames

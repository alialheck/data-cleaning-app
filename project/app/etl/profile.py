import polars as pl

from app.etl.options import DEFAULT_NULL_TOKENS, DEFAULT_OPTIONS, DEFAULT_PLACEHOLDER_TOKENS
from app.etl.roles import infer_column_roles


def _disguised_missing(series):
    """Count values that read as text but really mean 'missing'."""
    if series.dtype != pl.String:
        return 0
    tokens = list(DEFAULT_NULL_TOKENS)
    hits = series.is_in(tokens) | (series.str.strip_chars().str.len_chars() == 0)
    return int(hits.fill_null(False).sum())


def _placeholder_hits(series):
    if series.dtype != pl.String:
        return 0
    return int(series.is_in(list(DEFAULT_PLACEHOLDER_TOKENS)).fill_null(False).sum())


def _looks_numeric_text(series):
    """True when a text column is really numbers stored as strings."""
    if series.dtype != pl.String:
        return False
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return False
    return non_null.cast(pl.Float64, strict=False).null_count() == 0


def profile_dataset(df, options=None):
    """Dataset-agnostic profile: per-column stats + an inferred role.

    ``options`` (optional) is merged over ``DEFAULT_OPTIONS`` so the same
    thresholds / role pins used for cleaning drive the profile shown to the user.
    """
    opts = dict(DEFAULT_OPTIONS)
    if options:
        opts.update({k: v for k, v in options.items() if k in DEFAULT_OPTIONS})

    roles = infer_column_roles(df, opts)

    columns = []
    for column in df.columns:
        series = df[column]
        missing = int(series.null_count())
        disguised = _disguised_missing(series)
        role_info = roles.get(column, {})

        columns.append({
            "name": column,
            "type": str(series.dtype),
            # inferred semantic role - the key output for unknown datasets
            "role": role_info.get("role", "unknown"),
            "role_evidence": role_info.get("evidence", ""),
            "missing": missing,
            "missing_percent": round(
                (missing / df.height * 100) if df.height else 0.0, 2
            ),
            # missing values hiding as literal text ("NULL", "-", "", ...)
            "disguised_missing": disguised,
            "effective_missing_percent": round(
                ((missing + disguised) / df.height * 100) if df.height else 0.0, 2
            ),
            # soft placeholders that should be validated, not trusted as-is
            "placeholder_values": _placeholder_hits(series),
            "numeric_stored_as_text": _looks_numeric_text(series),
            "unique": int(series.n_unique()),
        })

    exact_dupes = int(df.height - df.unique().height)
    role_summary = {}
    for info in columns:
        role_summary.setdefault(info["role"], []).append(info["name"])

    return {
        "rows": df.height,
        "columns": df.width,
        "duplicates": exact_dupes,
        "total_missing_cells": sum(c["missing"] for c in columns),
        "total_disguised_missing": sum(c["disguised_missing"] for c in columns),
        "role_summary": role_summary,
        "columns_info": columns,
    }

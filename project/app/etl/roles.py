"""Column-role profiling - the heart of the dataset-agnostic engine."""

import polars as pl

from app.etl.dates import _DATELIKE_RE, _all_month_names, _content_is_datelike, _parse_datelike
from app.etl.values import (
    _CODE_NAME_RE,
    _DATE_NAME_RE,
    _DROP_REASON,
    _ID_NAME_RE,
    _ROW_ID,
    _boolean_profile,
    _drop_junk,
    _has_zero_padded_codes,
    _junk_upper,
    _looks_numeric,
    _numeric_parse_ratio,
    _strip_numeric,
)


def _looks_identifier(series, name, min_rows, unique_ratio):
    """True when a column behaves like a primary key / reference code.

    Runs in PHASE 2, before any type conversion, so most inputs are still text.
    Conservative by construction:

    * A column whose name matches ``_ID_NAME_RE`` (``id``, ``code``, ``ref``,
      ``key``, ``no``, ``num``, ``uuid``, ...) and that is >= ``unique_ratio``
      distinct is an identifier - digits or not.
    * With no name hint, only a *string* column that is 100% distinct, has no
      embedded whitespace, is short (<= 40 chars), contains at least one letter
      (so pure numbers and dates are excluded) and does not parse as a date is
      treated as an identifier.

    A column named like a date (``_DATE_NAME_RE``) is never an identifier.
    """
    dtype = series.dtype
    if dtype in (pl.Float64, pl.Float32, pl.Boolean, pl.Date, pl.Datetime, pl.Time):
        return False
    if dtype != pl.String and not dtype.is_integer():
        return False
    if _DATE_NAME_RE.search(name):
        return False

    non_null = series.drop_nulls()
    n = non_null.len()
    if n < min_rows:
        return False
    if non_null.n_unique() / n < unique_ratio:
        return False

    if _ID_NAME_RE.search(name):
        return True

    if dtype != pl.String or non_null.n_unique() != n:
        return False
    sample = non_null.head(200)
    if bool(sample.str.contains(r"\s").any()):
        return False
    if (sample.str.len_chars().mean() or 0) > 40:
        return False
    if not bool(sample.str.contains(r"[A-Za-z]").any()):
        return False            # pure numbers / codes-of-digits need a name hint
    if bool(sample.str.contains(_DATELIKE_RE).any()):
        parsed = _parse_datelike(sample, quick=True, min_ratio=0.5)
        if parsed and parsed["n_parsed"] >= 0.5 * sample.len():
            return False        # it is really a date
    return True


def _infer_one_role(series, name, options):
    """Infer a single column's role from its contents (name is a weak hint)."""
    dtype = series.dtype
    non_null = series.drop_nulls()
    n = non_null.len()

    if n == 0:
        return "empty", "all values missing"
    distinct = non_null.n_unique()
    if distinct <= 1:
        return "constant", f"single value {non_null.head(1).to_list()}"

    if dtype == pl.Boolean:
        return "boolean", "Boolean dtype"
    if dtype in (pl.Date, pl.Datetime, pl.Time):
        return "datetime", f"{dtype} dtype"
    if dtype.is_numeric():
        if distinct <= 2 and set(non_null.unique().to_list()) <= {0, 1}:
            return "boolean", "numeric column with only 0/1"
        if dtype.is_integer():
            if _CODE_NAME_RE.search(name):
                return "identifier", "contact / document number (by name)"
            if (_ID_NAME_RE.search(name) and n >= options["id_min_rows"]
                    and distinct / n >= options["id_unique_ratio"]):
                return "identifier", f"id-like name + {distinct / n:.0%} distinct"
        thresh = max(options["outlier_min_unique"], int(0.02 * n))
        kind = "discrete" if distinct <= thresh else "continuous"
        return "numeric", f"{dtype} ({kind}, {distinct} distinct)"

    # ---- string columns ------------------------------------------------- #
    name_id = bool(_ID_NAME_RE.search(name))
    unique_ratio = distinct / n
    if _CODE_NAME_RE.search(name):
        return "identifier", "contact / document number (by name)"
    if (name_id and unique_ratio >= options["id_unique_ratio"]
            and n >= options["id_min_rows"]):
        return "identifier", f"id-like name + {unique_ratio:.0%} distinct"

    junk_upper = _junk_upper(options)

    if _all_month_names(series):
        return "month_name", "values are month names"

    if _content_is_datelike(
        series, name, options["date_min_parse_ratio"], junk_upper
    ) is not None:
        return "datetime", "values parse as dates (junk tokens ignored)"

    is_bool, _ = _boolean_profile(
        series,
        [t.lower() for t in options["boolean_true_tokens"]],
        [t.lower() for t in options["boolean_false_tokens"]],
        options["boolean_min_ratio"],
    )
    if is_bool:
        return "boolean", "values are true/false tokens"

    numeric_now = _looks_numeric(series) and not _has_zero_padded_codes(series)
    numeric_after_repair = False
    if not numeric_now and options.get("clean_numeric_text", True):
        strip = options.get("numeric_strip_chars", "") or ""
        if strip:
            stripped = _strip_numeric(non_null, strip).head(1000)
            numeric_after_repair = (
                bool((stripped != non_null.head(1000)).any())
                and _looks_numeric(stripped)
                and not _has_zero_padded_codes(stripped)
            )
    if numeric_now or numeric_after_repair:
        thresh = max(options["outlier_min_unique"], int(0.02 * n))
        kind = "discrete" if distinct <= thresh else "continuous"
        tag = "numeric text" + ("" if numeric_now else " after currency/grouping strip")
        return "numeric", f"{tag} ({kind})"

    # Tolerant numeric: mostly numbers, the rest is junk (ERROR/UNKNOWN) or a
    # few typos.  Not applied to identifier-named or zero-padded columns.
    if not name_id and not _has_zero_padded_codes(series):
        ratio = _numeric_parse_ratio(
            series, options.get("numeric_strip_chars", "") or "", junk_upper
        )
        if ratio >= options.get("numeric_min_parse_ratio", 0.6):
            thresh = max(options["outlier_min_unique"], int(0.02 * n))
            non_junk = _drop_junk(non_null.str.strip_chars(), junk_upper)
            kind = "discrete" if non_junk.n_unique() <= thresh else "continuous"
            return "numeric", (
                f"{ratio:.0%} of non-junk values parse as numbers ({kind})"
            )

    if _looks_identifier(series, name, options["id_min_rows"],
                         options["id_unique_ratio"]):
        return "identifier", "unique, code-shaped values"

    avg_len = non_null.head(1000).str.len_chars().mean() or 0.0
    if (distinct <= options["categorical_max_distinct"]
            and unique_ratio <= options["categorical_max_distinct_frac"]
            and avg_len <= options["text_min_avg_len"]):
        return "categorical", f"{distinct} distinct, avg len {avg_len:.0f}"

    return "text", f"{distinct} distinct, avg len {avg_len:.0f}"


def infer_column_roles(df, options):
    """{column: {"role", "evidence", "dtype", "distinct", "null_frac", "sample"}}.

    Content-driven.  ``options['column_roles']`` pins any column explicitly.
    Used by PHASE 1.5 and by the standalone profiler in ``profile.py``.
    """
    pinned = options.get("column_roles") or {}
    out = {}
    n_rows = df.height or 1
    # Roles are STRUCTURAL - a representative sample settles them and keeps
    # profiling ~O(1) on huge inputs.  Full-frame stats (null_frac, distinct)
    # are still computed exactly on the column below.
    sample_n = int(options.get("profile_sample_rows", 0) or 0)
    sample = (
        df.head(sample_n) if 0 < sample_n < df.height else df
    )
    for column in df.columns:
        if column in (_ROW_ID, _DROP_REASON) or column.startswith("flag_"):
            continue
        series = df[column]
        if column in pinned:
            role, evidence = pinned[column], "pinned via column_roles"
        elif not options.get("role_inference", True):
            role, evidence = "unknown", "role inference disabled"
        else:
            role, evidence = _infer_one_role(sample[column], column, options)
        out[column] = {
            "role": role,
            "evidence": evidence,
            "dtype": str(series.dtype),
            "distinct": int(series.drop_nulls().n_unique()),
            "null_frac": round(series.null_count() / n_rows, 4),
            "sample": [str(v) for v in series.drop_nulls().head(3).to_list()],
        }
    return out

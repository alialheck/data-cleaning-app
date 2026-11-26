"""Small, side-effect-free questions about one column's values."""

import re

import polars as pl

# Column-name hints.
# Column-name hints.
_ID_NAME_RE = re.compile(
    r"(^|_)(id|ids|uuid|guid|code|codes|key|ref|no|num|number|phone|mobile|"
    r"msisdn|tel|fax|postal|postcode|zip|zipcode|account|acct|sku|isbn|ssn|"
    r"vin|imei|iban)($|_)",
    re.I,
)

# Contact details and document numbers: never a quantity, even when the values
# repeat (a shared family phone), so they are never averaged or invented.
_CODE_NAME_RE = re.compile(
    r"(^|_)(phone|telephone|mobile|msisdn|tel|fax|whatsapp|postal|postcode|zip|zipcode|"
    r"account|acct|iban|ssn|imei|isbn|passport|national_id)($|_)|"
    r"هاتف|جوال|خليوي|رقم_الهوية|جواز",
    re.I,
)

_DATE_NAME_RE = re.compile(
    r"(^date$|_date$|^date_|_date_|datetime|date_time|timestamp|_dt$|_ts$)", re.I
)

# Internal columns that must never be treated as data (deduplication, outlier
# detection, categorical checks, ...).
_ROW_ID = "__row_id"
_DROP_REASON = "__drop_reason"


def standardize_name(name):
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _data_columns(df):
    """Every column that carries real data (no internals, no indicator columns)."""
    return [
        column
        for column in df.columns
        if column not in (_ROW_ID, _DROP_REASON)
        and not column.startswith("flag_")
    ]


def _string_columns(df):
    return [c for c in _data_columns(df) if df[c].dtype == pl.String]


def _too_long_for_number(series):
    """True when some integer has more digits than a 64-bit number can hold
    exactly: it is a code, and converting it would change it."""
    digits = series.drop_nulls().str.strip_chars().str.extract(r"^[+-]?(\d{16,})$", 1).drop_nulls()
    return bool(digits.len()) and digits.cast(pl.Int64, strict=False).null_count() > 0


def _looks_numeric(series):
    non_null = series.drop_nulls()
    if non_null.len() == 0 or _too_long_for_number(non_null):
        return False
    return non_null.cast(pl.Float64, strict=False).null_count() == 0

_DECIMAL_COMMA = r"^[^\d]*\d+,(\d{1,2}|\d{4,})[^\d]*$"

_GROUPED_DOTS = r"^[^\d]*\d{1,3}(\.\d{3})+(,\d+)?[^\d]*$"


def _strip_numeric(series, strip_chars):
    """Text without currency / grouping characters, so it can parse as a number.

    A comma is a thousands separator ("1,234.50") unless the column uses it as
    the decimal mark ("3,5", "1.234,50"), where dropping it would multiply the
    value.  A column that mixes both styles is returned unchanged: there is no
    safe reading.
    """
    if not strip_chars:
        return series
    if "," in strip_chars and bool(series.str.contains(_DECIMAL_COMMA).any()):
        dotted = series.filter(series.str.contains(".", literal=True))
        if dotted.len() and not bool(
            (dotted.str.contains(_GROUPED_DOTS)).all()
        ):
            return series
        if dotted.len():
            series = series.str.replace_all(".", "", literal=True)
        series = series.str.replace_all(",", ".", literal=True)
    return series.str.replace_all("[" + re.escape(strip_chars) + "]", "")


def _junk_upper(options):
    return [t.strip().upper() for t in (options.get("numeric_junk_tokens") or [])]


def _drop_junk(series_non_null, junk_upper):
    """Drop the hard-junk values from an already-non-null String Series."""
    if not junk_upper:
        return series_non_null
    keep = ~series_non_null.str.strip_chars().str.to_uppercase().is_in(junk_upper)
    return series_non_null.filter(keep)


def _numeric_parse_ratio(series, strip_chars, junk_upper):
    """Fraction of non-null, non-junk values that parse as a real number.

    Currency / grouping characters are stripped first, so ``"$1,234.50"`` counts
    as numeric.  Junk tokens (``ERROR``, ``UNKNOWN`` ...) are removed from the
    denominator - they are destined to become null, not evidence of "text".
    """
    non_null = series.drop_nulls().str.strip_chars()
    non_null = _drop_junk(non_null, junk_upper)
    n = non_null.len()
    if n == 0:
        return 0.0
    non_null = _strip_numeric(non_null, strip_chars)
    if _too_long_for_number(non_null):
        return 0.0
    parsed_nulls = non_null.cast(pl.Float64, strict=False).null_count()
    return (n - parsed_nulls) / n


def _has_zero_padded_codes(series):
    non_null = series.drop_nulls()
    if non_null.len() == 0:
        return False
    # "007" and "2E10" are codes: as numbers they would become 7 and 20000000000
    return bool(non_null.str.contains(r"^-?0[0-9]|^\d+[eE]\d+$").any())


def _boolean_profile(series, true_tokens, false_tokens, min_ratio):
    """(is_boolean, n_invalid) for a text column under the given vocab / ratio."""
    non_null = series.drop_nulls().str.strip_chars().str.to_lowercase()
    total = non_null.len()
    if total == 0:
        return False, 0
    vocab = set(true_tokens) | set(false_tokens)
    n_valid = int(non_null.is_in(list(vocab)).sum())
    if n_valid / total < min_ratio:
        return False, 0
    return True, total - n_valid

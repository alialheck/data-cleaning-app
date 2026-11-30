"""What kind of table is this?  Read from the data, never from a file name.

Two shapes matter to the detection phase:

* **records** - one row per person / sale / visit.  Two rows that agree on
  almost everything may be the same thing entered twice.
* **totals** - a table of figures broken down by a few dimensions
  (year x age group x municipality -> count).  Every row is one cell of that
  grid, so rows that share all but one dimension are *neighbours*, never
  duplicates, and the figures are judged against the same cell in other
  periods rather than against every other number in the column.

A table is "totals" when a combination of 2-4 dimension columns (categories,
dates, years) is unique for every row AND covers at least half of all possible
combinations.  The coverage test is what separates a real grid from columns
that happen to be unique by chance in a short list of records.
"""

import itertools
import math
import re

import polars as pl

_TIME_NAME_RE = re.compile(
    r"(^|_)(year|years|yr|month|months|quarter|period|week|season|fiscal_year)($|_)"
    r"|السنة|سنة|العام|الشهر|الفترة|الربع",
    re.I,
)
_DIMENSION_ROLES = ("categorical", "boolean", "datetime", "month_name")
MIN_ROWS = 20           # fewer rows: a grid cannot be told from chance
MIN_COVERAGE = 0.5      # rows / possible combinations
MAX_KEY_COLUMNS = 4
MAX_CANDIDATES = 12


def is_time_column(df, column, role):
    """A date, a month, or a year-like column (by content or by name)."""
    series = df[column]
    if role in ("datetime", "month_name") or series.dtype in (pl.Date, pl.Datetime):
        return True
    values = series.drop_nulls()
    if values.len() == 0 or values.n_unique() > 200:
        return False
    if series.dtype.is_integer():
        if 1900 <= values.min() and values.max() <= 2100 and values.n_unique() <= 60:
            return True
        return bool(_TIME_NAME_RE.search(column))
    return series.dtype == pl.String and bool(_TIME_NAME_RE.search(column))


def _find_key(df, candidates):
    """Smallest unique combination with good coverage (best coverage wins).

    Up to 1% of rows may share a key: those are the conflicts worth reporting
    (one cell given twice with different figures), not a reason to miss the grid.
    """
    n = df.height
    allowed = max(2, n // 100)          # rows; one cell given twice is two rows
    cards = {c: df[c].n_unique() for c in candidates}
    usable = sorted((c for c in candidates if 2 <= cards[c] <= n // 2), key=cards.get)
    usable = usable[:MAX_CANDIDATES]
    for size in range(2, min(MAX_KEY_COLUMNS, len(usable)) + 1):
        found = []
        for combo in itertools.combinations(usable, size):
            cells = math.prod(cards[c] for c in combo)
            if cells < n - allowed or n / cells < MIN_COVERAGE:
                continue
            if df.select(pl.struct(list(combo)).is_duplicated().sum()).item() <= allowed:
                found.append((n / cells, combo))
        if found:
            coverage, combo = max(found, key=lambda x: x[0])
            return list(combo), coverage
    return None, 0.0


def dataset_shape(df, data_columns, roles_by_name, id_like):
    """``{"kind", "key", "time", "measures", "coverage"}`` for the report and
    for detection.  ``key`` is empty for record tables."""
    roles = roles_by_name or {}
    time_cols = [c for c in data_columns
                 if c not in id_like and is_time_column(df, c, roles.get(c))]
    candidates = [c for c in data_columns if c not in id_like
                  and (c in time_cols or roles.get(c) in _DIMENSION_ROLES)]
    key, coverage = (None, 0.0)
    distinct = df.unique(subset=data_columns) if data_columns else df
    if distinct.height >= MIN_ROWS and len(candidates) >= 2:
        key, coverage = _find_key(distinct, candidates)
    measures = [c for c in data_columns
                if c not in id_like and c not in (key or []) and c not in time_cols
                and df[c].dtype.is_numeric() and df[c].dtype != pl.Boolean]
    totals = bool(key) and bool(measures)
    return {
        "kind": "totals" if totals else "records",
        "key": key if totals else [],
        "time": [c for c in time_cols if totals and c in key] or time_cols,
        "measures": measures,
        "coverage": round(coverage, 3) if totals else None,
    }

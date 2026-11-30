"""Reading dates: which format a column uses, and day / month mix-ups."""

import polars as pl

from app.etl.values import _DATE_NAME_RE, _drop_junk

# Formats tried (in addition to Polars' own inference) when parsing date text.
_DATE_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y",
    "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y", "%Y%m%d", "%d %b %Y", "%d %B %Y",
)

# Regex strings passed straight to Polars' ``str.contains`` (Rust regex engine,
# which accepts a leading ``(?i)`` inline flag).  Kept as strings, not
# ``re.compile`` objects, because Python's ``.pattern`` would drop the flag.
_MONTH_TOKEN_RE = r"(?i)^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?$"

# A value that "looks like a date": digits split by / - . or a spelled month.
_DATELIKE_RE = (
    r"(?i)\d[/.\-]\d|\d{4}[/.\-]\d{2}|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b"
)


def _parse_datelike(series, report_ratio=0.5, quick=False, min_ratio=0.6):
    """Pick the date interpretation that parses the most values.

    Returns a dict:
        parsed          - the parsed Series (Date or Datetime)
        n_parsed        - non-null count after parsing
        format          - human label of the winning interpretation
        rivals          - [{"format", "n_parsed", "differs"}] for every other
                          interpretation that parsed >= report_ratio * n_parsed
                          values; ``differs`` is the number of rows where it
                          disagrees with the winner
        ambiguous       - True when any rival disagrees on >= 1 row
    or ``None`` when nothing parsed.

    ``quick=True`` (used during profiling) stops at the first format that clears
    ``min_ratio`` of the non-null values and skips rival / ambiguity analysis -
    an order-of-magnitude faster on wide data.  The full ambiguity analysis then
    runs once, in phase 3.5, only on the handful of confirmed date columns.
    """
    n_total = series.len()
    candidates = []

    def _try(label, fn):
        try:
            parsed = fn()
        except Exception:
            return None
        if parsed.dtype not in (pl.Date, pl.Datetime):
            return None
        got = parsed.drop_nulls().len()
        if got:
            candidates.append((label, parsed, got))
        return got

    _casters = [
        ("ISO (inferred)", lambda: series.str.to_date(strict=False)),
        ("ISO datetime (inferred)", lambda: series.str.to_datetime(strict=False)),
    ]
    for fmt in _DATE_FORMATS:
        _casters.append((fmt, lambda f=fmt: series.str.to_date(f, strict=False)))
        _casters.append(
            (fmt + " %H:%M:%S", lambda f=fmt: series.str.to_datetime(f, strict=False))
        )

    for label, fn in _casters:
        got = _try(label, fn)
        if quick and got and n_total and got >= min_ratio * n_total:
            return {
                "parsed": candidates[-1][1], "n_parsed": got,
                "format": label, "rivals": [], "ambiguous": False,
            }

    candidates = [c for c in candidates if c[2] > 0]
    if not candidates:
        return None

    candidates.sort(key=lambda c: c[2], reverse=True)
    win_label, win_parsed, win_n = candidates[0]

    rivals = []
    win_date = win_parsed.cast(pl.Date, strict=False)
    for label, parsed, n in candidates[1:]:
        if n < report_ratio * win_n:
            continue
        differs = int(
            (parsed.cast(pl.Date, strict=False) != win_date)
            .fill_null(False).sum()
        )
        rivals.append({"format": label, "n_parsed": n, "differs": differs})

    # Only an *equally complete* rival (parses as many rows as the winner) that
    # disagrees on a row makes the parse genuinely ambiguous.  A rival that
    # fails on some rows the winner handled is simply the weaker reading (this
    # is how a value like "13/06/2021" disambiguates DD/MM from MM/DD).
    ambiguous = any(
        r["n_parsed"] >= win_n and r["differs"] > 0 for r in rivals
    )

    return {
        "parsed": win_parsed,
        "n_parsed": win_n,
        "format": win_label,
        "rivals": rivals,
        "ambiguous": ambiguous,
    }


def _numeric_dmy_separator(series):
    """The separator of a swap-prone ``d[d]<sep>m[m]<sep>yyyy`` numeric column.

    Returns ``"-"`` / ``"/"`` / ``"."`` when *every* sampled value is two 1-2
    digit fields and a 4-digit year, so day and month could be exchanged; else
    ``None`` (ISO ``yyyy-mm-dd``, spelled months, ``yyyymmdd`` are all excluded).
    """
    sample = series.drop_nulls().str.strip_chars().head(500)
    if sample.len() == 0 or bool(sample.str.contains(r"[A-Za-z]").any()):
        return None
    for sep in ("-", "/", "."):
        pat = r"^\d{1,2}\%s\d{1,2}\%s\d{4}$" % (sep, sep)
        if bool(sample.str.contains(pat).all()):
            return sep
    return None


def _repair_dm_swaps(series, result):
    """Re-parse the rows the dominant field order missed, with day/month swapped.

    A value like ``"05-25-2026"`` in an otherwise ``DD-MM-YYYY`` column fails
    that reading (there is no month 25) but parses fine as ``MM-DD-YYYY``.  The
    dominant order is read straight from the data (whichever of the two parses
    more rows), so this works even when the winning parser was Polars' format
    inference.  Only rows the winner left ``null`` are touched - it can recover
    data, never rewrite an already-parsed date.

    Returns ``(parsed_series, n_repaired)`` - replaces ``result["parsed"]``.
    """
    won = result["parsed"]
    if won.dtype not in (pl.Date, pl.Datetime):
        return won, 0
    sep = _numeric_dmy_separator(series)
    if sep is None:
        return won, 0

    dmy = series.str.to_date(f"%d{sep}%m{sep}%Y", strict=False)
    mdy = series.str.to_date(f"%m{sep}%d{sep}%Y", strict=False)
    n_dmy, n_mdy = dmy.drop_nulls().len(), mdy.drop_nulls().len()
    if n_dmy == n_mdy:
        return won, 0                      # no dominant order -> can't decide
    minor = mdy if n_dmy > n_mdy else dmy
    if minor.dtype != won.dtype:
        minor = minor.cast(won.dtype, strict=False)

    tmp = pl.DataFrame({"won": won, "minor": minor, "src": series})
    repair = (
        pl.col("won").is_null()
        & pl.col("src").is_not_null()
        & pl.col("minor").is_not_null()
    )
    n = int(tmp.select(repair.alias("m")).to_series().sum())
    if not n:
        return won, 0
    merged = tmp.select(
        pl.when(repair).then(pl.col("minor")).otherwise(pl.col("won")).alias("v")
    ).to_series()
    return merged, n


_TIMES = ("", " %H:%M", " %H:%M:%S", " %I:%M %p", "T%H:%M:%S")


def _parse_remaining(series, won):
    """Read the values the column's main format missed, one written shape at a time.

    A column can mix "2024-04-06 08:45:03" with "06-04-2024" and "04/06/2024
    08:45".  Each shape (digits -> 9) gets the format that reads most of its
    values; a shape that two formats read equally well but differently (day
    and month both <= 12 throughout) is left unread rather than guessed.
    Already-read values are never changed.  Returns ``(series, n_read)``.
    """
    if won.dtype not in (pl.Date, pl.Datetime):
        return won, 0
    src = series.cast(pl.String).str.strip_chars()
    frame = pl.DataFrame({"won": won, "src": src}).with_row_index("i")
    todo = frame.filter(pl.col("won").is_null() & pl.col("src").is_not_null()
                        & (pl.col("src") != ""))
    if todo.height == 0:
        return won, 0
    todo = todo.with_columns(pl.col("src").str.replace_all(r"\d", "9")
                             .str.replace_all(r"[A-Za-z]+", "a").alias("shape"))
    read_rows = []
    for (shape,), group in todo.group_by("shape"):
        values = group["src"]
        best = []
        for fmt in _DATE_FORMATS:
            for t in _TIMES:
                try:
                    got = values.str.to_datetime(fmt + t, strict=False)
                except Exception:  # noqa: BLE001 - a format this text cannot take
                    continue
                n = got.drop_nulls().len()
                if n:
                    best.append((n, got))
        if not best:
            continue
        best.sort(key=lambda b: b[0], reverse=True)
        n, got = best[0]
        if any(m == n and not bool((g == got).fill_null(True).all()) for m, g in best[1:]):
            continue                                  # equally good, different dates
        read_rows.append(group.select("i").with_columns(got.alias("new")))
    if not read_rows:
        return won, 0
    found = pl.concat(read_rows).filter(pl.col("new").is_not_null())
    merged = (frame.join(found, on="i", how="left")
              .select(pl.coalesce(pl.col("won"), pl.col("new").cast(won.dtype)))
              .to_series().alias(won.name))
    return merged, found.height


def _all_month_names(series, min_ratio=0.9):
    non_null = series.drop_nulls().str.strip_chars()
    n = non_null.len()
    if n == 0:
        return False
    hits = int(non_null.str.contains(_MONTH_TOKEN_RE).sum())
    return hits / n >= min_ratio


def _content_is_datelike(series, name, min_parse_ratio, junk_upper=()):
    """Return the _parse_datelike result only if the column really is dates.

    Guards against years / ids / plain numbers:

    * MOST raw strings (>= 50%) must contain a date separator or a spelled-out
      month - unless the column is *named* like a date (``_DATE_NAME_RE``), in
      which case that gate is relaxed; OR every value is 8-digit ``YYYYMMDD``;
    * ``_parse_datelike`` must then cover >= ``min_parse_ratio`` of the non-null,
      non-junk values (``ERROR``/``UNKNOWN`` are destined for null, so they do
      not count as "not a date"); and
    * the resulting years must land in 1900..2100.
    """
    non_null = series.drop_nulls().str.strip_chars()
    non_null = _drop_junk(non_null, list(junk_upper))
    n = non_null.len()
    if n == 0:
        return None
    sample = non_null.head(1000)
    datelike_frac = float(sample.str.contains(_DATELIKE_RE).fill_null(False).mean() or 0)
    all_yyyymmdd = bool(sample.str.contains(r"^\d{8}$").all())
    name_hint = bool(_DATE_NAME_RE.search(name))
    if not (datelike_frac >= 0.5 or all_yyyymmdd or name_hint):
        return None
    # quick=True: stop at the first format clearing the bar, no rival analysis
    parsed = _parse_datelike(non_null, quick=True, min_ratio=min_parse_ratio)
    if parsed is None or parsed["n_parsed"] < min_parse_ratio * n:
        return None
    years = parsed["parsed"].cast(pl.Date, strict=False).dt.year().drop_nulls()
    if years.len() and (years.min() < 1900 or years.max() > 2100):
        return None
    return parsed

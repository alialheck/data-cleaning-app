"""Read an uploaded CSV / Excel file into a frame without altering its values.

CSV cells are read as text and a column becomes a number only when that loses
nothing: ``"03123456"`` (a phone number) and 20-digit codes stay text.  Anything
the reader cannot keep is reported in the second return value, never dropped
silently.
"""

from __future__ import annotations

import codecs
import csv
import io
import zipfile
from pathlib import Path

import polars as pl

from app.config import MAX_EXPANDED_BYTES

ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")

_CSV_DELIMITERS = ",;\t|"
_BOMS = ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
         (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"))
_CHUNK = 4 * 1024 * 1024

_INTEGER = r"^-?(0|[1-9]\d{0,17})$"                 # always fits Int64, no padding
# at most 15 whole digits: more would be rounded by a 64-bit float
# (an exponent needs a sign: "2E10" is a product code)
_DECIMAL = r"^-?((0|[1-9]\d{0,14})(\.\d+)?|\.\d+)([eE][+-]\d{1,2})?$"
_BOOLEAN = r"(?i)^(true|false)$"


class FileTooLarge(ValueError):
    """The file is small on disk but too large once opened."""


class UnreadableFile(ValueError):
    """The content is not a usable table (the message is safe to show)."""


# --------------------------------------------------------------------------- #
# text decoding
# --------------------------------------------------------------------------- #
def _is_utf8(raw: bytes) -> bool:
    """Checked in chunks, so a large file is not copied just to validate it."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        for start in range(0, len(raw), _CHUNK):
            decoder.decode(raw[start:start + _CHUNK])
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def decode_csv_bytes(raw: bytes) -> bytes:
    """The CSV as UTF-8 bytes (polars reads nothing else).

    Arabic Excel exports are cp1256; Western ones cp1252.  Both decode almost
    any byte string, so pick cp1256 when most of its non-ASCII output is Arabic
    script, else cp1252, with latin-1 (never fails) as the floor.
    """
    for bom, encoding in _BOMS:                      # Excel's "Unicode text"
        if raw.startswith(bom):
            try:
                return raw.decode(encoding).encode("utf-8")
            except UnicodeDecodeError:
                break
    if _is_utf8(raw):
        return raw
    try:
        arabic = raw.decode("cp1256")
        non_ascii = [ch for ch in arabic if ord(ch) > 127]
        if non_ascii and sum("\u0600" <= ch <= "ۿ" for ch in non_ascii) > 0.6 * len(non_ascii):
            return arabic.encode("utf-8")
    except UnicodeDecodeError:
        pass
    for encoding in ("cp1252", "latin-1"):
        try:
            return raw.decode(encoding).encode("utf-8")
        except UnicodeDecodeError:
            continue
    return raw  # unreachable: latin-1 accepts every byte


def sniff_delimiter(data: bytes) -> str:
    """The candidate that appears most often in the header line (comma on a
    tie or when none appear)."""
    head = data[:65536].decode("utf-8", errors="ignore").lstrip("\ufeff")
    first_line = next((line for line in head.splitlines() if line.strip()), "")
    counts = {d: first_line.count(d) for d in _CSV_DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > counts[","] else ","


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def _typed(series: pl.Series) -> pl.Series:
    """A text column as Int64 / Float64 / Boolean when every value survives it."""
    values = series.drop_nulls()
    if values.len() == 0:
        return series
    if not values.head(50).str.contains(r"^[-\d.tTfF]").all():       # cheap way out
        return series
    if values.str.contains(_INTEGER).all():
        return series.cast(pl.Int64)
    if values.str.contains(_DECIMAL).all():
        return series.cast(pl.Float64)
    if values.str.contains(_BOOLEAN).all():
        return series.str.to_lowercase() == "true"
    return series


def _ragged_rows(data: bytes, separator: str, width: int) -> int:
    reader = csv.reader(io.StringIO(data.decode("utf-8", errors="replace")), delimiter=separator)
    try:
        return sum(1 for row in reader if len(row) > width)
    except csv.Error:
        return 0


def _read_csv(path: Path) -> tuple[pl.DataFrame, list[str]]:
    data = decode_csv_bytes(path.read_bytes())
    separator, warnings = sniff_delimiter(data), []
    options = dict(separator=separator, infer_schema=False)
    try:
        df = pl.read_csv(data, **options)
    except pl.exceptions.NoDataError:
        raise UnreadableFile("The file is empty.") from None
    except pl.exceptions.ComputeError:
        try:
            df = pl.read_csv(data, truncate_ragged_lines=True, **options)
        except pl.exceptions.PolarsError:
            raise UnreadableFile("The file is not a valid CSV table.") from None
        cut = _ragged_rows(data, separator, df.width)
        if cut:
            warnings.append(f"{cut} row(s) have more values than there are columns; "
                            f"the extra values were left out.")
    return df.with_columns(_typed(df[c]) for c in df.columns), warnings


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #
def _check_expanded_size(path: Path) -> None:
    """A workbook is a zip: a few MB can expand to many GB."""
    try:
        with zipfile.ZipFile(path) as z:
            expanded = sum(i.file_size for i in z.infolist())
    except zipfile.BadZipFile:
        return                              # legacy .xls, or the reader reports it
    if expanded > MAX_EXPANDED_BYTES:
        raise FileTooLarge("This workbook is too large once opened (over "
                           f"{MAX_EXPANDED_BYTES // 1024 ** 2} MB).")


def _read_excel(path: Path) -> tuple[pl.DataFrame, list[str]]:
    import fastexcel

    _check_expanded_size(path)
    try:
        # by content, not by extension: exports are often named .xls but are .xlsx
        data = path.read_bytes()
        names = fastexcel.read_excel(data).sheet_names
        df = pl.read_excel(io.BytesIO(data), infer_schema_length=None)
    except pl.exceptions.NoDataError:
        raise UnreadableFile("The first sheet is empty.") from None
    except Exception as exc:  # noqa: BLE001 - corrupt workbooks fail in many ways
        raise UnreadableFile("The file is not a valid Excel workbook.") from exc
    warnings = []
    if len(names) > 1:
        warnings.append(f"Only the first sheet ({names[0]}) was read; the workbook has "
                        f"{len(names)} sheets.")
    return df, warnings


def read_dataset(path) -> tuple[pl.DataFrame, list[str]]:
    """(frame, warnings the user should see)."""
    path = Path(path)
    df, warnings = (_read_csv if path.suffix.lower() == ".csv" else _read_excel)(path)
    if df.width == 0:
        raise UnreadableFile("The file has no columns.")
    # a value JSON, CSV and Excel cannot carry is not a measurement
    floats = [c for c, t in df.schema.items() if t in (pl.Float32, pl.Float64)]
    df = df.with_columns(
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).alias(c) for c in floats)
    return df, warnings

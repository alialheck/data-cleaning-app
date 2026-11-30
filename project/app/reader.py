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


def _head_lines(data: bytes, limit: int = 50) -> list[str]:
    head = data[:65536].decode("utf-8", errors="ignore").lstrip("\ufeff")
    lines = [line for line in head.splitlines() if line.strip()]
    if len(data) > 65536 and len(lines) > 1:
        lines = lines[:-1]                       # the last one may be cut in half
    return lines[:limit]


def _fields(line: str, delimiter: str) -> int:
    try:
        return len(next(csv.reader([line], delimiter=delimiter)))
    except (csv.Error, StopIteration):
        return line.count(delimiter) + 1


def sniff_delimiter(data: bytes) -> str:
    """The delimiter that splits the most lines into the same number of fields.

    Judged on the first lines, not only the first one: a file can start with a
    title ("|1x3 Cross validator") that has no delimiter at all.  Comma on a tie
    or when nothing splits.
    """
    lines = _head_lines(data)
    best, best_score = ",", (0, 0)
    for d in _CSV_DELIMITERS:
        counts = [_fields(line, d) for line in lines]
        common = max(set(counts), key=counts.count) if counts else 1
        score = (counts.count(common) if common > 1 else 0, common)
        if score > best_score or (score == best_score and d == ","):
            best, best_score = d, score
    return best


def _preamble(data: bytes, separator: str) -> int:
    """How many lines before the table are a title or notes: lines with fewer
    fields than the table's usual width, before the first line that has it."""
    lines = _head_lines(data)
    counts = [_fields(line, separator) for line in lines]
    if len(counts) < 3:
        return 0
    width = max(set(counts), key=counts.count)
    if width < 2 or counts[0] >= width:
        return 0
    skip = next((i for i, c in enumerate(counts) if c == width), 0)
    # only short lines may be skipped, and at most a few of them
    return skip if skip <= 10 and all(c < width for c in counts[:skip]) else 0


def _number(text: str) -> bool:
    try:
        float(text.replace(",", ""))
        return True
    except ValueError:
        return False


def _header_is_data(header: list[str], df: pl.DataFrame) -> bool:
    """True when the first line is a record, not column names.

    A real header names its columns: "age" does not occur inside the age column.
    A first record repeats its columns' contents: a category that appears below
    it ("State-gov"), or a number heading a column of numbers.  Years heading a
    table of totals ("2019, 2020") are names, so numbers alone only count when
    some are not whole years.
    """
    if len(header) < 2 or len(header) != df.width or df.height < 5:
        return False
    text_hits = number_hits = odd_numbers = 0
    for cell, column in zip(header, df.columns):
        cell = cell.strip()
        if not cell:
            continue
        values = df[column].drop_nulls().cast(pl.String).str.strip_chars()
        if _number(cell):
            numeric = values.head(2000).str.replace_all(",", "").cast(pl.Float64, strict=False)
            if numeric.is_not_null().mean() >= 0.8:
                number_hits += 1
                if not (cell.isdigit() and 1800 <= int(cell) <= 2200):
                    odd_numbers += 1
        elif values.is_in([cell]).any():
            text_hits += 1
    hits = text_hits + number_hits
    return hits >= max(2, (len(header) + 1) // 2) and (text_hits >= 1 or odd_numbers >= 2)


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
    skip = _preamble(data, separator)
    if skip:
        first = _head_lines(data)[0]
        warnings.append(f"Skipped {skip} line(s) above the table (starting {first[:60]!r}).")
    options = dict(separator=separator, infer_schema=False, skip_rows=skip)

    def read(**extra):
        try:
            return pl.read_csv(data, **options, **extra)
        except pl.exceptions.NoDataError:
            raise UnreadableFile("The file is empty.") from None
        except pl.exceptions.ComputeError:
            try:
                df = pl.read_csv(data, truncate_ragged_lines=True, **options, **extra)
            except pl.exceptions.PolarsError:
                raise UnreadableFile("The file is not a valid CSV table.") from None
            cut = _ragged_rows(data, separator, df.width)
            if cut:
                warnings.append(f"{cut} row(s) have more values than there are columns; "
                                f"the extra values were left out.")
            return df

    df = read()
    header_line = _head_lines(data)[skip] if len(_head_lines(data)) > skip else ""
    header = next(csv.reader([header_line], delimiter=separator), [])
    if _header_is_data(header, df):
        df = read(has_header=False, new_columns=[f"column_{i + 1}" for i in range(df.width)])
        warnings.append(f"The file has no header row, so the columns were named "
                        f"column_1 to column_{df.width}; the first line was kept as data.")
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

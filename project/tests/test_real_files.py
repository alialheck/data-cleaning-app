"""Bugs found by cleaning public datasets (UCI adult / automobile / bank, online
retail, ISO country codes, crime and cafe practice files).  Each test rebuilds
the shape of the problem with made-up values, so no dataset is hard-coded."""

from __future__ import annotations

import polars as pl

from app.etl.clean import clean_dataset
from app.reader import read_dataset

N = 60


def clean(df, **options):
    """Every row gets its own id: repeated rows would (rightly) be removed."""
    df = df.with_columns(pl.Series("ref", [f"r{i}" for i in range(df.height)]))
    return clean_dataset(df, options)


def write(tmp_path, text, name="f.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def test_a_file_without_a_header_keeps_its_first_record(tmp_path):
    rows = [f"{30 + i % 40}, {'State-gov' if i % 2 else 'Private'}, {77516 + i}, Bachelors, >50K"
            for i in range(N)]
    df, warnings = read_dataset(write(tmp_path, "\n".join(rows) + "\n"))
    assert df.height == N and df.columns[0] == "column_1"
    assert df["column_1"][0] == 30 and "no header row" in warnings[0]


def test_years_as_column_names_are_still_a_header(tmp_path):
    rows = [f"Town {i},{i * 10},{i * 11},{i * 12}" for i in range(N)]
    df, warnings = read_dataset(write(tmp_path, "municipality,2019,2020,2021\n" + "\n".join(rows)))
    assert df.columns == ["municipality", "2019", "2020", "2021"] and not warnings


def test_a_named_header_is_never_taken_for_data(tmp_path):
    rows = [f"{20 + i},{'yes' if i % 2 else 'no'},{i * 1.5}" for i in range(N)]
    df, warnings = read_dataset(write(tmp_path, "age,smoker,score\n" + "\n".join(rows)))
    assert df.columns == ["age", "smoker", "score"] and not warnings


def test_a_title_line_above_the_table_is_skipped(tmp_path):
    rows = [f"{i},{'a' if i % 2 else 'b'},{i * 2}" for i in range(N)]
    df, warnings = read_dataset(write(tmp_path, "|1x3 Cross validator\nid,kind,value\n"
                                      + "\n".join(rows)))
    assert df.columns == ["id", "kind", "value"] and df.height == N
    assert "Skipped 1 line" in warnings[0]


# --------------------------------------------------------------------------- #
# values that look missing, or look like numbers, but are not
# --------------------------------------------------------------------------- #
def test_namibia_keeps_its_country_code():
    codes = [chr(65 + i // 26) + chr(65 + i % 26) for i in range(N)] + ["NA"]
    out, *_ = clean(pl.DataFrame({"country": [f"c{i}" for i in range(N + 1)], "alpha_2": codes}))
    assert "NA" in out["alpha_2"].to_list()


def test_na_in_ordinary_text_is_still_missing():
    out, *_ = clean(pl.DataFrame({"name": [f"person {i}" for i in range(N)] + ["NA"]}))
    assert "NA" not in out["name"].to_list()


def test_codes_with_letters_are_not_turned_into_numbers():
    invoices = [str(489434 + i // 3) for i in range(N)] + ["C489449", "C489450"]
    stock = [str(21000 + i) for i in range(N)] + ["85123A", "79323P"]
    df = pl.DataFrame({"invoice": invoices, "stockcode": stock,
                       "quantity": [str(i % 5 + 1) for i in range(N + 2)]})
    out, report, *_ = clean(df)
    assert "C489449" in out["invoice"].to_list() and "85123A" in out["stockcode"].to_list()
    assert report["column_roles"]["invoice"]["role"] == "identifier"
    assert out["invoice"].value_counts()["count"].max() <= 3          # nothing invented


def test_a_repeating_customer_id_is_never_filled_in():
    ids = [12000 + i % 7 for i in range(N)] + [None] * 20
    out, report, *_ = clean(pl.DataFrame({"customer_id": ids, "price": [1.5] * (N + 20)}))
    assert report["column_roles"]["customer_id"]["role"] == "identifier"
    assert out["customer_id"].null_count() == 20


def test_a_column_is_not_constant_just_because_it_starts_that_way():
    df = pl.DataFrame({"pdays": [-1] * 30_000 + list(range(1, 200))})
    _, report, *_ = clean(df)
    assert report["column_roles"]["pdays"]["role"] == "numeric"


def test_an_error_written_into_a_category_is_missing():
    items = ["Tea", "Cake", "ERROR", "#VALUE!"] * 15
    out, *_ = clean(pl.DataFrame({"item": items}))
    assert set(out["item"]) == {"Tea", "Cake", "Unknown"}


def test_error_is_a_real_level_in_a_log():
    levels = ["INFO", "WARN", "ERROR"] * 20
    out, *_ = clean(pl.DataFrame({"level": levels}))
    assert "ERROR" in out["level"].to_list()


# --------------------------------------------------------------------------- #
# nothing is made up
# --------------------------------------------------------------------------- #
def test_numbers_dates_and_yes_only_columns_stay_blank():
    df = pl.DataFrame({
        "age": [str(20 + i % 50) for i in range(N)] + [None] * 10,
        "visit": [f"2024-01-{1 + i % 28:02d}" for i in range(N)] + [None] * 10,
        "medication": ["Yes"] * 20 + [None] * (N - 10),
    })
    out, report, *_ = clean(df)
    assert out["age"].null_count() == 10 and out["visit"].null_count() == 10
    assert out["medication"].null_count() == N - 10
    assert out["age"].dtype == pl.Int64                     # whole numbers, blanks or not
    assert report["validation"]["passed"]


def test_numbers_are_filled_only_when_asked():
    df = pl.DataFrame({"age": [float(20 + i % 50) for i in range(N)] + [None] * 5})
    out, *_ = clean(df, impute_numbers=True)
    assert out["age"].null_count() == 0


def test_a_blank_takes_the_columns_own_spelling_of_unknown():
    out, *_ = clean(pl.DataFrame({"place": ["In-store", "UNKNOWN", None, "Takeaway"] * 15}))
    assert set(out["place"]) == {"In-store", "UNKNOWN", "Takeaway"}


def test_a_value_the_other_columns_determine_is_calculated():
    qty = [1 + i % 5 for i in range(N)]
    price = [1.5 + (i % 4) for i in range(N)]
    total = [q * p for q, p in zip(qty, price)]
    qty[3], price[7], total[11] = None, None, None
    out, report, *_ = clean(pl.DataFrame({"quantity": qty, "price": price, "total": total}))
    assert out["quantity"][3] == 1 + 3 % 5 and out["price"][7] == 1.5 + 7 % 4
    assert out["total"][11] == (1 + 11 % 5) * (1.5 + 11 % 4)
    assert sum(report["recomputed_from_other_columns"].values()) == 3


def test_a_count_is_never_recomputed_as_a_fraction():
    qty = [1 + i % 5 for i in range(N)]
    price = [2.0 + (i % 3) for i in range(N)]
    total = [q * p for q, p in zip(qty, price)]
    qty[0], total[0] = None, 7.0                             # 7 / 2 = 3.5 items: no
    out, *_ = clean(pl.DataFrame({"quantity": qty, "price": price, "total": total}))
    assert out["quantity"][0] is None


# --------------------------------------------------------------------------- #
# dates and impossible values
# --------------------------------------------------------------------------- #
def test_dates_in_a_second_format_are_read_not_lost():
    iso = [f"2023-0{1 + i % 9}-1{i % 9} 08:30:00" for i in range(N)]
    other = ["25-04-2024", "13-02-2023", "06-04-2024"]
    out, report, *_ = clean(pl.DataFrame({"incident_datetime": iso + other}))
    assert out["incident_datetime"].null_count() == 0
    assert out["incident_datetime"][-3].year == 2024 and out["incident_datetime"][-3].month == 4
    assert report["date_parsing"][0]["other_formats_read"] == 3


def test_a_second_format_that_cannot_be_told_apart_is_not_guessed():
    iso = [f"2023-0{1 + i % 9}-1{i % 9}" for i in range(N)]
    out, *_ = clean(pl.DataFrame({"visit_date": iso + ["06/04/2024", "03/02/2024"]}))
    assert out["visit_date"].null_count() == 2


def test_impossible_ages_and_coordinates_are_all_flagged():
    df = pl.DataFrame({
        "suspect_age": [str(20 + i % 40) for i in range(N)] + ["-28", "262"],
        "latitude": [40.0 + i / 100 for i in range(N)] + [199.98, 41.0],
    })
    out, *_ = clean(df)
    assert out["flag_impossible_suspect_age"].sum() == 2
    assert out["flag_impossible_latitude"].sum() == 1

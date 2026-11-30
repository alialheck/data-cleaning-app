"""One test per bug found in the audit, so that none of them comes back."""

from __future__ import annotations

import io
import os
import time
import zipfile

import polars as pl
import pytest

from app.etl.clean import clean_dataset
from app.reader import read_dataset
from app.storage import storable_name

ROWS = range(40)


def csv(header, *rows):
    return header + "\n" + "\n".join(rows) + "\n"


def xlsx(df):
    pytest.importorskip("xlsxwriter")
    pytest.importorskip("fastexcel")
    b = io.BytesIO()
    df.write_excel(b)
    return b.getvalue()


# --------------------------------------------------------------------------- #
# values must survive
# --------------------------------------------------------------------------- #
def test_phone_numbers_keep_their_leading_zero(boss):
    out = boss.table("p.csv", csv("name,phone,zip", *(f"p{i},03{i:06d},{i:05d}" for i in ROWS)))
    assert out["phone"][0] == "03000000" and out["zip"][7] == "00007"


@pytest.mark.parametrize("digits", [16, 17, 18, 19, 20, 25, 40])
def test_long_numbers_keep_every_digit(boss, digits):
    values = [str(9 * 10 ** (digits - 1) + i) for i in ROWS]
    out = boss.table("n.csv", csv("name,total_amount", *(f"p{i},{v}" for i, v in enumerate(values))))
    assert out["total_amount"].to_list() == values


def test_long_numbers_as_text_do_not_break_the_engine():
    values = [f"1234567890123456789012{i:03d}" for i in ROWS]
    df = clean_dataset(pl.DataFrame({"barcode": values, "x": list(ROWS)}))[0]
    assert df["barcode"].cast(pl.String).to_list() == values


def test_product_codes_are_not_read_as_powers_of_ten(boss):
    values = [f"{i + 1}E{i % 9 + 1}" for i in ROWS]
    out = boss.table("c.csv", csv("item,k", *(f"{v},x{i}" for i, v in enumerate(values))))
    assert out["item"].to_list() == values


@pytest.mark.parametrize("given,want", [
    (["3,5", "4,25", "10,75"], [3.5, 4.25, 10.75]),
    (["1.234,50", "2.000,25", "12,75"], [1234.5, 2000.25, 12.75]),
    (["1,234.50", "2,000.25", "12.75"], [1234.5, 2000.25, 12.75]),
    (["1,234", "22,000", "3,500"], [1234, 22000, 3500]),
    (["$1,200", "$950", "$3,000.5"], [1200, 950, 3000.5]),
])
def test_decimal_commas_are_not_thousands_separators(given, want):
    df = clean_dataset(pl.DataFrame({"price": given * 10, "k": [f"x{i}" for i in range(30)]}))[0]
    assert df["price"].to_list()[:3] == want


def test_mixed_decimal_styles_are_left_alone():
    values = ["3,5", "4.25", "1,234.5"] * 10
    df = clean_dataset(pl.DataFrame({"price": values, "k": [f"x{i}" for i in range(30)]}))[0]
    assert df["price"].to_list() == values


# --------------------------------------------------------------------------- #
# identifiers are never invented
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("header,row", [
    ("customer_id,name", lambda i: f"{1000 + i if i != 5 else ''},n{i}"),
    ("phone,name", lambda i: f"{71000000 + i % 3 if i != 5 else ''},n{i}"),
    ("national_id,name", lambda i: f"{f'LB{i}X' if i != 5 else ''},n{i}"),
])
def test_missing_identifiers_stay_blank(boss, header, row):
    """Never someone else's id, and never a shared "Unknown" that would join
    every unknown customer to every other one."""
    out = boss.table("i.csv", csv(header, *(row(i) for i in ROWS)))
    assert out[header.split(",")[0]][5] is None


def test_pinned_integer_id_column(boss):
    data = csv("member,v", *(f"{i},{i * 2}" for i in ROWS))
    out = boss.table("pin.csv", data, {"id_columns": ["member"]})
    assert out["member"].to_list() == [str(i) for i in ROWS]


def test_ignored_column_is_left_alone():
    df = clean_dataset(pl.DataFrame({"keep": ["a", None] * 20, "v": list(ROWS)}),
                       {"column_roles": {"keep": "ignore"}})[0]
    assert df["keep"].null_count() == 20


# --------------------------------------------------------------------------- #
# incoming columns are never replaced
# --------------------------------------------------------------------------- #
def test_a_cleaned_file_can_be_cleaned_again(boss):
    first, content = boss.clean("a.csv", csv(
        "name,age,income", *(f"n{i},{i + 20},{10 ** 7 if i == 3 else i}" for i in ROWS)))
    ids = pl.read_csv(content)["row_id"].to_list()
    out = boss.table(first.json()["filename"], content)
    assert out["original_row_id"].to_list() == ids and "row_id" in out.columns
    assert any(c.startswith("source_flag_") for c in out.columns)


def test_text_columns_called_flag_do_not_break_cleaning(boss):
    rows = [f"red{i % 3},{i + 20}" for i in ROWS] + ["red1,900000"]
    out = boss.table("f.csv", csv("flag_color,age", *rows))
    assert out["source_flag_color"][0] == "red0"


def test_existing_age_group_columns_are_kept(boss):
    data = csv("name,age,gender,age_group,age_gender_group",
               *(f"n{i},{20 + i},M,mine{i % 3},his{i % 3}" for i in ROWS))
    out = boss.table("ag.csv", data, {"age_grouping": True, "classify_gender": True})
    assert out["age_group"][1] == "mine1" and out["age_gender_group"][1] == "his1"
    assert out["age_group_2"][0] == "20-24" and out["age_gender_group_2"][0] == "Man"


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
def test_nan_and_infinity_give_a_valid_answer(boss):
    data = csv("name,score", *(f"n{i},{'NaN' if i == 3 else 'inf' if i == 4 else i + .5}" for i in ROWS))
    out = boss.table("nan.csv", data)
    assert all(float(v) < 100 for v in out["score"] if v is not None)
    assert out["score"].null_count() == 2                   # NaN / inf: unknown, not made up


def test_extra_values_in_a_row_are_reported(boss):
    data = csv("a,b", *(f"x{i},{i}" for i in ROWS)) + "y,1,LOST\n"
    r, _ = boss.clean("r.csv", data)
    assert any("1 row(s) have more values" in w for w in r.json()["warnings"])
    assert boss.upload("r2.csv", data).json()["warnings"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le-bom", "cp1256"])
@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_encodings_and_separators(boss, encoding, sep):
    text = sep.join(["الاسم", "city", "العمر"]) + "\n" + "\n".join(
        sep.join([f"محمد {i}", "Beirut بيروت", str(20 + i)]) for i in ROWS) + "\n"
    raw = b"\xff\xfe" + text.encode("utf-16-le") if encoding == "utf-16-le-bom" else text.encode(encoding)
    out = boss.table("e.csv", raw)
    assert out["الاسم"][2] == "محمد 2" and out["city"][0] == "Beirut بيروت" and out["العمر"][2] == "22"


def test_other_sheets_are_reported(boss):
    xlsxwriter = pytest.importorskip("xlsxwriter")
    pytest.importorskip("fastexcel")
    b = io.BytesIO()
    with xlsxwriter.Workbook(b) as wb:
        for s in ("one", "two"):
            pl.DataFrame({"a": [1, 2], "s": [s, s]}).write_excel(wb, worksheet=s)
    r, _ = boss.clean("s.xlsx", b.getvalue())
    assert "first sheet (one)" in r.json()["warnings"][0]


def test_formula_text_stays_text(boss):
    r, content = boss.clean("f.xlsx", xlsx(pl.DataFrame({"a": ["=1+1", "@x", "+y"], "n": [1, 2, 3]})))
    assert r.status_code == 200
    sheet = zipfile.ZipFile(io.BytesIO(content)).read("xl/worksheets/sheet1.xml")
    assert b"<f>" not in sheet


def test_legacy_xls_becomes_a_real_xlsx(boss):
    r, content = boss.clean("old.xls", xlsx(pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})))
    assert r.status_code == 200, r.text
    assert r.json()["filename"] == "cleaned_old.xlsx" and content[:2] == b"PK"


def test_reading_types_only_what_is_safe(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(csv("i,f,b,z,e,m,n,s", "1,1.5,true,01,1E5,1,,a", "-20,.5,FALSE,2,2E9,x,,b",
                     "300,2e-3,true,3,3E1,2.5,,"), encoding="utf-8")
    df, _ = read_dataset(p)
    assert [str(t) for t in df.dtypes] == ["Int64", "Float64", "Boolean", "String", "String",
                                           "String", "String", "String"]
    assert df["n"].null_count() == 3 and df["f"].to_list() == [1.5, .5, .002]


# --------------------------------------------------------------------------- #
# file names
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("given,stored", [
    ("data.csv", "data.csv"), ("../../etc/passwd.csv", "passwd.csv"), ("C:\\x\\y.CSV", "y.csv"),
    ("a:b.csv", "a_b.csv"), ("a|b?*.csv", "a_b__.csv"), ("CON.csv", "_CON.csv"), ("con.x.csv", "_con.x.csv"),
    (".hidden.csv", "hidden.csv"), ("x\u202efdp.csv", "xfdp.csv"), ("a\nb.csv", "ab.csv"),
    ("trail. .csv", "trail.csv"), ("استبيان.csv", "استبيان.csv"),
    ("", None), ("..", None), (".csv", "csv"), ("\0.csv", None), ("   .csv", "csv"),
])
def test_file_names(given, stored):
    assert storable_name(given) == stored


def test_very_long_arabic_name(boss):
    r, content = boss.clean("استبيان_القبلي_لجلسات_الدعم_النفسي_" * 8 + ".csv", "a,b\n1,x\n2,y\n")
    assert r.status_code == 200 and content
    assert all(len(n.encode()) <= 255 for n in os.listdir(boss.ws.outputs))


def test_two_uploads_of_one_name_are_both_kept(boss):
    a = boss.upload("t.csv", "a,b\n1,first\n").json()["filename"]
    b = boss.upload("T.CSV", "a,b\n1,second\n2,x\n").json()["filename"]
    c = boss.upload("t.csv", "a,b\n1,third\n2,x\n3,y\n").json()["filename"]
    assert (a, b, c) == ("t.csv", "T (2).csv", "t (3).csv")
    assert [boss.get(f"/api/profile/{n}").json()["rows"] for n in (a, b, c)] == [1, 2, 3]


def test_one_stem_two_types_do_not_share_reports(boss):
    a = boss.upload("same.csv", "a,b\n1,x\n2,y\n").json()["filename"]
    b = boss.upload("same.xlsx", xlsx(pl.DataFrame({"z": ["q", "w"]}))).json()["filename"]
    ra, rb = (boss.post(f"/clean/{n}").json() for n in (a, b))
    assert ra["report_filename"] != rb["report_filename"]


# --------------------------------------------------------------------------- #
# degenerate tables
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("data", ["a,b\n", "a,b\n,\n,\n", "a\n1\n", "a,a,a\n1,2,3\n", ",,\n1,2,3\n",
                                  "a,b\n1,x", "a,b\r\n1,x\r\n", '"a ""q""","b\nc"\n1,2\n', "\n\na,b\n1,2\n"])
def test_odd_tables_are_cleaned(boss, data):
    r, _ = boss.clean("odd.csv", data)
    assert r.status_code == 200, (data, r.text)


@pytest.mark.parametrize("name,data", [
    ("e.csv", b""), ("e.csv", b"\n\n"), ("x.xlsx", b"not a workbook"), ("x.xlsx", b"PK\x03\x04broken"), ("x.xls", b"\xd0\xcf\x11\xe0junk"),
    ("q.csv", b'a,b\n"unclosed,1\n2,3\n'), ("n.csv", b"\x00\x01\x02\xff\xfe" * 50), ("t.txt", b"a,b\n1,2\n"), ("noext", b"a"), ("", b"a"),
])
def test_unusable_files_are_refused_politely(boss, name, data):
    r = boss.post("/upload", files={"file": (name or "x", data)}) if name else boss.post("/upload", files={"file": ("", data)})
    if r.status_code == 200:                          # readable after all: then it must also clean
        r = boss.post("/clean/" + r.json()["filename"])
        assert r.status_code == 200, r.text
        return
    assert r.status_code in (400, 413, 422), (name, r.status_code, r.text)
    assert "Traceback" not in r.text and "polars" not in r.text.lower()
    assert not [p for p in boss.ws.uploads.rglob("*") if p.is_file()]


def test_results_are_repeatable():
    df = pl.DataFrame({"ok": [True, False, None] * 20, "city": ["Beirut", "Beyrut", "Tyre", "Tyr", None] * 12})
    runs = [clean_dataset(df, {"fuzz": True, "row_id_style": "index", "impute_all": True}) for _ in range(5)]
    assert all(r[0].equals(runs[0][0]) for r in runs)
    assert all(r[1]["value_normalization"] == runs[0][1]["value_normalization"] for r in runs)


# --------------------------------------------------------------------------- #
# options
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("options", [
    {"text_case": 5}, {"min_values": 3}, {"column_roles": []}, {"null_tokens": 5}, {"fuzzy_columns": 3},
    {"outlier_iqr_multiplier": "a"}, {"value_normalization": {"columns": 5}}, {"profile_sample_rows": "x"},
    {"numeric_strip_chars": 5}, {"expected_categories": {"b": 5}}, {"fill_strategy": {"a": {"strategy": "constant", "value": {"x": 1}}}},
    {"cross_field_validators": {"x": {}}}, {"derivations": {}}, {"learned_rules": [1]}, {"detect_unknown_issues": True}, {"age_groups": [{}]},
    {"value_normalization": {"cache_path": "/etc/x"}}, {"value_normalization": {"verifier": {"model": "x"}}}, {"ai_learning": "x"},
    {"near_duplicate_max_differing": 0}, {"outlier_iqr_multiplier": -1}, {"nope": 1}, {"min_values": {"a": "x"}}, {"positive_sum_rules": [{}]},
    {"type_consistency_groups": ["a"]}, {"boolean_min_ratio": 7}, {"unicode_normalize": "X"}, {"age_group_range": 5}, {"trim_whitespace": 1},
])
def test_wrong_options_are_explained(boss, options):
    r, _ = boss.clean("o.csv", "a,b\n1,x\n2,y\n", options)
    assert r.status_code == 400 and r.json()["detail"]["error"] == "bad_options", r.text


@pytest.mark.parametrize("options", [{}, None, {"fuzz": True}, {"fuzzy_dedupe": "canonical"}, {"text_case": "upper"},
                                     {"outlier_action": "drop"}, {"fill_strategy": {"a": "median"}}, {"impute_all": False}])
def test_valid_options_still_work(boss, options):
    r, _ = boss.clean("o.csv", csv("a,b", *(f"{i},t{i % 4}" for i in ROWS)), options)
    assert r.status_code == 200, r.text


def test_cost_limits_cannot_be_raised(boss):
    cols = 40
    data = csv(",".join(f"c{i}" for i in range(cols)),
               *(",".join(str(r * c % 7) for c in range(cols)) for r in range(20)))
    t = time.time()
    r, _ = boss.clean("c.csv", data, {"near_duplicate_max_differing": 50, "near_duplicate_max_combos": 10 ** 12})
    assert r.status_code == 200 and time.time() - t < 10


@pytest.mark.slow
def test_merging_similar_values_stays_fast(boss):
    data = csv("town", *(f"{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}ville {i * 7919 % 99991} st" for i in range(4000)))
    t = time.time()
    r, _ = boss.clean("z.csv", data, {"fuzz": True})
    assert r.status_code == 200 and time.time() - t < 30


def test_filled_blanks_may_make_rows_alike():
    df = pl.DataFrame({"city": ["Tyre", "Tyre", "Saida", None] * 10, "ok": [True, None, False, None] * 10})
    out, report, _, _ = clean_dataset(df)
    assert report["self_check"]["passed"] and out.height == 3         # (one row was empty)


def test_blanks_can_be_left_as_they_are():
    df = pl.DataFrame({"a": [1, None, 3], "b": ["x", None, "z"], "c": [1.5, 2.5, None]})
    out = clean_dataset(df, {"impute_all": False, "fill_missing": False})[0]
    assert out["a"].to_list() == [1, None, 3] and out["b"][1] is None


def test_near_duplicates_match_their_definition():
    # b is free text: rows 3 / 4 differ only by two spellings of one name
    df = pl.DataFrame({"a": [1, 1, 2, 3, 3, None],
                       "b": ["Ali", "Ali", "Rana", "Ali Hasan", "ali  Hassan", "Omar"],
                       "c": [1.0, 2.0, 9.0, 5.0, 5.0, None]})
    out = clean_dataset(df, {"impute_all": False, "fill_missing": False})[0]
    assert out["flag_near_duplicate"].to_list() == [True, True, False, True, True, False]
    # equal values in different columns are not the same thing
    swapped = pl.DataFrame({"a": [1, 2], "b": [2, 1], "c": [7, 7], "d": [8, 8]})
    assert "flag_near_duplicate" not in clean_dataset(swapped)[0].columns

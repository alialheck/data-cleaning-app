"""Detection judged against data whose right answer is known.

Built from the second review (population by municipality x age x year):
1,467 of 1,584 rows were called near-duplicates and 90 were called outliers,
yet every one was a legitimate figure.
"""

from __future__ import annotations

import random

import polars as pl

from app.etl.clean import clean_dataset
from app.etl.normalize import normalize_column
from app.etl.shape import dataset_shape

TOWNS = ["Doha", "Al Rayyan", "Al Wakra", "Al Khor", "Umm Salal", "Al Shamal"]
AGES = ["0 - 4", "5 - 9", "10 - 14", "15 - 19", "20 - 24", "25 - 29", "30 - 34", "35+"]
SIZE = {"Doha": 90_000, "Al Rayyan": 60_000, "Al Wakra": 9_000,
        "Al Khor": 3_000, "Umm Salal": 1_500, "Al Shamal": 120}


def population(years=range(2014, 2021), carried=(), seed=1):
    """Year x age x town -> count: skewed, a few zeros, real growth each year.
    ``carried``: years whose figures are a copy of the year before."""
    rnd = random.Random(seed)
    rows, last = [], {}
    for y in years:
        for t in TOWNS:
            for a in AGES:
                if y in carried:
                    n = last[t, a]
                else:
                    n = 0 if (t == "Al Shamal" and a == "35+") else int(
                        SIZE[t] * rnd.uniform(0.5, 1.5) * (1.03 ** (y - 2014)))
                last[t, a] = n
                rows.append({"years": str(y), "age_groups": a, "municipality": t, "count": n})
    return pl.DataFrame(rows)


def flags(out, name):
    return out[name].to_list() if name in out.columns else [False] * out.height


# --------------------------------------------------------------------------- #
# tables of totals
# --------------------------------------------------------------------------- #
def test_a_grid_of_totals_is_recognised():
    out, report, *_ = clean_dataset(population())
    shape = report["dataset_shape"]
    assert shape["kind"] == "totals"
    assert sorted(shape["key"]) == ["age_groups", "municipality", "years"]
    assert shape["time"] == ["years"] and shape["measures"] == ["count"]


def test_neighbouring_cells_are_not_near_duplicates_and_big_towns_are_not_outliers():
    out, report, *_ = clean_dataset(population())
    assert report["near_duplicates_flagged"] == 0
    assert not any(flags(out, "flag_outlier_count"))          # Doha is big, not wrong
    assert not any(flags(out, "flag_repeats_earlier_period"))
    assert report["values_changed_total"] == 0 and out.height == 7 * 6 * 8


def test_years_copied_from_an_earlier_year_are_reported_not_removed():
    out, report, *_ = clean_dataset(population(carried={2016, 2017}))
    repeated = out.filter("flag_repeats_earlier_period")["years"].unique().sort().to_list()
    assert repeated == [2016, 2017]                       # never the original 2015
    whole = {(p["period"], p["same_as"]) for p in report["repeated_periods"] if p["repeated"] == p["rows"]}
    assert whole == {("2016", "2015"), ("2017", "2015")}
    assert out.height == 7 * 6 * 8 and report["near_duplicates_flagged"] == 0


def test_a_typo_in_one_cell_is_found_against_its_own_years():
    df = population().with_columns(
        pl.when((pl.col("years") == "2018") & (pl.col("municipality") == "Al Khor") & (pl.col("age_groups") == "5 - 9"))
        .then(pl.col("count") * 100).otherwise(pl.col("count")).alias("count"))
    out = clean_dataset(df)[0]
    hit = out.filter("flag_jump_count").select("years", "municipality", "age_groups").rows()
    assert hit == [(2018, "Al Khor", "5 - 9")]


def test_the_same_cell_given_twice_is_reported():
    df = population()
    extra = df.head(1).with_columns(pl.col("count") + 7)
    out, report, *_ = clean_dataset(pl.concat([df, extra]))
    assert report["dataset_shape"]["kind"] == "totals"
    assert report["near_duplicates_flagged"] == 2


def test_a_short_list_of_people_is_not_a_grid():
    rnd = random.Random(3)
    people = pl.DataFrame({
        "name": [f"Person {i}" for i in range(30)],
        "gender": [rnd.choice(["Male", "Female"]) for _ in range(30)],
        "city": [rnd.choice(TOWNS) for _ in range(30)],
        "age": [rnd.randint(18, 70) for _ in range(30)],
    })
    shape = dataset_shape(people, people.columns, {"gender": "categorical", "city": "categorical",
                                                   "name": "text", "age": "numeric"}, set())
    assert shape["kind"] == "records" and shape["key"] == []


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
def survey(extra):
    rnd = random.Random(5)
    rows = [{"full_name": f"Name{i} Family{i}", "age": rnd.randint(18, 80),
             "city": rnd.choice(TOWNS), "household": rnd.randint(1, 9)} for i in range(40)]
    return pl.DataFrame(rows + extra)


def test_different_people_with_the_same_answers_are_not_near_duplicates():
    same = {"age": 33, "city": "Doha", "household": 4}
    out, report, *_ = clean_dataset(survey([{"full_name": "Sara Khalil", **same},
                                            {"full_name": "Omar Haddad", **same}]))
    assert report["near_duplicates_flagged"] == 0


def test_the_same_person_typed_twice_is_a_near_duplicate():
    same = {"age": 33, "city": "Doha", "household": 4}
    out, report, *_ = clean_dataset(survey([{"full_name": "Mohammad Ali", **same},
                                            {"full_name": "Mohamad  Ali", **same}]))
    assert report["near_duplicates_flagged"] == 2


def test_a_recurring_record_in_another_year_is_not_a_duplicate():
    rows = [{"customer": f"C{i % 10}", "plan": "basic", "fee": 10 + i % 10, "year": 2020 + i // 10}
            for i in range(40)]
    out, report, *_ = clean_dataset(pl.DataFrame(rows))
    assert report["near_duplicates_flagged"] == 0


# --------------------------------------------------------------------------- #
# outliers
# --------------------------------------------------------------------------- #
def test_skewed_counts_keep_zeros_and_big_values_but_catch_absurd_ones():
    rnd = random.Random(7)
    counts = [int(10 ** rnd.uniform(1, 3)) for _ in range(300)] + [0] * 10 + [5_000_000_000]
    out = clean_dataset(pl.DataFrame({"visits": counts}))[0]
    flagged = out.filter("flag_outlier_visits")["visits"].to_list()
    assert flagged == [5_000_000_000]


def test_symmetric_measurements_still_use_the_plain_fence():
    rnd = random.Random(8)
    heights = [round(rnd.gauss(170, 8), 1) for _ in range(200)] + [1700.0]
    out = clean_dataset(pl.DataFrame({"height_cm": heights}))[0]
    assert out.filter("flag_outlier_height_cm")["height_cm"].to_list() == [1700.0]


# --------------------------------------------------------------------------- #
# gender
# --------------------------------------------------------------------------- #
def gender_run(column, values, ages):
    df = pl.DataFrame({column: values, "age": ages, "x": list(range(len(ages)))})
    return clean_dataset(df, {"classify_gender": True})[1]["age_gender_group"]


def test_gender_is_classified_from_the_recorded_value_only():
    info = gender_run("sex", ["F", "male", "أنثى", "ذكر", None, "other"], [30, 10, 5, 40, 20, 50])
    assert info["counts"] == {"Woman": 1, "Girl": 1, "Man": 1, "Boy": 1, "Unknown": 2}


def test_a_column_named_type_that_holds_no_genders_is_left_alone():
    assert gender_run("النوع", ["طعام", "دواء", "مأوى", "طعام"], [1, 2, 3, 4]) is None


def test_an_age_that_is_not_in_years_switches_it_off():
    assert gender_run("gender", ["F", "M", "F", "M"], [400, 900, 1200, 300]) is None


# --------------------------------------------------------------------------- #
# value merging
# --------------------------------------------------------------------------- #
def test_two_common_different_places_are_not_even_offered_for_review():
    res = normalize_column(["Al Rayyan"] * 200 + ["Al Dayyan"] * 190, column_name="municipality", apply="medium")
    assert res["mapping"] == {} and res["review"] == []


def test_a_rare_misspelling_of_a_common_value_is_still_caught():
    res = normalize_column(["Al Rayyan"] * 200 + ["Al Rayyann"] * 2, column_name="municipality", apply="medium")
    assert res["mapping"].get("Al Rayyann") == "Al Rayyan" or any(
        r["value"] in ("Al Rayyan", "Al Rayyann") for r in res["review"])


# --------------------------------------------------------------------------- #
# running twice
# --------------------------------------------------------------------------- #
def test_cleaning_a_cleaned_table_changes_nothing_more():
    first, report1, *_ = clean_dataset(population(carried={2016}))
    data = first.select([c for c in first.columns if not c.startswith("flag_") and c != "row_id"])
    second, report2, *_ = clean_dataset(data)
    assert report2["values_changed_total"] == 0 and report2["rows_dropped_total"] == 0
    assert report2["repeated_periods"] == report1["repeated_periods"]

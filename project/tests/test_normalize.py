"""Tests for the intelligent value-normalization component (app/etl/normalize.py)
and its wiring into clean_dataset.

Runs with plain ``python tests/test_normalize.py`` and is pytest-compatible.
Every ``check_*`` is executed by the ``__main__`` runner.
"""

from __future__ import annotations

import polars as pl

from app.etl.clean import clean_dataset
from app.etl.normalize import (
    MappingCache,
    ValueNormalizer,
    basic_normalize,
    infer_column_type,
    normalize_column,
)

AR_LEBANON = "لبنان"      # لبنان
AR_BEIRUT = "بيروت"       # بيروت
FLAG_LB = "\U0001F1F1\U0001F1E7"


# --------------------------------------------------------------------------- #
def test_basic_normalize():
    for raw in ("  LEBANON  ", "Lebanon!", "lebanon", "Lebanon.", "  Lebanon\t"):
        assert basic_normalize(raw) == "lebanon", raw
    assert basic_normalize(f"Lebanon {FLAG_LB}") == "lebanon"
    assert basic_normalize("Beirut‏") == "beirut"        # strip RTL mark
    assert basic_normalize("café") == "cafe"                  # accents
    assert basic_normalize("١٢٣") == "123"                    # Arabic-Indic digits
    assert basic_normalize("$") == "$" and basic_normalize("€") == "€"
    assert basic_normalize(AR_LEBANON) == AR_LEBANON          # Arabic kept


def test_exact_and_reference():
    r = normalize_column(
        ["Lebanon", "lebanon", "LEBANON", "Leb", "Leb.", "LB",
         f"Lebanon {FLAG_LB}", AR_LEBANON],
        column_name="country",
    )
    assert set(r["mapping"].values()) == {"Lebanon"}
    assert len(r["mapping"]) == 7 and r["report"]["unique_values_after"] == 1
    assert r["report"]["requires_review"] == 0
    assert r["report"]["high_confidence"] == 7
    methods = {a["method"] for a in r["audit"]}
    assert "reference" in methods and "exact_normalize" in methods


def test_safety_no_overmerge():
    # the headline safety rule
    r = normalize_column(
        ["Lebanon", "Lebanon River", "Lebanon County", "Lebanon Township", "lebanon"],
        column_name="country",
    )
    assert r["mapping"] == {"lebanon": "Lebanon"}
    assert r["report"]["unique_values_after"] == 4
    flagged = {x["value"] for x in r["review"]}
    assert {"Lebanon River", "Lebanon County", "Lebanon Township"} & flagged

    r2 = normalize_column(["Jordan", "Jordan River", "Jordan Smith", "jordan"],
                          column_name="country")
    assert r2["mapping"] == {"jordan": "Jordan"}
    assert "Jordan Smith" not in r2["mapping"] and "Jordan River" not in r2["mapping"]


def test_abbreviation_needs_evidence():
    # acronym without a reference or verifier -> review, NOT an auto-merge
    r = normalize_column(
        ["World Health Organization", "WHO", "world  health organization"],
        column_name="organization",
    )
    assert r["mapping"] == {"world  health organization": "World Health Organization"}
    assert any(x["value"] == "WHO" or "WHO" in x["candidates"] for x in r["review"])

    # abbreviation WITH reference confirmation -> HIGH
    r2 = normalize_column(["United States", "USA", "U.S.", "us", "united  states"],
                          column_name="country")
    assert set(r2["mapping"].values()) == {"United States"}
    assert r2["report"]["requires_review"] == 0


def test_typo_canonical_is_readable():
    # casing variants collapse; canonical must be the readable one, not ALL CAPS
    r = normalize_column(["Received", "Received", "Received", "RECEIVED",
                          "RECEIVED", "received"], column_name="status")
    assert set(r["mapping"].values()) == {"Received"}
    assert r["mapping"].get("RECEIVED") == "Received"
    assert r["mapping"].get("received") == "Received"

    # a conservative (generic) column keeps a real typo out of an auto-merge
    r2 = normalize_column(["Recieved", "Received"], column_name="freetext",
                          column_type="generic")
    assert "Recieved" not in r2["mapping"]
    assert any(x["value"] in ("Recieved", "Received") for x in r2["review"])


def test_person_name_conservative():
    r = normalize_column(["Ali", "ali", "Ali ", "Alii", "Aly", "Ali Hassan"],
                         column_name="full_name")
    # only case / whitespace variants collapse; nothing similar is auto-merged
    assert r["mapping"] == {"ali": "Ali", "Ali ": "Ali"}
    for look_alike in ("Alii", "Aly", "Ali Hassan"):
        assert look_alike not in r["mapping"], look_alike


def test_column_type_inference():
    assert infer_column_type("country_of_birth", [])[0] == "country"
    assert infer_column_type("Full Name", [])[0] == "person_name"
    assert infer_column_type("ccy", [])[0] == "currency"
    t, _ = infer_column_type("col_a", ["Lebanon", "Syria", "France", "Egypt", "Iraq"])
    assert t == "country"


def test_verifier_and_cache():
    calls = []

    def fake_verifier(col, ctype, members, ctx):
        calls.append(tuple(sorted(members)))
        # confirm the Beirut/Bayrut group, reject anything else
        low = {basic_normalize(m) for m in members}
        if low <= {"beirut", "bayrut", "beyrouth", AR_BEIRUT}:
            return {"same_entity": True, "canonical_value": "Beirut",
                    "confidence": 0.95, "reason": "transliterations of Beirut"}
        return {"same_entity": False, "canonical_value": None,
                "confidence": 0.4, "reason": "unsure"}

    values = ["Beirut", "beirut", "Bayrut", "Beyrouth", "Sidon", "Saida"]
    cache = MappingCache()
    r = normalize_column(values, column_name="city", column_type="city",
                         verifier=fake_verifier, cache=cache)
    assert r["mapping"].get("Bayrut") == "Beirut"
    assert r["mapping"].get("Beyrouth") == "Beirut"
    assert "semantic_verified" in {a["method"] for a in r["audit"]}

    # second run hits the cache - verifier not called again
    calls.clear()
    r2 = normalize_column(values, column_name="city", column_type="city",
                          verifier=fake_verifier, cache=cache)
    assert calls == [], "cache should have prevented a second verifier call"
    assert r2["mapping"].get("Bayrut") == "Beirut"


def test_normalizer_frame_and_pipeline():
    df = pl.DataFrame({
        "id": [f"R{i}" for i in range(10)],
        "country": ["Lebanon", "lebanon", "LB", "Leb.", AR_LEBANON,
                    "Egypt", "egypt", "EG", "Lebanon River", "Jordan"],
        "n": list(range(10)),
    })

    out, rep = ValueNormalizer().normalize_frame(df, columns=["country"])
    assert out["country"].to_list()[:5] == ["Lebanon"] * 5
    assert out["country"].to_list()[5:8] == ["Egypt"] * 3
    assert "Lebanon River" in out["country"].to_list()          # untouched
    assert rep["columns"]["country"]["values_normalized"] == 6

    # via clean_dataset
    c, report, _, changes = clean_dataset(
        df, {"value_normalization": {"columns": ["country"],
                                     "column_types": {"country": "country"}}}
    )
    vn = report["value_normalization"]["country"]
    assert vn["column_type"] == "country"
    assert set(vn["mappings"].values()) == {"Lebanon", "Egypt"}
    assert vn["requires_review"] >= 1                            # Lebanon River
    assert report["self_check"]["passed"]
    assert changes.filter(pl.col("step") == "value_normalization").height == len(vn["mappings"])
    assert c["country"].null_count() == 0


def test_apply_medium_and_propagate():
    names = ["Lebanon", "leb", "LEB", "Leb.", "LB", AR_LEBANON, "lebanon",
             "Lebanon River", "Lebanon County", "Egypt", "egypt", "Egyptt",
             "EG", "Jordan", "Jordan River"]

    # apply="high": deterministic groups only; the fuzzy typo stays put
    hi = normalize_column(names, column_name="country", column_type="country",
                          apply="high")
    assert "Egyptt" not in hi["mapping"]

    # apply="medium": also folds in the fuzzy match ("Egyptt" -> "Egypt") ...
    med = normalize_column(names, column_name="country", column_type="country",
                           apply="medium")
    assert med["mapping"].get("Egyptt") == "Egypt"
    # ... but the safety rule still holds - no specific place is swallowed
    for specific in ("Lebanon River", "Lebanon County", "Jordan River"):
        assert med["mapping"].get(specific, specific) == specific, specific
    assert set(med["mapping"].values()) <= {"Lebanon", "Egypt", "Jordan"}

    # cross-column propagation via clean_dataset
    df = pl.DataFrame({
        "country": ["Lebanon", "lebanon", "LB", "Egypt", "egypt"],
        "birth_country": ["leb", "LEB", AR_LEBANON, "EG", "Egypt"],
        "n": [1, 2, 3, 4, 5],
    })
    c, report, _, _ = clean_dataset(df, {"value_normalization": {
        "columns": ["country", "birth_country"],
        "column_types": {"country": "country", "birth_country": "country"},
        "apply": "medium", "propagate": True,
    }})
    assert c["birth_country"].to_list() == ["Lebanon", "Lebanon", "Lebanon",
                                            "Egypt", "Egypt"]
    assert c["country"].to_list() == ["Lebanon", "Lebanon", "Lebanon",
                                      "Egypt", "Egypt"]
    assert report["self_check"]["passed"]


def test_fuzz_real_world_shapes():
    # shapes taken from a real clinic spreadsheet: gender codes, nationality
    # short forms, Arabic + English place names in one column
    df = pl.DataFrame({
        "ID": [1000 + i for i in range(24)],
        "Gender ": (["Female", "F", "Male", "M"] * 6),
        "Nationality ": (["Lebanese", "Leb", "Syrian", "Syr", "Other", "Other"] * 4),
        "Area": ([AR_BEIRUT, "Beirut", "حمرا", "الحمرا", "Hamra", "hamra",
                  "Achrafieh", "Ashrafiyeh"] * 3),
    })
    c, rep, _, _ = clean_dataset(df, {"fuzz": True})
    vn = rep["value_normalization"]           # column names are snake_cased by now

    # gender: opposite values must NEVER merge (was a bug: everything -> Female)
    g = set(c["gender"].to_list())
    assert g == {"Male", "Female"}, g
    assert vn["gender"]["mappings"] == {"F": "Female", "M": "Male"}

    # nationality: short forms fold in, adjective kept (not "Lebanon")
    n = set(c["nationality"].to_list())
    assert n == {"Lebanese", "Syrian", "Other"}, n
    assert "Lebanon" not in vn["nationality"]["mappings"].values()

    # area: "al-" prefix + spelling variants collapse; the column must NOT be
    # misdetected as a person-name column (which would merge nothing)
    assert vn["area"]["column_type"] in ("city", "region")
    amap = vn["area"]["mappings"]
    assert "الحمرا" in amap or "حمرا" in amap          # al- prefix variant folds
    assert amap.get("Ashrafiyeh") == "Achrafieh" or amap.get("Achrafieh") == "Ashrafiyeh"
    # Arabic <-> English transliteration only works with `unidecode` installed
    from app.etl.normalize import _unidecode
    if _unidecode is not None:
        assert amap.get(AR_BEIRUT) == "Beirut" or amap.get("Beirut") == AR_BEIRUT
    assert rep["self_check"]["passed"]


def test_fuzz_one_switch():
    df = pl.DataFrame({
        "customer_id": [f"CUST-{1000 + i}" for i in range(60)],
        "country": [["Lebanon", "leb", "LEB", "Leb.", "LB", AR_LEBANON,
                     "lebanon", "Lebnon", "Egypt", "egypt", "EG",
                     "Lebanon River"][i % 12] for i in range(60)],
        "residence": [["LB", "leb", AR_LEBANON, "Egypt", "EG", "Jordan",
                       "JO"][i % 7] for i in range(60)],
        "notes": [f"free-form comment number {i} with plenty of extra words here"
                  for i in range(60)],
    })
    c, report, _, _ = clean_dataset(df, {"fuzz": True})

    # id and free text are never touched
    assert c["customer_id"].n_unique() == 60
    assert c["notes"].n_unique() == 60
    assert "customer_id" not in report["value_normalization"]
    assert "notes" not in report["value_normalization"]

    # every look-alike in a label column collapses to one canonical word,
    # applied across BOTH country columns (propagation)
    assert set(c["country"].unique().to_list()) == {"Lebanon", "Egypt",
                                                    "Lebanon River"}
    assert set(c["residence"].unique().to_list()) == {"Lebanon", "Egypt",
                                                      "Jordan"}
    # ... and the safety rule still holds
    assert "Lebanon River" in c["country"].to_list()
    assert report["value_normalization"]["country"]["mappings"].get(
        "Lebanon River", "Lebanon River") == "Lebanon River"
    assert report["self_check"]["passed"]


TOWNS = """Beirut Tripoli Saida Tyre Zahle Nahle Baalbek Jounieh Byblos Batroun Aley Nabatieh Hermel
Rachaya Marjayoun Hasbaya Jezzine Bcharre Zgharta Halba Amchit Antelias Baabda Broummana Chiyah
Choueifat Damour Dbayeh Dora Fanar Ghazir Ghazieh Hadath Haret Haris Hazmieh Jdeideh Kaslik Khalde
Mansourieh Rabieh Sarba Zalka Anjar Ansar Barelias Kabelias Chtaura Majdel Riyaq Saadnayel Bednayel
Taalabaya Taanayel Terbol Ablah Ferzol Deir Deirmimas Laboue Younine Aitaroun Ainata Maroun Yaroun
Debel Kafra Yater Qana Srifa Sarafand Jwaya Naqoura Alma Houla Mais Blida Khiam Arnoun Adloun
Kfarkela Kfarhata Kfartebnit Kfarzabad""".split()


def test_merging_never_chains_different_places_together():
    """Every town is similar to some other town; none of them is the same one."""
    for mode in ("high", "medium"):
        r = normalize_column(TOWNS, column_name="town", apply=mode)
        assert r["mapping"] == {}, (mode, r["mapping"])
        assert r["report"]["unique_values_after"] == len(TOWNS)


def test_real_variants_still_merge():
    extra = {"Bayrut": "Beirut", "بيروت": "Beirut", "beirut ": "Beirut", "Saïda": "Saida", "Baalbak": "Baalbek",
             "baalbeck": "Baalbek", "Zahlé": "Zahle", "Tripolli": "Tripoli", "نبطية": "النبطية", "النبطيه": "النبطية"}
    counts = {**{t: 20 for t in [*TOWNS, "النبطية"] if t != "Nabatieh"}, **{v: 1 for v in extra}}
    r = normalize_column(list(counts), counts, column_name="town", apply="medium")
    assert r["mapping"] == extra


def test_codes_and_numbered_labels_are_never_merged():
    for values in ([f"00{i:03d}" for i in range(60)], [f"Family {i}" for i in range(60)],
                   [f"Camp {c}{i}" for c in "AB" for i in range(30)]):
        r = normalize_column(values, column_name="label", apply="medium")
        assert r["mapping"] == {}


def test_two_common_spellings_are_left_for_review():
    r = normalize_column(["Marian", "Marrian"], {"Marian": 40, "Marrian": 35}, column_name="area", apply="medium")
    typo = normalize_column(["Egypte", "Egypt"], {"Egypt": 40, "Egypte": 1}, column_name="area", apply="medium")
    assert typo["mapping"] == {"Egypte": "Egypt"} and len(r["mapping"]) <= 1


def test_numbers_are_never_ignored():
    for column in ("zone", "grade", "city", "area"):
        for word in ("Zone", "Block", "Grade", "منطقة"):
            values = [f"{word} {i}" for i in range(1, 10)]
            for mode in ("high", "medium"):
                assert normalize_column(values, column_name=column, apply=mode)["mapping"] == {}

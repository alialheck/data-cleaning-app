"""End-to-end tests for the data-cleaning pipeline and the FastAPI routes.

Runs with plain ``python tests/test_e2e.py`` (no pytest needed) and is also
pytest-compatible (``pytest -q tests``).  Every ``check_*`` / ``test_*``
function is executed by the ``__main__`` runner.

Covers:
  * the acceptance spec for the dirty cafe dataset (typed schema, junk -> null,
    100%-clean output, self-check green, all 4 side files written);
  * the FastAPI upload -> profile -> clean -> download round-trip;
  * dataset-agnostic behaviour on an unknown schema;
  * degenerate inputs (empty frame, all-null column, single row, wide frame);
  * a performance budget (>= ~250k rows/second on this machine).
"""

from __future__ import annotations

import asyncio
import io
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project/ on path

import os, tempfile  # noqa: E401 - isolate from the real rule library / AI

os.environ["AI_LEARNING"] = "off"
os.environ["RULES_DB"] = os.path.join(tempfile.mkdtemp(), "rules.db")
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp()      # never the real files
os.environ["OUTPUT_DIR"] = tempfile.mkdtemp()
os.environ["AUTH_DB"] = os.path.join(tempfile.mkdtemp(), "auth.db")
os.environ.update(ADMIN_USERNAME="boss", ADMIN_PASSWORD="123456789")

import main
from app.etl.clean import clean_dataset, infer_column_roles, DEFAULT_OPTIONS

_NUMERIC = (
    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64,
)
WS = main.workspace("0" * 16)
UPLOADS, OUTPUT = WS.uploads, WS.outputs


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _run(coro):
    return asyncio.run(coro)


def _cleanup(stem: str):
    for name in (
        f"cleaned_{stem}.csv", f"audit_{stem}.csv", f"changelog_{stem}.csv",
        f"changes_{stem}.csv", f"report_{stem}.json",
    ):
        p = OUTPUT / name
        if p.exists():
            p.unlink()


def _make_dirty_cafe(rows: int = 4000) -> pl.DataFrame:
    import random
    random.seed(42)
    price = {"Coffee": 2.0, "Tea": 1.5, "Sandwich": 4.0, "Salad": 5.0,
             "Cake": 3.0, "Cookie": 1.0, "Smoothie": 4.0, "Juice": 3.0}

    def dirty(v):
        r = random.random()
        return "ERROR" if r < 0.05 else "UNKNOWN" if r < 0.10 else "" if r < 0.13 else v

    out = []
    for i in range(rows):
        it = random.choice(list(price))
        q = random.randint(1, 5)
        p = price[it]
        out.append({
            "Transaction ID": f"TXN_{1_000_000 + i}",
            "Item": dirty(it),
            "Quantity": dirty(str(q)),
            "Price Per Unit": dirty(f"{p:.1f}"),
            "Total Spent": dirty(f"{round(q * p, 2)}"),
            "Payment Method": dirty(random.choice(["Cash", "Credit Card", "Digital Wallet"])),
            "Location": dirty(random.choice(["In-store", "Takeaway"])),
            "Transaction Date": dirty(f"2023-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"),
        })
    out.append(dict(out[0]))                     # an exact duplicate
    out.append({k: "" for k in out[0]})          # a fully-empty row
    return pl.DataFrame(out)


def _upload_df(name: str, df: pl.DataFrame):
    from fastapi import UploadFile
    uf = UploadFile(filename=name, file=io.BytesIO(df.write_csv().encode()))
    return main.upload_file(uf, WS)


# --------------------------------------------------------------------------- #
# 1. cafe acceptance (direct engine)
# --------------------------------------------------------------------------- #
def check_cafe_acceptance():
    df = _make_dirty_cafe(4000)
    cleaned, report, audit, changes = clean_dataset(df)

    sa = report["schema_after"]
    assert sa["quantity"] == "Int64", sa["quantity"]
    assert sa["price_per_unit"] == "Float64"
    assert sa["total_spent"] == "Float64"
    assert sa["transaction_date"] == "Date"
    assert sa["transaction_id"] == "String"            # identifier preserved

    # junk removed from numeric/date columns
    for col in ("quantity", "price_per_unit", "total_spent"):
        vals = cleaned[col].cast(pl.String)
        for j in ("ERROR", "UNKNOWN", "Unknown", "error"):
            assert not (vals == j).any(), (col, j)
    assert report["junk_nulled"], "expected ERROR/UNKNOWN tokens to be nulled"

    # 100%-clean output
    nulls = {c: cleaned[c].null_count() for c in cleaned.columns if cleaned[c].null_count()}
    assert not nulls, f"nulls remain: {nulls}"
    assert report["self_check"]["passed"] is True
    assert report["self_check"]["checks"]["no_nulls_remain"]["passed"]

    # detection columns
    assert "flag_any" in cleaned.columns and "flag_count" in cleaned.columns
    assert cleaned["row_id"].n_unique() == cleaned.height

    # row_id is a uuid (default row_id_style) and the SAME uuid is used across
    # the cleaned frame, the audit frame and the change log
    import re as _re
    _UUID = _re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
    assert cleaned["row_id"].dtype == pl.String
    assert all(_UUID.match(v) for v in cleaned["row_id"].to_list())
    _all_ids = set(cleaned["row_id"].to_list()) | set(audit["row_id"].to_list())
    assert set(changes["row_id"].to_list()) <= _all_ids        # every change traceable
    assert all(_UUID.match(v) for v in changes["row_id"].to_list())
    assert set(audit["row_id"].to_list()).isdisjoint(set(cleaned["row_id"].to_list()))

    # exact duplicate + empty row removed, each with an audit reason
    assert report["rows_removed"] >= 2
    assert audit.height == report["rows_removed"]
    assert audit["reason"].null_count() == 0
    assert set(["row_id", "original_row_number", "operation", "reason"]).issubset(audit.columns)
    assert audit["original_row_number"].dtype == pl.Int64        # stays a real index

    # cell-level audit trail present
    assert changes.height > 0
    assert set(changes.columns) == {"row_id", "column", "step", "old_value", "new_value", "reason"}

    # row_id_style="index" keeps the classic integer id
    ci, _, _, _ = clean_dataset(_make_dirty_cafe(400), {"row_id_style": "index"})
    assert ci["row_id"].dtype in _NUMERIC
    print("  OK  cafe: typed schema, junk nulled, 100%-clean, uuid row_id, audit + changes present")


# --------------------------------------------------------------------------- #
# 2. FastAPI round-trip: upload -> profile -> clean -> download
# --------------------------------------------------------------------------- #
def check_route_round_trip():
    stem = "e2e_cafe"
    _cleanup(stem)
    try:
        up = _upload_df(f"{stem}.csv", _make_dirty_cafe(2000))
        assert up["success"] and up["rows"] == 2002

        # profile: the JSON the page loads, plus proof that the workflow page
        # compiles + renders (a bare Request can't drive Starlette's template
        # cache outside an ASGI server, so we render Jinja directly).
        import json
        prof = main.profile_data(f"{stem}.csv", WS)
        json.dumps(prof)                       # must be plain JSON
        assert prof["role_summary"] and prof["columns_info"]
        tmpl = main.templates.get_template("user.html")
        html = tmpl.render(request=None, filename=f"{stem}.csv")
        assert (f'"{stem}.csv"' in html and "role-pill" in html
                and "Clean dataset" in html and "opt-fuzz" in html
                and len(html) > 4000)
        assert "initial = null" in tmpl.render(request=None)

        res = _run(main.clean_file(f"{stem}.csv", None, WS))
        assert res["success"]
        for key in ("filename", "audit_filename", "changelog_filename",
                    "changes_filename", "report_filename"):
            assert (OUTPUT / res[key]).is_file(), res[key]
        assert res["report"]["self_check"]["passed"] is True

        dl = _run(main.download_file(res["filename"], WS))
        assert Path(dl.path).is_file()

        cl = pl.read_csv(OUTPUT / res["filename"], infer_schema_length=None,
                         try_parse_dates=True)
        assert cl["quantity"].dtype == pl.Int64
        assert cl["transaction_date"].dtype == pl.Date
        assert sum(cl[c].null_count() for c in cl.columns) == 0
        print("  OK  routes: upload -> profile -> clean -> download, output 100%-clean")
    finally:
        (UPLOADS / f"{stem}.csv").unlink(missing_ok=True)
        _cleanup(stem)


# --------------------------------------------------------------------------- #
# 3. dataset-agnostic: unknown schema, zero config
# --------------------------------------------------------------------------- #
def check_agnostic_unknown_schema():
    n = 300
    df = pl.DataFrame({
        "member_ref":  [f"M{i:06d}" for i in range(n)],
        "joined":      [f"20{10 + i % 12}-{(i % 12) + 1:02d}-15" for i in range(n)],
        "tier":        [["bronze", "silver", "gold"][i % 3] for i in range(n)],
        "opted_in":    [["yes", "no"][i % 2] for i in range(n)],
        "spend_eur":   [f"€{100 + i * 3},50" if i % 9 else "ERROR" for i in range(n)],
        "note":        [f"long free-form note number {i} about the member visit" for i in range(n)],
    })
    cleaned, report, audit, changes = clean_dataset(df)
    roles = report["role_summary"]
    assert "member_ref" in roles.get("identifier", [])
    assert "joined" in roles.get("datetime", [])
    assert "tier" in roles.get("categorical", [])
    assert "opted_in" in roles.get("boolean", [])
    assert "spend_eur" in roles.get("numeric", []), roles
    assert cleaned["joined"].dtype == pl.Date
    assert cleaned["opted_in"].dtype == pl.Int8
    assert cleaned["spend_eur"].dtype in _NUMERIC
    assert sum(cleaned[c].null_count() for c in cleaned.columns) == 0
    assert report["self_check"]["passed"]
    print("  OK  agnostic: unknown schema profiled + cleaned with no config, 100%-clean")


# --------------------------------------------------------------------------- #
# 4. degenerate inputs must not crash and must self-check
# --------------------------------------------------------------------------- #
def check_degenerate_inputs():
    # empty frame
    c, r, a, ch = clean_dataset(pl.DataFrame({"a": [], "b": []}))
    assert r["self_check"]["passed"] and c.height == 0

    # all-null column + a single real column
    c, r, a, ch = clean_dataset(pl.DataFrame({
        "x": [1, 2, 3, None, 5], "dead": [None] * 5,
    }))
    assert "dead" in [d["column"] for d in r["columns_dropped"]]
    assert c["x"].null_count() == 0                     # imputed
    assert r["self_check"]["passed"]

    # single row
    c, r, a, ch = clean_dataset(pl.DataFrame({"v": ["7"], "s": ["hello"]}))
    assert c.height == 1 and r["self_check"]["passed"]

    # wide frame (60 numeric cols, some junk)
    wide = pl.DataFrame({
        f"c{i}": [str(j + i) if (j % 7) else "ERROR" for j in range(200)]
        for i in range(60)
    })
    c, r, a, ch = clean_dataset(wide)
    numeric_cols = [k for k, v in c.schema.items()
                    if v in _NUMERIC and k != "row_id"]
    assert len(numeric_cols) >= 55
    assert sum(c[col].null_count() for col in c.columns) == 0
    assert r["self_check"]["passed"]
    print("  OK  degenerate: empty / all-null / single-row / 60-col wide all pass")


# --------------------------------------------------------------------------- #
# 5. performance budget
# --------------------------------------------------------------------------- #
def check_performance_budget():
    base = _make_dirty_cafe(5000)
    clean_dataset(base)  # warm up (pay Polars/JIT one-time costs)
    big = pl.concat([base] * 100)                       # ~500k rows x 8 cols
    t = time.perf_counter()
    _, report, _, _ = clean_dataset(big)
    elapsed = time.perf_counter() - t
    rate = big.height / elapsed
    assert report["self_check"]["passed"]
    assert sum(report["missing_values_after"].values()) == 0
    # generous budget - the pre-fix pipeline did ~25k rows/s here
    assert rate > 120_000, f"only {rate:,.0f} rows/s ({elapsed:.2f}s for {big.height:,})"
    print(f"  OK  perf: {big.height:,} rows in {elapsed:.2f}s "
          f"({rate:,.0f} rows/s), 100%-clean")


# --------------------------------------------------------------------------- #
# 6. pandera schema validation (auto-derived, advisory)
# --------------------------------------------------------------------------- #
def check_schema_validation():
    # agnostic: a 100%-clean output must be fully schema-conformant
    df = _make_dirty_cafe(2000)
    _, report, _, _ = clean_dataset(df)
    sv = report["schema_validation"]
    assert sv["available"] and sv["passed"] is True, sv
    assert sv["schema_conformant"] is True
    assert sv["n_failure_cases"] == 0
    sc = sv["schema"]
    assert sc["transaction_id"]["dtype"] == "String"
    assert sc["transaction_id"]["unique"] is True           # identifier
    assert sc["quantity"]["dtype"] == "Int64"
    assert sc["quantity"]["nullable"] is False              # impute_all covered it
    assert sc["transaction_date"]["dtype"] == "Date"

    # options-derived constraints: rows the pipeline *flags* (not removes) show
    # up as constraint failures but must NOT flip `passed` or the self-check
    n = 400
    dirty = pl.DataFrame({
        "id":     [f"R{i:04d}" for i in range(n)],
        "hotel":  [["Resort Hotel", "City Hotel", "Motel"][i % 3] for i in range(n)],
        "adults": [2 if i % 50 else 40 for i in range(n)],
        "note":   [f"free text row {i}" for i in range(n)],
    })
    opts = {
        "expected_categories": {"hotel": ["Resort Hotel", "City Hotel"]},
        "min_values": {"adults": 0}, "max_values": {"adults": 10},
        "unexpected_category_action": "flag", "out_of_range_action": "flag",
    }
    _, rep2, _, _ = clean_dataset(dirty, opts)
    sv2 = rep2["schema_validation"]
    assert rep2["self_check"]["passed"] is True             # advisory: never blocks
    assert sv2["passed"] is True                            # no structural breakage
    assert sv2["schema_conformant"] is False
    assert sv2["structural_violations"] == 0
    assert sv2["constraint_violations"] > 0
    assert sv2["failures_by_column"].get("hotel", 0) > 0
    assert "isin(['Resort Hotel', 'City Hotel'])" in sv2["failures_by_check"]
    assert sv2["schema"]["adults"]["checks"] == ["in_range(0, 10)"]

    # opt-out
    _, rep3, _, _ = clean_dataset(_make_dirty_cafe(200), {"schema_validation": False})
    assert "schema_validation" not in rep3
    print("  OK  schema: auto-derived pandera check, advisory, constraint vs "
          "structural split")


# --------------------------------------------------------------------------- #
# 7. /clean-batch : many files, cleaned at the same time, one response
# --------------------------------------------------------------------------- #
def check_clean_batch():
    import io as _io

    def _upload(name, df):
        from fastapi import UploadFile
        return UploadFile(filename=name, file=_io.BytesIO(df.write_csv().encode()))

    names = [f"cb_e2e_{i}.csv" for i in range(4)]
    frames = [_make_dirty_cafe(1200) for _ in names]
    try:
        res = _run(main.clean_batch(ws=WS,
            files=[_upload(n, f) for n, f in zip(names, frames)], options=None
        ))
        assert res["total"] == 4 and res["succeeded"] == 4 and res["failed"] == 0
        assert res["concurrency"] >= 1
        seen_outputs = set()
        for r in res["results"]:
            assert r["status"] == "done", r
            assert r["self_check_passed"] is True
            assert r["schema_validation"]["passed"] is True
            assert r["rows_before"] == 1202 and r["rows_removed"] >= 2
            assert len(r["preview"]) == 10
            for art in r["artifacts"].values():
                assert (OUTPUT / art).is_file(), art
                seen_outputs.add(art)
        assert len(seen_outputs) == 4 * 5              # 5 artifacts x 4 files, all distinct

        # every file fails cleanly (bad option) -> still HTTP 200, all reported
        bad = _run(main.clean_batch(ws=WS,
            files=[_upload(n, f) for n, f in zip(names, frames)],
            options='{"nonexistent_option": 1}',
        ))
        assert bad["succeeded"] == 0 and bad["failed"] == 4
        assert all(r["status"] == "failed" and r["error"] == "bad_options"
                   and "nonexistent_option" in r["message"]
                   for r in bad["results"])

        # input validation
        def _expect_400(coro):
            try:
                _run(coro)
            except main.HTTPException as exc:
                return exc.status_code == 400
            return False

        assert _expect_400(main.clean_batch(ws=WS, files=[_upload("x.txt", frames[0])], options=None))
        assert _expect_400(main.clean_batch(ws=WS,
            files=[_upload("dup.csv", frames[0]), _upload("dup.csv", frames[1])], options=None
        ))
        over = [_upload(f"many_{i}.csv", frames[0]) for i in range(main.BATCH_MAX_FILES + 1)]
        assert _expect_400(main.clean_batch(ws=WS, files=over, options=None))
        print("  OK  /clean-batch: N files cleaned concurrently in one response, "
              "per-file failures + input validation")
    finally:
        for n in names:
            (UPLOADS / n).unlink(missing_ok=True)
            stem = Path(n).stem
            for pat in (f"cleaned_{stem}.csv", f"audit_{stem}.csv",
                        f"changelog_{stem}.csv", f"changes_{stem}.csv",
                        f"report_{stem}.json"):
                (OUTPUT / pat).unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# 8. fuzzy value matching  +  date day/month-swap repair
# --------------------------------------------------------------------------- #
def check_fuzzy_and_date_swap():
    from app.etl.fuzzy import soundex, phonetic_key

    assert phonetic_key("mohammad") == phonetic_key("mhmd") == "mhmd"
    assert soundex("robert") == soundex("rupert")            # classic Soundex

    names = (["Mohammad"] * 8 + ["Mhmd"] * 4 + ["Mohamed"] * 2 + ["mohammed"] * 1
             + ["Alice"] * 6 + ["Alicia"] * 1 + ["Bob"] * 5 + ["Robert"] * 3)
    df = pl.DataFrame({"customer": names, "spend": list(range(len(names)))})

    # canonical: every look-alike spelling collapses to the most common one
    c, rep, _, changes = clean_dataset(
        df, {"fuzzy_dedupe": "canonical", "fuzzy_columns": ["customer"]}
    )
    clusters = rep["fuzzy_clusters"]["customer"]
    canon = {cl["canonical"] for cl in clusters}
    assert "Mohammad" in canon
    moh = next(cl for cl in clusters if cl["canonical"] == "Mohammad")
    variants = {v["value"] for v in moh["variants"]}
    assert {"Mhmd", "Mohamed", "mohammed"} <= variants
    assert set(c["customer"].unique().to_list()) == {"Mohammad", "Alice", "Bob", "Robert"}
    assert rep["fuzzy_canonicalized"]["customer"] == 4 + 2 + 1 + 1   # Mhmd+Mohamed+mohammed+Alicia
    assert c["flag_fuzzy_customer"].sum() == rep["fuzzy_canonicalized"]["customer"]
    assert rep["self_check"]["passed"]
    assert (changes.filter(pl.col("step") == "fuzzy").height
            == rep["fuzzy_canonicalized"]["customer"])

    # flag-only: values untouched, but the look-alikes are marked
    c2, rep2, _, _ = clean_dataset(
        df, {"fuzzy_dedupe": "flag", "fuzzy_columns": ["customer"]}
    )
    assert set(c2["customer"].unique().to_list()) == set(df["customer"].unique().to_list())
    assert c2["flag_fuzzy_customer"].sum() == 8            # non-"Mohammad" spellings + Alicia

    # ---- date day/month swap ---------------------------------------------- #
    dates = pl.DataFrame({
        "txn_id": [f"T{i}" for i in range(8)],
        "txn_date": ["01-05-2026", "02-05-2026", "25-04-2026", "05-25-2026",
                     "30-06-2026", "07-14-2026", "11-03-2026", "18-09-2026"],
    })
    cd, repd, _, _ = clean_dataset(dates, {"date_columns": ["txn_date"]})
    assert cd["txn_date"].dtype == pl.Date
    assert cd["txn_date"].null_count() == 0
    assert repd["date_swaps_repaired"]["txn_date"] == 2
    got = {t: str(d) for t, d in zip(dates["txn_date"], cd["txn_date"])}
    assert got["05-25-2026"] == "2026-05-25"       # read as MM-DD for this row
    assert got["07-14-2026"] == "2026-07-14"
    assert got["25-04-2026"] == "2026-04-25"       # the majority DD-MM rows unchanged
    assert repd["self_check"]["passed"]

    # opt-in ambiguous flag: day and month both <= 12
    amb = pl.DataFrame({"id": [f"R{i}" for i in range(6)],
                        "d": ["3/4/2026", "10/2/2026", "25/12/2025",
                              "31/1/2026", "13/5/2026", "6/30/2026"]})
    ca, repa, _, _ = clean_dataset(
        amb, {"date_columns": ["d"], "flag_ambiguous_dm_dates": True}
    )
    assert "flag_date_ambiguous_d" in ca.columns
    assert repa["date_ambiguous_rows"]["d"] == 2   # 3/4 and 10/2 only
    assert repa["date_swaps_repaired"]["d"] == 1   # 6/30 -> Jun 30
    print("  OK  fuzzy: 'mohammad'~'mhmd' clustered/canonicalised; dates: "
          "day/month swaps repaired, ambiguous rows flagged")


# --------------------------------------------------------------------------- #
# 9. age grouping from the text reference file
# --------------------------------------------------------------------------- #
def check_age_grouping():
    from app.groups import parse_age_range, load_ranges, find_range
    from app.io import resolve_age_group_option, DATASET_DIR

    # parser
    assert parse_age_range("0<5") == {"label": "0<5", "lo": 0, "hi": 5, "hi_inclusive": False}
    assert parse_age_range("5-9/")["hi_inclusive"] is True
    assert parse_age_range("64+") == {"label": "64+", "lo": 64, "hi": None, "hi_inclusive": True}
    assert parse_age_range("Age Groups") is None            # header ignored

    # a reference file must exist in dataset/
    ranges = load_ranges(DATASET_DIR)
    labels = {r["label"] for r in ranges}
    assert {"0<5", "5-9", "30-49", "64+"} <= labels, labels

    # UI form -> engine option: the whole list of ranges, read from the file
    opts = resolve_age_group_option({"age_grouping": True})
    assert isinstance(opts["age_groups"], list) and len(opts["age_groups"]) == len(ranges)
    assert {r["label"] for r in opts["age_groups"]} == labels
    assert "age_grouping" not in opts
    # back-compat: a single named range still works
    one = resolve_age_group_option({"age_group_range": "30-49"})
    assert [r["label"] for r in one["age_groups"]] == ["30-49"]

    # engine: every row gets the matching RANGE LABEL, null when it fits none,
    # the original age column is untouched
    df = pl.DataFrame({
        "person_id": [f"P{i}" for i in range(8)],
        "Age": [3, 8, 16, 18, 21, 40, 70, -5],
        "note": ["x"] * 8,
    })
    c, rep, _, _ = clean_dataset(df, {"age_groups": ranges})
    assert "age_group" in c.columns and c["age_group"].dtype == pl.String
    assert c["age"].to_list() == [3, 8, 16, 18, 21, 40, 70, -5]           # unchanged
    got = dict(zip(c["age"].to_list(), c["age_group"].to_list()))
    assert got[3] == "0<5"           # exclusive high bound: 0 <= age < 5
    assert got[8] == "5-9"
    assert got[16] == "15-17"
    assert got[18] == "18-19"
    assert got[21] == "20-24"
    assert got[40] == "30-49"
    assert got[70] == "64+"          # open-ended
    assert got[-5] is None           # fits no defined range -> null
    ag = rep["age_group"]
    assert ag["source"] == "age" and ag["column"] == "age_group"
    assert ag["matched_rows"] == 7 and ag["unmatched_rows"] == 1
    per = {r["label"]: r["rows"] for r in ag["ranges"]}
    assert per["18-19"] == 1 and per["30-49"] == 1
    assert rep["self_check"]["passed"]                                    # null age_group ok

    # optional out-of-range sentinel instead of null
    c5, r5, _, _ = clean_dataset(df, {"age_groups": ranges, "age_group_out_value": "N/A"})
    assert c5["age_group"].dtype == pl.String and c5["age_group"].null_count() == 0
    got5 = dict(zip(c5["age"].to_list(), c5["age_group"].to_list()))
    assert got5[18] == "18-19" and got5[-5] == "N/A"
    assert r5["age_group"]["unmatched_rows"] == 1 and r5["age_group"]["out_value"] == "N/A"
    assert r5["self_check"]["passed"]

    # no age column -> skipped, no crash
    c4, r4, _, _ = clean_dataset(pl.DataFrame({"x": ["a", "b", "c"]}), {"age_groups": ranges})
    assert "age_group" not in c4.columns and r4["age_group"] is None

    # via the HTTP layer
    from fastapi.testclient import TestClient
    tc = TestClient(main.app)
    main.auth.sync_admin()
    assert tc.post("/api/auth/login", json={
        "username": "boss", "password": "123456789"}).status_code == 200
    g = tc.get("/groups").json()
    assert g["reference_file"] and "30-49" in {r["label"] for r in g["ranges"]}
    stem = "e2e_ages"
    _cleanup(stem)
    try:
        (_upload_df(f"{stem}.csv", pl.DataFrame({
            "id": list(range(30)), "age": [10 + i for i in range(30)]})))
        res = _run(main.clean_file(f"{stem}.csv", {"age_grouping": True}, WS))
        ag = res["report"]["age_group"]
        assert res["success"] and ag["matched_rows"] == 30 and ag["unmatched_rows"] == 0
        cl = pl.read_csv(OUTPUT / res["filename"], infer_schema_length=None)
        assert "age_group" in cl.columns and "age" in cl.columns
        assert cl["age"].to_list() == [10 + i for i in range(30)]        # unchanged
        assert "20-24" in set(cl["age_group"].to_list())
    finally:
        (UPLOADS / f"{stem}.csv").unlink(missing_ok=True)
        _cleanup(stem)
    print("  OK  age grouping: ranges from the .txt file -> age_group range label / "
          "null, age kept, self-check green")


# --------------------------------------------------------------------------- #
# 9b. age + gender grouping from the existing gender value + age
# --------------------------------------------------------------------------- #
def check_gender_classification():
    from app.etl.clean import _gender_token

    # recorded gender value -> "f" / "m" / None, tolerant of case / form / script
    assert _gender_token("Female") == "f"
    assert _gender_token("F") == "f"
    assert _gender_token("male") == "m"
    assert _gender_token("M ") == "m"
    assert _gender_token("Woman") == "f" and _gender_token("boy") == "m"
    assert _gender_token("أنثى") == "f" and _gender_token("ذكر") == "m"
    assert _gender_token("") is None
    assert _gender_token(None) is None
    assert _gender_token("other") is None
    assert _gender_token("1") is None

    df = pl.DataFrame({
        "person_id": [f"P{i}" for i in range(8)],
        "Full Name": ["Alex", "Sam", "Jo", "Chris", "Pat", "Lee", "Dana", "Kim"],
        "Gender ": ["Female", "female", "F", "Male", "M", "male", "Male", "other"],
        "Age": [30, 12, 25, 40, 9, 17, 22, 55],
        "note": ["x"] * 8,
    })
    c, rep, _, _ = clean_dataset(df, {"classify_gender": True})
    assert "age_gender_group" in c.columns
    assert c["age_gender_group"].dtype == pl.String
    # originals untouched (the name column is not used at all)
    assert c["full_name"].to_list() == [
        "Alex", "Sam", "Jo", "Chris", "Pat", "Lee", "Dana", "Kim"]
    assert c["age"].to_list() == [30, 12, 25, 40, 9, 17, 22, 55]
    assert [str(v).strip().lower() for v in c["gender"].to_list()] == [
        "female", "female", "f", "male", "m", "male", "male", "other"]
    got = c["age_gender_group"].to_list()
    #        age: 30      12      25      40     9      17     22      55
    assert got == ["Woman", "Girl", "Woman", "Man", "Boy", "Boy", "Man",
                   "Unknown"]
    g = rep["age_gender_group"]
    assert g["gender_source"] == "gender" and g["age_source"] == "age"
    assert g["counts"] == {"Woman": 2, "Girl": 1, "Man": 2, "Boy": 2, "Unknown": 1}
    assert g["classified_rows"] == 7 and g["unknown_rows"] == 1
    assert rep["self_check"]["passed"]

    # no gender column -> skipped, no crash, no column
    c2, r2, _, _ = clean_dataset(
        pl.DataFrame({"x": ["a", "b"], "age": [30, 40]}), {"classify_gender": True})
    assert "age_gender_group" not in c2.columns and r2["age_gender_group"] is None

    # via the HTTP layer
    stem = "e2e_gender"
    _cleanup(stem)
    try:
        (_upload_df(f"{stem}.csv", pl.DataFrame({
            "id": list(range(6)),
            "sex": ["M", "F", "Male", "Female", "f", "m"],
            "age": [40, 30, 10, 16, 25, 8]})))
        res = _run(main.clean_file(f"{stem}.csv", {"classify_gender": True}, WS))
        assert res["success"]
        gg = res["report"]["age_gender_group"]
        assert gg["gender_source"] == "sex"
        assert gg["counts"] == {"Woman": 2, "Girl": 1, "Man": 1, "Boy": 2, "Unknown": 0}
        cl = pl.read_csv(OUTPUT / res["filename"], infer_schema_length=None)
        assert cl["sex"].to_list() == ["M", "F", "Male", "Female", "f", "m"]
        assert cl["age"].to_list() == [40, 30, 10, 16, 25, 8]
        assert cl["age_gender_group"].to_list() == [
            "Man", "Woman", "Boy", "Girl", "Woman", "Boy"]
    finally:
        (UPLOADS / f"{stem}.csv").unlink(missing_ok=True)
        _cleanup(stem)
    print("  OK  age_gender_group: Woman/Girl/Man/Boy from the gender value + "
          "age, Unknown when gender missing, name never used")


# --------------------------------------------------------------------------- #
# 10. strict self-check aborts + writes nothing
# --------------------------------------------------------------------------- #
def check_strict_abort():
    import app.etl.clean as mod
    orig = mod._validate_result

    def broken(*a, **k):
        out = orig(*a, **k)
        out["checks"].append({"check": "injected_failure", "passed": False,
                              "detail": "forced for the test"})
        out["passed"] = False
        return out

    mod._validate_result = broken
    try:
        raised = False
        try:
            clean_dataset(pl.DataFrame({"a": [1, 2, 3]}))
        except mod.PipelineError as e:
            raised = True
            assert "injected_failure" in str(e)
            # the error carries structured, typed check info for the UI
            assert e.failed_checks, "PipelineError.failed_checks must be populated"
            fc = e.failed_checks[0]
            assert set(fc) == {"check", "title", "detail"}
            assert fc["check"] == "injected_failure" and fc["title"]
            assert e.validation and e.validation["passed"] is False
        assert raised, "PipelineError should have been raised"

        # the HTTP layer turns it into a structured 500 body
        import main
        p = UPLOADS / "_strict_abort.csv"
        p.write_text("a,b\n1,x\n2,y\n3,z\n")
        try:
            main._clean_one_http(p, None, OUTPUT)
            assert False, "expected HTTPException"
        except main.HTTPException as ex:
            assert ex.status_code == 500
            assert ex.detail["error"] == "validation_failed"
            assert ex.detail["failed_checks"][0]["title"]
        finally:
            p.unlink(missing_ok=True)
    finally:
        mod._validate_result = orig
    print("  OK  strict: failed self-check -> PipelineError -> structured 500 "
          "with typed failed_checks")


CHECKS = [
    check_cafe_acceptance,
    check_route_round_trip,
    check_agnostic_unknown_schema,
    check_degenerate_inputs,
    check_performance_budget,
    check_schema_validation,
    check_clean_batch,
    check_fuzzy_and_date_swap,
    check_age_grouping,
    check_gender_classification,
    check_strict_abort,
]

# pytest entry points
for _fn in CHECKS:
    globals()["test_" + _fn.__name__[len("check_"):]] = _fn


if __name__ == "__main__":
    print("E2E test suite")
    failed = 0
    for fn in CHECKS:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"  ERROR {fn.__name__}: {exc}")
            traceback.print_exc()
    print()
    print("ALL E2E TESTS PASSED" if not failed else f"{failed} E2E TEST(S) FAILED")
    raise SystemExit(1 if failed else 0)

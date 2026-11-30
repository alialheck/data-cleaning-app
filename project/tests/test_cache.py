"""Caching (L1 memory, L2 Redis) and the Parquet copies of uploads (L4)."""

from __future__ import annotations

import threading
import time

import fakeredis
import polars as pl
import pytest
from conftest import PROJECT

from app import datasets
from app.cache import MISS, Cache, LocalCache, cache
from app.etl import rule_store as store
from app.reader import read_dataset


@pytest.fixture
def redis_cache(monkeypatch):
    monkeypatch.setenv("REDIS_CACHE_URL", "redis://fake")
    c = Cache()
    c.use_redis(fakeredis.FakeRedis())
    return c


# --------------------------------------------------------------------------- #
# the layers
# --------------------------------------------------------------------------- #
def test_memory_layer_is_bounded_and_expires():
    lc = LocalCache(max_items=3, max_bytes=1000)
    for i in range(5):
        lc.set(f"k{i}", i, ttl=60, size=10)
    assert lc.size()[0] == 3 and lc.get("k0") is MISS and lc.get("k4") == 4
    lc.set("big", "x", ttl=60, size=900)                     # > 1/4 of the budget: not kept
    assert lc.get("big") is MISS
    for i in range(3):
        lc.set(f"b{i}", i, ttl=60, size=240)
    assert lc.size()[1] <= 1000
    lc.set("short", 1, ttl=0.05, size=1)
    time.sleep(0.1)
    assert lc.get("short") is MISS


def test_one_account_never_reads_another_accounts_entry(redis_cache):
    redis_cache.set("profile", "a" * 16, ["same file"], {"secret": 1}, 60)
    assert redis_cache.get("profile", "b" * 16, ["same file"]) is MISS
    assert redis_cache.get("profile", "a" * 16, ["same file"]) == {"secret": 1}


def test_shared_layer_survives_a_restart_and_refuses_forged_entries(redis_cache):
    redis_cache.set("profile", "a" * 16, ["f"], {"rows": 3}, 60)
    redis_cache.local.clear()                                # a new process
    assert redis_cache.get("profile", "a" * 16, ["f"]) == {"rows": 3}
    assert redis_cache.counts["profile"]["l2_hit"] == 1
    key = redis_cache.key("profile", "a" * 16, ["f"])
    redis_cache.redis().set(key, b"\x00" * 32 + b"x\x9cforged")   # written without the secret
    redis_cache.local.clear()
    assert redis_cache.get("profile", "a" * 16, ["f"]) is MISS
    assert redis_cache.counts["profile"]["rejected"] == 1


def test_a_stampede_computes_once(redis_cache):
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.2)
        return {"n": len(calls)}
    results = []
    threads = [threading.Thread(target=lambda: results.append(
        redis_cache.get_or_compute("profile", "a" * 16, ["hot"], slow, 60))) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(calls) == 1 and results == [{"n": 1}] * 20


def test_redis_down_is_not_an_error(monkeypatch):
    monkeypatch.setenv("REDIS_CACHE_URL", "redis://127.0.0.1:1/0")     # nothing listens
    c = Cache()
    assert c.get_or_compute("profile", "a" * 16, ["x"], lambda: 7, 60) == 7
    assert c.redis() is None                                 # skipped for a while
    assert c.get("profile", "a" * 16, ["x"]) == 7            # memory layer still works


def test_the_rule_list_is_cached_by_library_version():
    owner = "r" * 16
    assert store.cached_active_rules(owner) == []
    store.register("correction", "col:c", "c", {"map": {"x": "y"}}, source="user",
                   confidence=.9, evidence={}, auto_approve=True, owner=owner)
    assert len(store.cached_active_rules(owner)) == 1        # new stamp: no stale list
    rid = store.cached_active_rules(owner)[0]["id"]
    store.set_enabled(rid, False, owners=(owner,))
    assert store.cached_active_rules(owner) == []
    store.register("correction", "col:d", "d", {"map": {"x": "y"}}, source="user",
                   confidence=.9, evidence={}, auto_approve=True)              # shared library
    assert len(store.cached_active_rules(owner)) == 1


# --------------------------------------------------------------------------- #
# Parquet copies
# --------------------------------------------------------------------------- #
DATA = ("id,name,phone,city,amount\n" + "".join(
    f"{i:05d},اسم {i},03{i:06d},{'بيروت' if i % 2 else 'Tyre'},{i * 1.5}\n" for i in range(300))
    + "00300,,,,\n")


def workbook():
    """DATA as an Excel file (text cells, so leading zeros stay)."""
    import io

    out = io.BytesIO()
    pl.read_csv(DATA.encode(), infer_schema=False).write_excel(out)
    return out.getvalue()


def test_the_parquet_copy_is_exactly_the_parsed_file(boss):
    assert boss.upload("p.xlsx", workbook()).status_code == 200
    path = boss.ws.uploads / "p.xlsx"
    df, warnings, info = datasets.load(path)
    assert info["parquet_hit"] and df.equals(read_dataset(path)[0])
    assert df["phone"][0] == "03000000" and df["id"][0] == "00000"   # leading zeros kept


def test_a_csv_is_read_directly_without_a_copy(boss):
    boss.upload("plain.csv", DATA)
    assert boss.get("/api/profile/plain.csv").status_code == 200
    assert not list((datasets.parquet_root() / boss.ws.folder).glob("*.parquet"))
    _, _, info = datasets.load(boss.ws.uploads / "plain.csv")
    assert info["fingerprint"] and info["dataset_id"] and not info["parquet_hit"]


def test_profile_and_clean_read_the_upload_once(boss, monkeypatch):
    reads = []
    real = datasets.read_dataset
    monkeypatch.setattr(datasets, "read_dataset", lambda p: reads.append(p) or real(p))
    boss.upload("once.xlsx", workbook())
    assert boss.get("/api/profile/once.xlsx").status_code == 200
    assert boss.post("/clean/once.xlsx", json={}).status_code == 200
    assert len(reads) == 1                                   # the upload check only


def test_the_same_file_twice_is_stored_once_and_deleted_last(boss):
    boss.upload("a.xlsx", workbook())
    boss.upload("b.xlsx", workbook())
    copies = list((datasets.parquet_root() / boss.ws.folder).glob("*.parquet"))
    assert len(copies) == 1
    boss.delete("/api/files/a.xlsx")
    assert copies[0].exists()                                # b.csv still uses it
    boss.delete("/api/files/b.xlsx")
    assert not copies[0].exists()


def test_parquet_copies_are_bounded(boss, monkeypatch):
    monkeypatch.setenv("PARQUET_MAX_MB", "0")
    boss.upload("tiny.xlsx", workbook())
    assert not list((datasets.parquet_root() / boss.ws.folder).glob("*.parquet"))
    assert boss.get("/api/profile/tiny.xlsx").status_code == 200    # still works, just parses


# --------------------------------------------------------------------------- #
# reusing a whole clean
# --------------------------------------------------------------------------- #
def test_a_repeated_clean_is_reused_until_something_it_depends_on_changes(boss, person):
    boss.upload("r.csv", DATA)
    first = boss.post("/clean/r.csv", json={}).json()
    assert "cache" not in first["report"]
    again = boss.post("/clean/r.csv", json={}).json()
    assert again["report"]["cache"] == {"hit": True}
    assert again["preview"] == first["preview"] and again["filename"] == first["filename"]
    assert boss.post("/clean/r.csv", json={"fill_missing": False}).json()["report"].get("cache") is None
    (boss.ws.outputs / first["filename"]).unlink()           # an output went missing
    assert "cache" not in boss.post("/clean/r.csv", json={}).json()["report"]
    boss.post("/api/corrections", json={"column": "city", "corrections": {"Tyre": "Sour"}})
    after = boss.post("/clean/r.csv", json={}).json()         # the library changed
    assert "cache" not in after["report"] and after["learning"]["rules_applied"] == 1
    sara = person("sara")                                    # same file, another account
    sara.upload("r.csv", DATA)
    assert "cache" not in sara.post("/clean/r.csv", json={}).json()["report"]


def test_cache_stats_are_visible_to_the_administrator(boss):
    boss.upload("s.csv", DATA)
    boss.get("/api/profile/s.csv")
    boss.get("/api/profile/s.csv")
    health = boss.get("/api/admin/health").json()
    assert health["cache"]["namespaces"]["profile"]["l1_hit"] >= 1
    assert health["database"]["backend"] in ("sqlite", "postgresql")


def test_the_engine_version_follows_the_code():
    from app.cache import engine_version

    assert len(engine_version()) == 16 and (PROJECT / "app" / "etl" / "clean.py").exists()
    assert cache.key("clean", "a", [1, engine_version()]) != cache.key("clean", "a", [1, "other"])

"""One file through the whole pipeline - shared by the HTTP layer and the workers:

    cache? -> read (Parquet copy) -> detect ruleset -> clean (polars, cached
    rule list) -> validate (pandera) -> write -> cache the result

A clean is reused only when nothing it depends on changed: the file (its
SHA-256), the options, the rule library (its stamp), the engine's own code -
and its output files are still exactly the ones it wrote.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import polars as pl

from app import datasets
from app.cache import MISS, cache, engine_version
from app.config import DATASET_DIR, OUTPUT_DIR
from app.etl import learning, rule_store
from app.etl.clean import PipelineError, clean_dataset
from app.etl.options import check_request_options
from app.etl.rulesets import detect_ruleset, merge_options
from app.groups import find_range, load_ranges, reference_file
from app.reader import read_dataset
from app.storage import Workspace, file_lock, staging

logger = logging.getLogger("data_cleaning_app")
PREVIEW_ROWS = 100
_CHANGELOG = {"step": pl.String, "rule": pl.String, "action": pl.String, "column": pl.String,
              "rows_affected": pl.Int64, "values_affected": pl.Int64, "note": pl.String}


class OutputWriteError(RuntimeError):
    """The data was cleaned, but a result file could not be written."""


# --------------------------------------------------------------------------- #
# options
# --------------------------------------------------------------------------- #
def age_reference(ws: Workspace | None) -> Path | None:
    """The account's own age-range file, else the one that comes with the app."""
    return (reference_file(ws.settings) if ws else None) or reference_file(DATASET_DIR)


def _resolve_age_groups(options: dict, ws: Workspace | None) -> dict:
    """Turn ``age_grouping: true`` / ``age_group_range: "18-19"`` into the engine's
    resolved ranges."""
    if not (options.get("age_grouping") or options.get("age_group_range")):
        options.pop("age_grouping", None)
        options.pop("age_group_range", None)
        return options
    source = age_reference(ws)
    one = options.pop("age_group_range", None)
    options.pop("age_grouping", None)
    if one:
        found = find_range(source, one) if source else None
        if found is None:
            raise ValueError(f"Unknown age range {one!r}. Choose one from the reference file.")
        options["age_groups"] = [found]
    else:
        options["age_groups"] = load_ranges(source) if source else []
        if not options["age_groups"]:
            raise ValueError("Age grouping is on but no reference file with age ranges was "
                             "found. Upload one via POST /groups/reference.")
    return options


def _split_learning(options: dict | None) -> tuple[dict, bool, str]:
    """(engine options, use learned rules?, AI mode) from a request's options."""
    options = dict(options or {})
    use_rules = options.pop("learned_rules", True)
    mode = options.pop("ai_learning", learning.default_mode())
    if not isinstance(use_rules, bool):
        raise ValueError("learned_rules must be true or false.")
    if mode not in learning.MODES:
        raise ValueError(f"ai_learning must be one of {list(learning.MODES)}.")
    return check_request_options(options), use_rules, mode


# --------------------------------------------------------------------------- #
# cleaning with the rule library (which must never block a clean)
# --------------------------------------------------------------------------- #
def _quietly(action: str, call, *args, default=None, **kwargs):
    try:
        return call(*args, **kwargs)
    except Exception:  # noqa: BLE001 - bookkeeping must not fail a clean
        logger.exception("rule library: could not %s", action)
        return default


def _clean_with_rules(df: pl.DataFrame, options: dict, use_rules: bool, owner: str):
    """clean_dataset with the rule library.  If the pipeline's self-check fails
    only when learned rules are on, clean without them and count it against
    those rules - a learned rule can never make a file uncleanable."""
    rules = (_quietly("load rules", rule_store.cached_active_rules, owner, default=[])
             if use_rules else [])
    opts = {**options, "learned_rules": rules, "detect_unknown_issues": True}
    try:
        result = clean_dataset(df, opts)
    except PipelineError as exc:
        if not rules:
            raise
        result = clean_dataset(df, {**opts, "learned_rules": []})
        _, probe, _, _ = clean_dataset(df, {**opts, "strict_validation": False})
        hit = sorted({a["rule_id"] for a in probe["learned_rules"]["applied"]})
        _quietly("record a failure", rule_store.record_failure, hit, str(exc)[:500])
        result[1]["learned_rules"]["rolled_back"] = hit
    broken = [f["rule_id"] for f in result[1]["learned_rules"]["failures"] if not f.get("skipped")]
    if broken:
        _quietly("record a failure", rule_store.record_failure, broken, "raised while applying")
    return result


_WHY = {
    "number_affix": "removed the unit {unit!r} so the column holds numbers",
    "number_words": "spelled-out numbers written as digits",
    "date_months": "month names the date reader did not know, written in English",
    "category": "one spelling per category (the one the column already uses)",
    "correction": "your own correction for this column",
    "number_format": "numbers written in a format the engine could not read, as plain "
                     "numbers (same digits)",
}


def learning_summary(report, mode, queued, outcomes=()):
    """What the rule library did for this file, in words (report["learning"])."""
    applied = report["learned_rules"]["applied"]
    issues = report["unknown_issues"]
    learned = [o for o in outcomes if o.get("status") in ("active", "approved")]
    return {
        "mode": mode,
        "rules_applied": len(applied),
        "cells_changed_by_rules": sum(a["cells"] for a in applied),
        "applied": [{"rule_id": a["rule_id"], "version": a["version"], "kind": a["kind"],
                     "column": a["column"], "cells": a["cells"],
                     "why": _WHY.get(a["kind"], a["kind"]).format(unit=a.get("unit_removed"))}
                    for a in applied],
        "skipped": [f for f in report["learned_rules"]["failures"] if f.get("skipped")],
        "rolled_back": report["learned_rules"].get("rolled_back", []),
        "unknown_issues": len(issues),
        "issues": [{"kind": i["kind"], "column": i["column"], "values": len(i["values"])}
                   for i in issues],
        "queued_for_ai": queued,
        "learned_now": [{"rule_id": o.get("rule_id"), "status": o["status"],
                         "stage": o.get("stage")} for o in learned],
        "unresolved": len(issues) - len(learned),
        "note": ("Problems the rules could not solve were sent for learning; new rules "
                 "wait on the Rules page." if queued and mode == "background" else
                 "Problems seen before were not sent again." if issues and not queued
                 else ""),
    }


CLEAN_TTL = 24 * 3600


def _signature(folder: Path, names: dict) -> dict | None:
    """Size and modification time of each output file (None if one is missing)."""
    out = {}
    for name in names.values():
        try:
            st = (folder / name).stat()
        except OSError:
            return None
        out[name] = [st.st_size, st.st_mtime_ns]
    return out


def _write(df: pl.DataFrame, path: Path) -> None:
    df.write_csv(path) if path.suffix == ".csv" else df.write_excel(path)


def clean_file_to_outputs(file_location, options=None, ws: Workspace | None = None) -> dict:
    """Clean one file and write every artifact to the account's output folder.

    Returns the payload ``/clean`` responds with (without ``"success"``).  Raises
    ``PipelineError`` (self-check failed, nothing written), ``ValueError`` (bad
    options), ``OutputWriteError``, or whatever reading the file raised.
    """
    path, owner = Path(file_location), ws.folder if ws else rule_store.SHARED
    output_dir = ws.outputs if ws else OUTPUT_DIR
    options, use_rules, mode = _split_learning(options)
    options = _resolve_age_groups(options, ws)
    started = time.perf_counter()
    known = _quietly("look up the dataset", datasets.lookup, path) if ws else None
    stamp = _quietly("read the rule stamp", rule_store.stamp, owner) if use_rules else 0
    key = ([known["fingerprint"], options, use_rules, mode, stamp, engine_version(), path.name]
           if known and stamp is not None else None)
    if key is not None:
        hit = cache.get("clean", owner, key)
        if hit is not MISS and _signature(output_dir, hit["names"]) == hit["files"]:
            payload = hit["payload"]
            report = {**payload["report"], "cache": {"hit": True}}
            _quietly("record the run", rule_store.record_run, path.name,
                     report["learned_rules"]["applied"], report["learning"]["unknown_issues"], 0,
                     owner=owner, rows_before=report["rows_before"], rows_after=report["rows_after"],
                     values_changed=report["values_changed_total"], dataset_id=known["id"],
                     seconds=round(time.perf_counter() - started, 3), cached=True)
            return {**payload, "report": report,
                    "learning": {**payload["learning"], "queued_for_ai": 0}}
    if ws:
        df, warnings, info = datasets.load(path)
    else:
        (df, warnings), info = read_dataset(path), {}
    ruleset, preset = detect_ruleset(df)
    options = merge_options(preset, options)

    cleaned, report, audit, changes = _clean_with_rules(df, options, use_rules, owner)
    unknown = len(report["unknown_issues"])
    new_issues = 0 if mode == "off" else _quietly(
        "queue issues", rule_store.submit_issues, report["unknown_issues"], owner, default=0)
    outcomes = []
    if new_issues and mode == "inline":
        outcomes = learning.process_open_issues(limit=10, owner=owner)
        if use_rules and any(o["status"] == "active" for o in outcomes):
            cleaned, report, audit, changes = _clean_with_rules(df, options, use_rules, owner)
    report["learning"] = learning_summary(report, mode, new_issues, outcomes)
    applied = report["learned_rules"]["applied"]
    report["ruleset"] = ruleset
    report["read_warnings"] = warnings

    stem, log = path.stem, report.get("change_log") or []
    names = {
        # a legacy .xls result is written as a real .xlsx
        "filename": f"cleaned_{stem}{'.csv' if path.suffix.lower() == '.csv' else '.xlsx'}",
        "audit_filename": f"audit_{stem}.csv", "changelog_filename": f"changelog_{stem}.csv",
        "changes_filename": f"changes_{stem}.csv", "report_filename": f"report_{stem}.json",
    }
    try:
        # two runs of one file at a time would leave a mix of both results
        with file_lock(path), staging(output_dir) as temp:
            _write(cleaned, temp / names["filename"])
            audit.write_csv(temp / names["audit_filename"])
            (pl.DataFrame(log, schema_overrides=_CHANGELOG) if log else
             pl.DataFrame(schema=_CHANGELOG)).write_csv(temp / names["changelog_filename"])
            changes.write_csv(temp / names["changes_filename"])
            (temp / names["report_filename"]).write_text(
                json.dumps(report, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - re-raised as a typed error
        raise OutputWriteError(str(exc)) from exc
    _quietly("record the run", rule_store.record_run, path.name, applied, unknown, new_issues,
             owner=owner, rows_before=report["rows_before"], rows_after=report["rows_after"],
             values_changed=report["values_changed_total"], dataset_id=info.get("dataset_id"),
             seconds=round(time.perf_counter() - started, 3))
    result = {
        **names, "report": report, "validation": report.get("validation"),
        "schema_validation": report.get("schema_validation"), "learning": report["learning"],
        "warnings": warnings, "preview": cleaned.head(10).to_dicts(),
    }
    if key is not None and not outcomes:
        files = _signature(output_dir, names)
        if files:
            cache.set("clean", owner, key, {"payload": result, "names": names, "files": files},
                      CLEAN_TTL)
    return result


def summarize_result(source_name: str, result: dict) -> dict:
    """A small, JSON-safe digest of one result; the full report is on disk."""
    report = result.get("report") or {}
    schema = result.get("schema_validation") or {}
    return {
        "source": source_name,
        "ruleset": report.get("ruleset"),
        "artifacts": {key: result[key] for key in (
            "filename", "audit_filename", "changelog_filename", "changes_filename",
            "report_filename")},
        **{key: report.get(key) for key in (
            "rows_before", "rows_after", "rows_removed", "missing_values_fixed",
            "flagged_rows", "learning")},
        "warnings": result.get("warnings") or [],
        "self_check_passed": (report.get("self_check") or {}).get("passed"),
        "schema_validation": {key: schema.get(key) for key in (
            "passed", "schema_conformant", "n_failure_cases", "structural_violations",
            "constraint_violations")} if schema else None,
    }

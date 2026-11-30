"""Learned cleaning rules: detection, the rule language, execution, sandbox.

A learned rule is DATA, never code.  The AI (or a user correction) only fills in
the parameters of one of the kinds below; this module compiles them to
vectorized Polars expressions.  Nothing a model writes is ever executed.

    kind            spec                              what it does
    --------------  --------------------------------  --------------------------
    number_affix    {"affix": "kg", "side": "suffix"} "12 kg"         -> "12"
    number_words    {"map": {"twenty": "20"}}         spelled numbers -> digits
    date_months     {"map": {"آذار": "March"}}        "5 آذار 2024"   -> "05 March 2024"
    category        {"map": {"ذكر": "Male"}}          one spelling per category
    correction      {"map": {"Beruit": "Beirut"}}     a user's own fix, per column
    number_format   {"ops": [...]} | {"code": "..."}  numbers the engine cannot
                    | {"map": {...}}                  read -> plain numbers

Every kind has a precondition that is re-checked on each dataset, so a rule
learned from one file cannot fire on a column it does not fit.  The one
exception to "never code" is a number_format ``code`` rule: it is written by the
AI, approved by the administrator, and runs only in the sandbox container
(``app.sandbox``) - never in this process.  See ``app.etl.operations``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import polars as pl

from app.etl.values import _CODE_NAME_RE, _ID_NAME_RE

KINDS = ("correction", "number_affix", "number_words", "date_months", "category",
         "number_format")
NUMBER_SHARE = 0.6           # a column is "numbers" when this share already reads as one
MAX_FORMAT_VALUES = 200      # distinct unreadable numbers per issue
MONTHS = ("January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December")
MAX_MAP = 2000
MAX_TEXT = 80
MAX_DISTINCT = 5000          # distinct values examined per column
MAX_ISSUE_VALUES = 30        # distinct values sent to the AI per issue
MIN_ROWS = 5

_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_AFFIX_CHARS = r"[^\d\-+,/:()<>~=\s]"
_AFFIX_BODY = r"[^\d\-+,/:()<>~=]{0,14}"
_SUFFIX_RE = rf"^(-?{_NUM})\s?({_AFFIX_CHARS}{_AFFIX_BODY})$"
_PREFIX_RE = rf"^({_AFFIX_CHARS}{_AFFIX_BODY}?)\s?({_NUM})$"
_NUMBER_RE = r"^-?\d+(\.\d+)?$"
# "5 آذار 2024" / "05-آذار-2024":  day, month word, 4-digit year
_DMY_RE = r"^(\d{1,2})[\s/\-.,]+([^\d/\-.,]+?)[\s/\-.,]+(\d{4})$"
_MONTH_EN = r"(?i)^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?$"
_FREETEXT_NAME = re.compile(
    r"(^|_)(note|notes|comment|comments|description|desc|remark|remarks|"
    r"message|body|summary|address)($|_)|ملاحظ|وصف|تعليق", re.I)
# people's names / contact details are never sent to the AI or learned from
_PERSONAL_NAME = re.compile(
    r"(^|_)(first|last|full|middle|father|mother|family)_?name($|_)|"
    r"phone|mobile|email|passport|national_id|هاتف|بريد|هوية|جواز|رقم", re.I)
# these change the magnitude, so dropping them would change the value
MULTIPLIERS = frozenset({
    "k", "m", "mn", "b", "bn", "t", "thousand", "million", "billion", "hundred",
    "dozen", "ألف", "الف", "آلاف", "مليون", "ملايين", "مليار", "مئة", "مية",
    "percent", "بالمئة", "بالمائة", "st", "nd", "rd", "th",
})


class RuleError(ValueError):
    """A rule is malformed or would violate data integrity."""


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def _clean_text(value, what):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise RuleError(f"{what} must be 1-{MAX_TEXT} characters of text")
    if any(ord(ch) < 32 for ch in value):
        raise RuleError(f"{what} contains control characters")
    return value


def validate_spec(kind, spec):
    """Strict whitelist check; returns a normalized copy or raises RuleError."""
    if kind not in KINDS or not isinstance(spec, dict):
        raise RuleError(f"unknown rule kind {kind!r}")

    if kind == "number_format":
        from app.etl.operations import validate_format_spec

        try:
            return validate_format_spec(spec)
        except ValueError as exc:
            raise RuleError(str(exc)) from None

    if kind == "number_affix":
        if set(spec) != {"affix", "side"} or spec["side"] not in ("prefix", "suffix"):
            raise RuleError("number_affix needs exactly 'affix' and 'side'")
        affix = _clean_text(spec["affix"], "affix")
        if not re.fullmatch(_AFFIX_CHARS + _AFFIX_BODY, affix):
            raise RuleError(f"affix {affix!r} contains digits or operators")
        if affix.casefold() in MULTIPLIERS:
            raise RuleError(f"{affix!r} changes a number's size; not removable")
        return {"affix": affix, "side": spec["side"]}

    if set(spec) != {"map"} or not isinstance(spec["map"], dict):
        raise RuleError(f"{kind} needs exactly a 'map'")
    if not 1 <= len(spec["map"]) <= MAX_MAP:
        raise RuleError(f"map must have 1-{MAX_MAP} entries")
    out = {}
    for src, dst in spec["map"].items():
        src, dst = _clean_text(src, "source value"), _clean_text(dst, "target value")
        if kind in ("number_words", "date_months"):
            src = src.lower()
        if kind == "number_words" and not re.fullmatch(_NUMBER_RE, dst):
            raise RuleError(f"{dst!r} is not a plain number")
        if kind == "date_months" and dst not in MONTHS:
            raise RuleError(f"{dst!r} is not an English month name")
        if src == dst:
            continue
        out[src] = dst
    if not out:
        raise RuleError("map changes nothing")
    chained = set(out) & set(out.values())
    if chained:
        raise RuleError(f"targets are also sources (chain/cycle): {sorted(chained)}")
    return {"map": out}


# --------------------------------------------------------------------------- #
# column scope
# --------------------------------------------------------------------------- #
def column_scope(column):
    """Where a value-level rule is allowed to apply: a recognised semantic type
    (gender / country / city ...), else this exact column name."""
    from app.etl.normalize import basic_normalize, infer_column_type

    ctype, _ = infer_column_type(column, [])
    if ctype in ("gender", "country", "nationality", "currency", "language"):
        return f"type:{ctype}"
    return f"col:{basic_normalize(column)}"


def correction_scope(column):
    from app.etl.normalize import basic_normalize

    return f"col:{basic_normalize(column)}"


def _personal(column):
    from app.etl.normalize import infer_column_type

    return bool(_PERSONAL_NAME.search(column)
                or infer_column_type(column, [])[0] == "person_name")


def _plain_number(expr, strip_chars):
    if strip_chars:
        expr = expr.str.replace_all("[" + re.escape(strip_chars) + "]", "")
    return expr.cast(pl.Float64, strict=False).is_not_null()


def _has_arabic(text):
    return bool(re.search(r"[؀-ۿ]", text))


def _has_latin(text):
    return bool(re.search(r"[A-Za-z]", text))


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #
def _share(series, expr):
    """Fraction of a non-null series for which a boolean expression holds."""
    if series.len() == 0:
        return 0.0
    return float(series.to_frame("v").select(expr.fill_null(False).mean()).item() or 0)


def unreadable_numbers(series, strip_chars, junk_upper=()):
    """``(share readable, distinct values the engine cannot read)`` for a text
    column, judged exactly as the engine will (``_strip_numeric``)."""
    from app.etl.values import _strip_numeric

    data = series.drop_nulls()
    if junk_upper:
        data = data.filter(~data.str.strip_chars().str.to_uppercase().is_in(list(junk_upper)))
    if data.len() == 0:
        return 0.0, []
    distinct = data.unique()
    readable = _strip_numeric(distinct, strip_chars).cast(pl.Float64, strict=False).is_not_null()
    good = set(distinct.filter(readable).to_list())
    share = float(data.is_in(list(good)).mean()) if good else 0.0
    bad = distinct.filter(~readable & distinct.str.contains(r"\d|[٠-٩۰-۹]"))
    return share, sorted(bad.to_list())[:MAX_DISTINCT]


def _rewrite(series, rule, junk_upper, strip_chars):
    """New Series for one column, or None when the rule does not fit it."""
    kind, spec = rule["kind"], rule["spec"]
    non_null = series.drop_nulls()
    v = pl.col("v")

    if kind == "number_format":
        from app.etl.operations import convert

        if non_null.len() < MIN_ROWS:
            return None
        share, bad = unreadable_numbers(series, strip_chars, junk_upper)
        if share < NUMBER_SHARE or not bad:
            return None
        mapping = convert(bad, spec)          # code: in the sandbox only
        if not mapping:
            return None
        return series.replace(mapping)

    if kind == "number_affix":
        affix = spec["affix"]
        if not (non_null.head(200).str.contains(affix, literal=True).any()):
            return None
        data = non_null.filter(
            ~non_null.str.strip_chars().str.to_uppercase().is_in(junk_upper)
        ) if junk_upper else non_null
        if data.len() < MIN_ROWS:
            return None
        regex, num, txt = ((_SUFFIX_RE, 1, 2) if spec["side"] == "suffix"
                           else (_PREFIX_RE, 2, 1))
        hit = v.str.extract(regex, txt).str.strip_chars() == spec["affix"]
        # all values must match, so a few rows rule a misfit out cheaply: cost
        # stays flat as the library grows
        if _share(data.head(20), hit) < 1.0:
            return None
        # EVERY value must carry this one affix: a mix ("5 kg", "500 g") or a
        # bare number has an ambiguous meaning and is left alone.
        if _share(data, hit) < 1.0:
            return None
        if bool(data.str.extract(regex, num).str.contains(r"^-?0\d").any()):
            return None                              # zero-padded code
        new = pl.when(hit.fill_null(False)).then(
            v.str.extract(regex, num).str.replace_all(",", "")).otherwise(v)

    elif kind == "number_words":
        low = v.str.to_lowercase()
        hit = low.is_in(list(spec["map"]))
        if _share(non_null, hit | _plain_number(v, strip_chars)) < 0.6:
            return None
        if _share(non_null, _plain_number(v, strip_chars)) < 0.5:
            return None
        new = pl.when(hit).then(low.replace(spec["map"])).otherwise(v)

    elif kind == "date_months":
        token = v.str.extract(_DMY_RE, 2).str.strip_chars().str.to_lowercase()
        hit = token.is_in(list(spec["map"]))
        if _share(non_null, v.str.contains(r"\d{4}|\d[/\-.]\d")) < 0.6:
            return None
        new = pl.when(hit.fill_null(False)).then(pl.concat_str([
            v.str.extract(_DMY_RE, 1).str.zfill(2), pl.lit(" "),
            token.replace(spec["map"]), pl.lit(" "), v.str.extract(_DMY_RE, 3),
        ])).otherwise(v)

    else:                                            # category / correction
        mapping = spec["map"]
        present = set(non_null.unique().to_list())
        if kind == "category":
            # only unify with a spelling this column already uses - never
            # translate a column that is consistently in one language
            mapping = {s: d for s, d in mapping.items() if d in present}
        if not mapping or not (present & set(mapping)):
            return None
        new = v.replace(mapping)

    out = series.alias("v").to_frame().select(new.alias("v")).to_series()
    return out.alias(series.name)


def apply_rules(df, rules, *, protected=(), junk_upper=(), strip_chars="",
                only_columns=None):
    """Apply approved rules to the String columns of ``df``.

    Returns ``(df, applied, failures)``.  Integrity is enforced per rule: same
    height, and never a value turned into null.  A rule that breaks either is
    skipped and reported - it cannot damage the data.
    """
    applied, failures = [], []
    protected = set(protected)
    order = {k: i for i, k in enumerate(KINDS)}
    rules = sorted(rules, key=lambda r: (order.get(r["kind"], 99), r["scope"]))
    locked = {}                     # column -> cells already fixed by a correction
    for column in (only_columns or df.columns):
        if (column not in df.columns or df[column].dtype != pl.String
                or column in protected):
            continue
        id_like = bool(_ID_NAME_RE.search(column) or _CODE_NAME_RE.search(column)
                       or _personal(column))
        for rule in rules:
            kind = rule["kind"]
            if kind in ("correction", "number_format"):
                if rule["scope"] != correction_scope(column) or (
                        kind == "number_format" and id_like):
                    continue
            elif id_like or (kind == "category"
                             and rule["scope"] != column_scope(column)):
                continue
            series = df[column]
            try:
                new = _rewrite(series, rule, list(junk_upper), strip_chars)
                if new is None:
                    continue
                if new.len() != series.len() or new.null_count() != series.null_count():
                    raise RuleError("rule would lose values")
                if column in locked:
                    new = pl.select(
                        pl.when(locked[column]).then(series).otherwise(new)
                    ).to_series().alias(column)
                changed = (new != series).fill_null(False)
                n = int(changed.sum())
                if not n:
                    continue
            except Exception as exc:  # noqa: BLE001 - a bad rule must not stop a run
                from app.sandbox import SandboxUnavailable

                failures.append({"rule_id": rule.get("id"), "column": column,
                                 "error": f"{type(exc).__name__}: {exc}",
                                 # not the rule's fault: it is not held against it
                                 "skipped": isinstance(exc, SandboxUnavailable)})
                continue
            if kind == "correction":
                locked[column] = changed
            df = df.with_columns(new.alias(column))
            applied.append({
                "rule_id": rule.get("id"), "version": rule.get("version"),
                "kind": kind, "column": column, "cells": n,
                "confidence": rule.get("confidence"),
                "unit_removed": rule["spec"].get("affix"),
            })
    return df, applied, failures


# --------------------------------------------------------------------------- #
# detection of what the deterministic engine could not handle
# --------------------------------------------------------------------------- #
def _issue(kind, scope, column, pairs, **context):
    return {"kind": kind, "scope": scope, "column": column,
            "values": [{"value": v, "rows": int(n)} for v, n in pairs],
            "context": context}


def detect_issues(df, roles, *, protected=(), junk_upper=(), strip_chars=""):
    """Residual problems worth learning from, on text-normalized String columns.

    Works on distinct values, so cost does not grow with duplicated rows.
    """
    from app.etl.normalize import basic_normalize

    issues, protected = [], set(protected)
    for column, role in roles.items():
        if (role in ("identifier", "ignore", "constant", "empty", "boolean",
                     "month_name")
                or column in protected or column not in df.columns
                or df[column].dtype != pl.String
                or _ID_NAME_RE.search(column) or _CODE_NAME_RE.search(column)
                or _FREETEXT_NAME.search(column)
                or _personal(column)):
            continue
        counts = (
            df.select(pl.col(column).alias("v")).drop_nulls()
            .group_by("v").len()
            .sort(["len", "v"], descending=[True, False]).head(MAX_DISTINCT)
        )
        if junk_upper:
            counts = counts.filter(
                ~pl.col("v").str.strip_chars().str.to_uppercase()
                .is_in(list(junk_upper)))
        rows = int(counts["len"].sum())
        if rows < MIN_ROWS:
            continue
        v = pl.col("v")
        counts = counts.with_columns(
            _plain_number(v, strip_chars).alias("plain"),
            v.str.extract(_SUFFIX_RE, 2).str.strip_chars().alias("suffix"),
            v.str.extract(_PREFIX_RE, 1).str.strip_chars().alias("prefix"),
            v.str.extract(_DMY_RE, 2).str.strip_chars().str.to_lowercase().alias("month"),
        )

        def total(expr):
            return int(counts.filter(expr)["len"].sum())

        # dates with a month word the engine cannot read
        month_hit = v.str.contains(_DMY_RE)
        odd_month = pl.col("month").is_not_null() & ~pl.col("month").str.contains(_MONTH_EN)
        if total(odd_month) and total(month_hit | v.str.contains(r"\d{4}")) >= 0.6 * rows:
            pairs = (counts.filter(odd_month).group_by("month")
                     .agg(pl.col("len").sum()).sort("len", descending=True))
            if pairs.height <= 24:
                issues.append(_issue("date_months", "any", column, pairs.rows()))
                continue

        # numbers carrying a unit
        affixed = ~pl.col("plain") & (
            pl.col("suffix").is_not_null() | pl.col("prefix").is_not_null())
        if total(affixed) and total(affixed | pl.col("plain")) >= 0.9 * rows:
            found = (
                counts.filter(affixed)
                .with_columns(
                    pl.coalesce("suffix", "prefix").alias("affix"),
                    pl.when(pl.col("suffix").is_not_null()).then(pl.lit("suffix"))
                    .otherwise(pl.lit("prefix")).alias("side"))
                .group_by("affix", "side")
                .agg(pl.col("len").sum(), pl.col("v").first().alias("example"))
                .sort("len", descending=True)
            )
            if found.height <= 12:
                uniform = found.height == 1 and total(affixed) == rows
                for r in found.iter_rows(named=True):
                    if re.search(_MONTH_EN, r["affix"]):
                        continue
                    issues.append(_issue(
                        "number_affix", f"{r['side']}:{r['affix']}", column,
                        [(r["affix"], r["len"])], side=r["side"],
                        # the shape is all the model needs, not somebody's value
                        example=re.sub(r"\d+(?:[.,]\d+)*", "12", r["example"]).lstrip("-"),
                        uniform=uniform))
                continue

        # numbers written in a way the engine cannot read: they would become blanks
        share, bad = unreadable_numbers(df[column], strip_chars, junk_upper)
        if share >= NUMBER_SHARE and 0 < len(bad) <= MAX_FORMAT_VALUES:
            seen = dict(counts.select("v", "len").iter_rows())
            readable = [x for x, _ in counts.select("v", "len").rows()
                        if x not in set(bad)][:8]
            issues.append(_issue(
                "number_format", correction_scope(column), column,
                [(x, seen.get(x, 0)) for x in bad],
                readable_examples=readable, readable_share=round(share, 3),
                column_name=basic_normalize(column)))

        # words standing where numbers should be
        if total(pl.col("plain")) >= 0.5 * rows:
            words = counts.filter(
                ~pl.col("plain") & v.str.contains(r"\p{L}")
                & ~v.str.contains(r"\d") & (v.str.len_chars() <= MAX_TEXT))
            if 0 < words.height <= 200:
                pairs = [(x.lower(), n) for x, n in
                         words.select("v", "len").rows()]
                issues.append(_issue("number_words", "any", column, pairs))
            continue

        # one category column written in two scripts
        if role == "categorical" and 2 <= counts.height <= 60:
            pairs = counts.select("v", "len").rows()
            ar = [(x, n) for x, n in pairs if _has_arabic(x) and not _has_latin(x)]
            la = [(x, n) for x, n in pairs if _has_latin(x) and not _has_arabic(x)]
            if ar and la:
                major, minor = ((la, ar) if sum(n for _, n in la)
                                >= sum(n for _, n in ar) else (ar, la))
                if all(len(x) <= MAX_TEXT for x, _ in pairs):
                    issues.append(_issue(
                        "category", column_scope(column), column, minor,
                        options=[x for x, _ in major][:40],
                        column_name=basic_normalize(column)))
    return issues


def sample_frame(kind, column, spec, options=()):
    """Synthetic rows that exercise a spec (no user data needed)."""
    if kind == "number_affix":
        fmt = "{n} {a}" if spec["side"] == "suffix" else "{a} {n}"
        values = [fmt.format(n=n, a=spec["affix"]) for n in
                  ("1", "25", "3.5", "1,200", "40", "77")]
    elif kind == "number_words":
        values = list(spec["map"]) + [str(i) for i in range(2 * len(spec["map"]) + 10)]
    elif kind == "date_months":
        values = [f"{i % 27 + 1} {m} 2024" for i, m in enumerate(spec["map"])]
        values += [f"{i + 1} March 2023" for i in range(8)]
    else:
        values = (list(spec["map"]) + list(spec["map"].values())) * 3
    return pl.DataFrame({column: values,
                         "control": [f"control text {i}" for i in range(len(values))]})


# --------------------------------------------------------------------------- #
# sandbox: a candidate is proven in a separate process before registration
# --------------------------------------------------------------------------- #
def run_rule_tests(kind, scope, column, spec):
    """Integrity tests for one candidate.  Returns [{"test","passed","detail"}]."""
    results = []

    def check(name, passed, detail=""):
        results.append({"test": name, "passed": bool(passed), "detail": str(detail)})

    if kind == "number_format":            # tested by app.etl.synthesis instead
        check("spec_whitelist", False, "number_format rules have their own tests")
        return results
    try:
        spec = validate_spec(kind, spec)
        check("spec_whitelist", True)
    except RuleError as exc:
        check("spec_whitelist", False, exc)
        return results

    rule = {"id": 0, "version": 1, "kind": kind, "scope": scope, "spec": spec}
    df = sample_frame(kind, column, spec)
    once, applied, failures = apply_rules(df, [rule], only_columns=[column])
    check("rule_fires", applied and not failures, failures or "")
    check("rows_and_nulls_preserved",
          once.height == df.height
          and once[column].null_count() == df[column].null_count())
    check("other_columns_untouched", once["control"].equals(df["control"]))
    twice, _, _ = apply_rules(once, [rule], only_columns=[column])
    check("idempotent", twice.equals(once))
    unrelated = pl.DataFrame({column: [f"plain sentence {chr(97 + i)} here"
                                       for i in range(10)]})
    same, hit, _ = apply_rules(unrelated, [rule], only_columns=[column])
    check("does_not_generalize_to_unrelated_text", same.equals(unrelated) and not hit)

    if kind == "number_affix":
        regex, num = ((_SUFFIX_RE, 1) if spec["side"] == "suffix" else (_PREFIX_RE, 2))
        want = df[column].str.extract(regex, num).str.replace_all(",", "")
        check("number_preserved_exactly", once[column].equals(want.alias(column)))
        mixed = pl.DataFrame({column: df[column].to_list() + ["15"]})
        _, hit, _ = apply_rules(mixed, [rule], only_columns=[column])
        check("refuses_mixed_units", not hit)
    elif kind == "date_months":
        bad = once[column].str.to_date("%d %B %Y", strict=False).null_count()
        check("all_results_are_real_dates", bad == 0, f"{bad} unparsed")
    elif kind == "number_words":
        bad = once[column].cast(pl.Float64, strict=False).null_count()
        check("all_results_are_numbers", bad == 0, f"{bad} unparsed")

    try:
        from app.etl.clean import clean_dataset

        _, report, _, _ = clean_dataset(df, {"learned_rules": [rule]})
        check("full_pipeline_self_check", report["validation"]["passed"])
    except Exception as exc:  # noqa: BLE001 - becomes a failed test
        check("full_pipeline_self_check", False, exc)
    return results


def sandbox_validate(kind, scope, column, spec, timeout=60):
    """Run :func:`run_rule_tests` in an isolated, time-limited subprocess."""
    payload = json.dumps({"kind": kind, "scope": scope, "column": column,
                          "spec": spec})
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "app.etl.rules"], input=payload.encode("utf-8"),
            cwd=Path(__file__).resolve().parents[2], capture_output=True,
            timeout=timeout)
        tests = json.loads(proc.stdout.decode("utf-8"))
        if proc.returncode != 0:
            raise RuleError("sandbox process failed")
    except Exception as exc:  # noqa: BLE001 - any failure means "not validated"
        tests = [{"test": "sandbox", "passed": False,
                  "detail": f"{type(exc).__name__}: {exc}"}]
    return bool(tests) and all(t["passed"] for t in tests), tests


if __name__ == "__main__":
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    sys.stdout.buffer.write(json.dumps(run_rule_tests(**request)).encode("utf-8"))
